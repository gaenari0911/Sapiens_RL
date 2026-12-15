"""Uninterrupted soccer to finish diagnostic. Uses the actual lower sim, no PPO updates."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate_footfall_study import paired_startup
from export_navigation import checkpoint_actor
from k1_course.hurdle_chain import corridor
from k1_course.hurdle_gate import observe_gate
from k1_course.navigation_env import NavigationCfg
from k1_course.navigation_policy import NavigationOnnxPolicy, velocity_command
from k1_course.policy import OnnxPolicy
from k1_course.soccer_alignment import SoccerAlignment, SoccerAlignmentStarts, GROUPS
from k1_course.soccer_push_starts import SoccerPushStarts
from k1_course.soccer_rewards import ball_contact_sensor_cfg
from k1_course.soccer_straight_push import SoccerStraightPush


def configure(cfg, course):
  paired_startup(2)(cfg,course)
  cfg.scene.sensors += (ball_contact_sensor_cfg(cfg.decimation),)


def load_actor(path,device):
  ck = torch.load(path,map_location="cpu",weights_only=True)
  cfg = NavigationCfg(**ck["infos"]["navigation_cfg"])
  assert cfg.lap_observations and cfg.stage=="soccer"
  return checkpoint_actor(ck,cfg,device),cfg


def matched_reset(e,seed,corner):
  starts=SoccerAlignmentStarts(e.env,e.course,seed)
  starts.reseed(seed)
  original=e.env.event_manager.get_term_cfg("reset_ball")
  default,params=original.func,original.params
  def base(env,ids):
    a,b=ids[::2],ids[1::2]
    starts.reset_base(env,a)
    e.spawns._write_reset(env,b,torch.zeros_like(b),corner)
  def ball(env,ids):
    starts.reset_ball(env,ids[::2])
    default(env,ids[1::2],**params)
  original.func=ball
  original.params={}
  e.env.event_manager.get_term_cfg("reset_base").func=base
  e.reset(seed=seed)
  e.checkpoints[::2]=2
  assert (e.checkpoints[1::2]==3).all()
  for x in (e.env.sim.model.geom_friction,e.env.sim.model.body_ipos,e._robot.encoder_bias):
    assert torch.equal(x[::2],x[1::2])
  poses=starts.poses[starts.indices[::2]]
  torch.testing.assert_close(e._position()[::2],poses[:,:3],atol=1e-4,rtol=0.)
  torch.testing.assert_close(e._ball_xy()[::2],poses[:,4:6],atol=1e-4,rtol=0.)
  torch.testing.assert_close(e._position()[1::2],corner[:,:3],atol=1e-4,rtol=0.)
  return poses,starts.groups[starts.indices[::2]]


@torch.inference_mode()
def run(a,e):
  c=e.course
  actor,cfg=load_actor(a.align,a.device)
  push,pcfg=load_actor(a.push,a.device)
  assert cfg.max_forward_speed==pcfg.max_forward_speed==.65
  assert cfg.soccer_align_cosine==.99 and cfg.soccer_align_heading_deg==8.
  upper=NavigationOnnxPolicy(a.prep/"upper_400.onnx",a.device)
  gate=torch.jit.load(str(a.gate/"gate_16.jit"),map_location=a.device).eval()
  sw=e.hurdle_switch
  sw.policy=OnnxPolicy(a.chain/"lower_400.onnx",a.device,cpu_threads=1)
  ids=e._env_ids
  soccer=ids%2==0
  sw.mode_rows=torch.ones_like(soccer)
  sw.mode_request=torch.zeros_like(soccer)
  corner=e.last_command.new_tensor(json.loads(a.corner.read_text())[:a.cases])
  poses,groups=matched_reset(e,a.seed,corner)
  align=SoccerAlignment(e)
  align.cosine_threshold=cfg.soccer_align_cosine
  align.heading_threshold=np.cos(np.deg2rad(cfg.soccer_align_heading_deg))
  align.reset(ids)
  scoring=SoccerStraightPush(e,None,6.)
  bank=SoccerPushStarts(e,1)
  low=e.env
  dt=low.step_dt
  k=e.locomotion_steps
  assert abs(dt-.02)<1e-6 and k==5
  limits=e._command_limits.clone()
  limits[0]=cfg.max_forward_speed
  live=torch.ones_like(soccer)
  post=~soccer
  lastwall=~live
  t={name:torch.full_like(ids,-1) for name in
     "aligned goal corridor trigger land1 land2 land3 cp4 finish fallen timeout disturbed end".split()}
  old=e._position()
  t["corridor"][post & (old[:,1]<c.top_y0)]=0
  elapsed=torch.zeros_like(ids)
  switch_stats=e.last_command.new_zeros((len(ids),5))
  hits=torch.zeros((len(ids),3),device=e.device,dtype=torch.bool)
  wall=torch.zeros((len(ids),6),device=e.device,dtype=torch.long)
  steps=torch.zeros_like(ids)
  firstcommand=torch.zeros_like(ids)
  cmd=torch.zeros_like(e.last_command)
  data=low.sim.data
  trace=[]
  def mark(key,mask):
    t[key].masked_fill_(mask & (t[key]<0),tick+1)
  def pose():
    return torch.cat((e._position()[:,:2],e._ball_xy(),e._robot.heading_w[:,None],
        e._robot.root_link_lin_vel_w[:,:2],e._robot.root_link_ang_vel_w[:,2:3]),1)
  trace.append(torch.cat((pose(),cmd,cmd,torch.zeros_like(cmd)),1))
  start=time.monotonic()
  budget=round(a.seconds/dt)
  max_align=round(20/dt)
  for tick in range(max_align+scoring.budget+budget+2):
    aligning=live & ~post & ~scoring.started
    pushing=live & ~post & scoring.started
    running=live & post
    updates=(aligning & (tick%k==0)) | (pushing & (scoring.steps%k==0)) | (running & (elapsed%k==0))
    if updates.any():
      obs=e.get_observations()
      if (updates & aligning).any():
        u=updates & aligning
        cmd[u]=velocity_command(actor(obs),limits)[u]
      if (updates & pushing).any():
        u=updates & pushing
        cmd[u]=velocity_command(push(obs),limits)[u]
      if (updates & running).any():
        u=updates & running
        cmd[u]=velocity_command(upper.actor({"actor":obs["policy"]}),e._command_limits)[u]
        x,valid,gap=observe_gate(e)
        sw.mode_request.copy_(u & valid & (gate(x).flatten()>=.5))
        firstcommand+=u & (elapsed==0)
      e.last_command[updates]=cmd[updates]
    before=align.geometry(old)
    applied=sw.apply(cmd*live[:,None],running)
    entry=e.preparation.entry & running
    if entry.any():
      switch_stats[entry]=torch.stack((sw.distance-c.hurdle_thickness/2,old[:,0],
          e._robot.heading_w,-e._robot.root_link_lin_vel_w[:,1],e._robot.root_link_lin_vel_w[:,0]),1)[entry]
      t["trigger"][entry]=tick
    for i in range(3):
      key=f"land{i+1}"
      t[key].masked_fill_(running & (sw.landing.index>i) & (t[key]<0),tick)
    e._locomotion_command.apply(e._low_obs,applied)
    joints=sw.actions(e._low_obs,e._policy)
    if e._joint_clip is not None:
      joints=joints.clamp(-e._joint_clip,e._joint_clip)
    e._low_obs,_,terminated,truncated,_=low.step(joints)
    assert not ((terminated.bool()|truncated.bool()) & live).any()
    assert (torch.isfinite(data.qpos).all(1)&torch.isfinite(data.qvel).all(1)&
            torch.isfinite(data.qacc).all(1)&torch.isfinite(e._low_obs["actor"]).all(1)).all()
    pos=e._position()
    steps+=live
    elapsed+=running
    scoring.steps+=pushing
    contact=e._wall_contact()
    onset=live & contact & ~lastwall
    lastwall=contact
    segment=torch.where(~post,0,torch.where(t["corridor"]<0,1,2+sw.landing.index))
    wall[ids,segment]+=onset.long()
    for i,sensor in enumerate(e.section_rewards.hurdle_sensors):
      contact_data=sensor.data
      hit=(contact_data.found>0).flatten(1).any(1)|(contact_data.force_history.abs()>1e-6).flatten(1).any(1)
      hits[:,i] |= running & hit
    height=pos[:,2]
    outside=((pos[:,0]>=c.rough_x0)&(pos[:,1].abs()<=c.half_w))|((pos[:,0]-c.L).abs()<=c.half_w)
    if (outside&live).any():
      height=height-height.new_tensor([c.ground_height(x,y) for x,y in pos[:,:2].tolist()])
    down=live & ((height<c.fall_height)|(-e._robot.projected_gravity_b[:,2]<e._fall_tilt_cos))
    ready,disturbed,_,_=align.step(before,pos,aligning,down,contact)
    goal=scoring.advance(ready,e._ball_xy(),live & ~post,down)
    assert not (goal & ~pushing).any()
    mark("aligned",ready)
    mark("goal",goal)
    mark("disturbed",disturbed)
    mark("fallen",down)
    mark("corridor",running & (pos[:,0].abs()<c.half_w) & (pos[:,1]<c.top_y0))
    cp4=running & ~down & (pos[:,1]<c.cp4_y) & (pos[:,0]<c.L/2)
    e.checkpoints[cp4]=4
    mark("cp4",cp4)
    finish=running & ~down & (old[:,1]>c.lap_end_y) & (pos[:,1]<=c.lap_end_y) & (pos[:,0].abs()<c.half_w+.2)
    assert not (finish & (e.checkpoints!=4)).any()
    mark("finish",finish)
    limit=((aligning & ~ready & (tick+1>=max_align))|(pushing & (scoring.steps>=scoring.budget))|
           (running & (elapsed>=budget)))
    timeout=limit & ~(goal|down|disturbed|finish)
    mark("timeout",timeout)
    done=down|disturbed|timeout|finish
    mark("end",done)
    trace.append(torch.cat((pose(),cmd,applied,torch.stack((sw.active,contact,sw.landing.index),1)),1))
    if goal.any():
      bank.capture(goal)
      e.checkpoints[goal]=3
      post |= goal
    live &= ~done
    old=pos
    if tick%250==0:
      print(tick,int(live.sum()),int(bank.counts.sum()),int((t["finish"]>=0).sum()),round(time.monotonic()-start,1),flush=True)
    if not live.any():
      break
  assert not live.any() and torch.equal(steps,t["end"])
  assert torch.equal(firstcommand,post.long()) and (sw.starts<=1).all()
  assert torch.equal(bank.counts,(t["goal"]>=0).long())
  assert (low.episode_length_buf==tick+1).all()
  def array(x):return x.cpu().numpy()
  selected=bank.counts>0
  if selected.any():
    torch.save(dict(ids=ids[selected].cpu(),**{name:v[selected,0].cpu() for name,v in bank.banks.items()},
        friction=low.sim.model.geom_friction[selected].cpu(),com=low.sim.model.body_ipos[selected].cpu(),
        bias=e._robot.encoder_bias[selected].cpu()),a.out/"goals.pt")
  np.savez_compressed(a.out/"trials.npz",**{key:array(x) for key,x in t.items()},
      pose=array(poses),group=array(groups),corner=array(corner),switch=array(switch_stats),
      hits=array(hits),walls=array(wall),trace=array(torch.stack(trace,1)),dt=dt,seed=a.seed)
  print("complete",len(ids),"worlds",int(selected.sum()),"scores",int((t["finish"][::2]>=0).sum()),"linked finishes")


if __name__=="__main__":
  p=argparse.ArgumentParser()
  for key in ("align","push","prep","gate","chain","out","corner"):
    p.add_argument("--"+key,required=True,type=Path)
  p.add_argument("--cases",type=int,default=320,choices=range(1,321),metavar="1..320")
  p.add_argument("--seed",type=int,default=2026121304)
  p.add_argument("--seconds",type=float,default=40.)
  p.add_argument("--device",default="cpu")
  a=p.parse_args()
  a.out.mkdir(exist_ok=True,parents=True)
  env=corridor(2*a.cases,a.device,a.prep,seed=a.seed,configure=configure)
  try:
    run(a,env)
  finally:
    env.close()

