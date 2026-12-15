"""Read-only observation of the frozen upper, gate_16 and continuous +400."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import mujoco
from k1_course.hurdle_chain import corridor
from k1_course.hurdle_gate import install_eval
from k1_course.navigation_policy import NavigationOnnxPolicy
from k1_course.policy import OnnxPolicy
from k1_course.spawns import SpawnClearance


@torch.no_grad()
def run(args):
  t0=time.monotonic()
  n=args.n
  e=corridor(n,args.device,args.prep)
  sw=e.hurdle_switch
  sw.policy=OnnxPolicy(args.chain/"lower_400.onnx",args.device,cpu_threads=1)
  install_eval(e, e._env_ids*0+2, args.gate, [16])
  actor=NavigationOnnxPolicy(args.prep/"upper_400.onnx",args.device)
  pool=e.spawns
  c=SpawnClearance(e.env,e.course)
  rng=np.random.default_rng(args.seed)
  poses=[]
  while len(poses)<n:
    x=rng.uniform(-.22,.22)
    y=e.course.L-.38+rng.uniform(-.27,.27)
    yaw=-np.pi/2+rng.uniform(-.32,.32)
    z=c.find_height(x,y,e.course.ground_height(x,y),yaw)
    if z is not None: poses.append([x,y,z,yaw])
  starts=pool.poses.new_tensor(poses)
  assert len(torch.unique(starts,dim=0))==n
  def fixed(env,ids):
    pool._write_reset(env,ids,torch.zeros_like(ids),starts[ids])
  e.env.event_manager.get_term_cfg("reset_base").func=fixed
  obs=e.reset(seed=7341)
  torch.testing.assert_close(e._position()[:,:2],starts[:,:2],atol=1.e-4,rtol=0.)
  sec=e.section_rewards
  model=e.env.sim.mj_model
  feet=[[i for i in range(model.ngeom) if model.geom_type[i]==mujoco.mjtGeom.mjGEOM_SPHERE
     and model.body(model.geom_bodyid[i]).name==f"robot/{s}_ankle_roll_link"
     and (model.geom_contype[i] or model.geom_conaffinity[i])] for s in ("left","right")]
  assert len(feet[0])==len(feet[1]) and len(feet[0])>2
  geom=torch.tensor(feet,device=e.device)
  radius=model.geom_size[np.array(feet),0]
  local=model.geom_pos[np.array(feet)]
  def order(sensor):
    names=[s.primary_name for s in sensor._slots if s.field_name=='found']
    return [next(i for i,name in enumerate(names) if side+"_ankle_roll_link" in name)
              for side in ("left","right")]
  ground_order=order(sec.feet_ground)
  bar_order=[order(s) for s in sec.hurdle_sensors]
  meta=dict(seed=args.seed,n=n,dt=e.env.step_dt,bars=list(e.course.low_hurdles),
      height=e.course.low_hurdle_height,half=e.course.hurdle_thickness/2,
      foot_order=["left","right"],radius=radius.tolist(),local=local.tolist(),
      cycle=e._locomotion_command.phase_cfg.params["cycle_time_s"],order=ground_order,
      origin=e.env.scene.env_origins[0].tolist())
  print("sensor check",meta,flush=True)
  live=torch.ones_like(sw.active)
  apply,step=sw.apply,e.preparation.step
  frames=[]
  fields="valid mode entry passed x y z south side roll pitch heading phase_sin phase_cos ground_L ground_R wall".split()
  fields+=[f"hit{i}_{s}" for i in range(1,4) for s in "LR"]
  fields+=["vx","vy","wz"]
  def capture(cmd,running):
    nonlocal active,request
    active=live & running
    request=apply(cmd,running)
    return request
  active=request=None
  def sample(pos,advance,cleared,eligible,contact):
    g=e._robot.projected_gravity_b
    v=e._robot.root_link_lin_vel_w
    roll=torch.atan2(-g[:,1],-g[:,2]).rad2deg()
    pitch=g[:,0].clamp(-1.,1.).asin().rad2deg()
    phase=e._low_obs["actor"][:,e._locomotion_command.phase_slice]
    support=sec.feet_ground.data.found[:,ground_order]>0
    hits=[]
    for sensor,idx in zip(sec.hurdle_sensors,bar_order):
      d=sensor.data
      h=(d.found>0)|(d.force_history.abs()>1.e-6).any(-1).any(2)
      assert h.shape==(n,2), (d.found.shape,d.force_history.shape)
      hits.extend(h[:,idx].unbind(1))
    f=torch.stack([active,sw.active,e.preparation.entry,sw.landing.index,
      *pos.unbind(1),-v[:,1],v[:,0],roll,pitch,e._robot.heading_w,
      *phase.unbind(1),*support.unbind(1),contact,*hits,*request.unbind(1)],1)
    data=e.env.sim.data
    yz=data.geom_xpos[:,geom,1:]-e.env.scene.env_origins[:,None,None,1:]
    frames.append((f,yz,data.qpos.clone()))
    return step(pos,advance,cleared,eligible,contact)
  sw.apply=capture
  e.preparation.step=sample
  keys="goal_reached fallen time_outs numerical_failure wall_contact_starts locomotion_steps".split()
  totals={key:torch.zeros_like(sw.starts) for key in keys}
  for i in range(e.max_episode_length):
    obs,_,done,info=e.step(actor.actor({"actor":obs["policy"]}))
    for key in keys: totals[key]+=live*info[key].long()
    live &= ~done.bool()
    if i%50==0: print(i,int(live.sum()),round(time.monotonic()-t0,1),flush=True)
    if not live.any(): break
  assert not live.any() and not totals["numerical_failure"].any()
  counts=totals["locomotion_steps"]
  f=torch.stack([a for a,_,_ in frames])
  assert torch.equal(f[:,:,0].sum(0).long(),counts)
  assert (f[:,:,0]*f[:,:,2]).sum(0).max()<=1
  assert (f[:,:,0].bool()==(torch.arange(len(frames),device=e.device)[:,None]<counts)).all()
  idx=f[:,:,0].T.bool().nonzero()
  def valid(a):
    return a[idx[:,1],idx[:,0]].cpu().numpy()
  flat=valid(f)
  yz=valid(torch.stack([b for _,b,_ in frames]))
  qpos=valid(torch.stack([q for _,_,q in frames]))
  assert all(np.isfinite(arr).all() for arr in (flat,yz,qpos))
  result={key:v.tolist() for key,v in totals.items()}
  print("total", {k:sum(v) for k,v in result.items()},flush=True)
  args.out.mkdir(exist_ok=True,parents=True)
  (args.out/"trials.json").write_text(json.dumps(dict(meta=meta,starts=starts.tolist(),results=result)))
  np.savez_compressed(args.out/"frames.npz",fields=fields,frames=flat,yz=yz)
  np.savez_compressed(args.out/"qpos.npz",qpos=qpos)
  e.close()
  print("saved",flat.shape,yz.shape,qpos.shape,time.monotonic()-t0,flush=True)


if __name__=="__main__":
  p=argparse.ArgumentParser()
  p.add_argument("--n",type=int,default=1000)
  p.add_argument("--seed",type=int,default=2026121301)
  p.add_argument("--device",default="cpu")
  for name in ("prep","chain","gate","out"): p.add_argument("--"+name,type=Path,required=True)
  run(p.parse_args())

