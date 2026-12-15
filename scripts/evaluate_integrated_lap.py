"""One-shot K1 lap evaluation using the stock headless start and protected Referee."""
from pathlib import Path
import argparse, csv, json
from time import monotonic
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from k1_course import CourseCfg, make_course_env_cfg, Referee, RefereeCfg, POLICY_TASK_ID
from k1_course.controller import LocomotionCommand
from k1_course.policy import OnnxPolicy
from k1_course.navigation_policy import curriculum_observation, velocity_command
from k1_course.navigation_env import NavigationEnv,NavigationCfg
from k1_course.section_rewards import SectionRewards,add_hurdle_sensors
from k1_course.hurdle_switch import HurdlePolicySwitch
from k1_course.hurdle_gate import observe_gate
from k1_course.soccer_alignment import alignment_geometry
from k1_course.soccer_rewards import ball_contact_sensor_cfg
from k1_course.curriculum import CoursePerception
from k1_course.warp_perception import WarpCoursePerception

SOURCE=Path("logs/integration-52-ab400-20261213T0357Z/training")
LOWER=Path("logs/hurdle-chain-20261212T1543Z/lower_400.onnx")
GATE=Path("logs/hurdle-gate-20261212T1607Z/gate_16.jit")
WALK=Path("../policies/k1_stairs.onnx")

def actor(path,device):
    state=torch.load(path,map_location="cpu",weights_only=True)
    cfg=state["infos"]["runner_cfg"]
    options={k:v for k,v in cfg["actor"].items() if k not in ("class_name","cnn_cfg")}
    template=TensorDict({"policy":torch.zeros(1,32)},batch_size=[1])
    net=MLPModel(template,cfg["obs_groups"],"actor",3,**options)
    net.load_state_dict(state["actor_state_dict"])
    return net.to(device).eval().requires_grad_(False)

def stage_flags(cp, fins, pushed):
    soccer=(cp==2)&(fins==4)
    return torch.stack([soccer&~pushed,soccer&pushed,cp>=3],1)

def hold_next(held,geometry,contact,aligning):
    error,cosine,heading,behind=geometry
    valid=aligning & behind & (error<=.12) & (cosine>=.99) & (heading>=.99026806874) & ~contact
    return torch.where(valid,held+1,0)

def setup_switch(e):
    sw=e.hurdle_switch
    sw._corridor_commands=lambda pos,walk: torch.where(sw.active[:,None],sw._command,walk)
    sw.mode_rows=torch.ones_like(sw.active)
    sw.mode_request=torch.zeros_like(sw.active)
    return torch.jit.load(str(GATE),map_location=e.device).eval()

def choose_gate(e,gate):
    x,valid,_=observe_gate(e)
    e.hurdle_switch.mode_request.copy_(valid & (gate(x).flatten()>=.5))

def cmd_for(raw,flags):
    cmd=velocity_command(raw,raw.new_tensor((1.,.25,.6)))
    cmd[:,0]*=torch.where(flags[:,:2].any(1),.65,1.)
    return cmd

class Driver:
    _position=NavigationEnv._position
    _ball_xy=NavigationEnv._ball_xy
    _wall_contact=NavigationEnv._wall_contact
    def __init__(self,env,c,device,path):
        self.env=u=env.unwrapped
        self.course,self.device,self.num_envs=c,device,u.num_envs
        self.cfg=NavigationCfg(stage="full",continuous_hurdles=True,hurdle_alignment_reward=True)
        self.stage="full"
        self._robot=u.scene["robot"].data
        self._wall=u.scene.sensors["wall_contact"]
        self._env_ids=torch.arange(u.num_envs,device=device)
        self.episode_length_buf=self._env_ids*0
        self.checkpoints=self._env_ids*0
        self.last_command=torch.zeros(u.num_envs,3,device=device)
        self._locomotion_command=LocomotionCommand(u,sync_gait_phase=True)
        self.section_rewards=SectionRewards(self)
        self.section_rewards.reset(self._env_ids,self._position())
        self.hurdle_switch=HurdlePolicySwitch(self,str(LOWER),.5)
        self.hurdle_switch.reset(self._env_ids)
        self.gate=setup_switch(self)
        self.walk=OnnxPolicy(WALK,device,batch_locomotion=True)
        self.view=(WarpCoursePerception if device.startswith("cuda") else CoursePerception)(u)
        self.net=actor(path,device)
        self.held=self._env_ids*0
        self.push=torch.zeros_like(self.held,dtype=torch.bool)
        self.align=self.push.clone()
        self.ticks=self.held.clone()
        self.old=self._position().clone()
        self.mouth=self.old.new_tensor([c.goal_centre_x,c.top_y1])
        self.flags=stage_flags(self.checkpoints,self.section_rewards.fin_index,self.push)
        self.contact=self.push.clone()
        self.hits=torch.zeros(u.num_envs,3,dtype=torch.bool,device=device)
        self.origball=self._ball_xy().clone()
        self.obs32=self.old.new_zeros((u.num_envs,32))

    def step(self,obs,live,cp,k):
        self._low_obs=obs
        self.checkpoints.copy_(cp)
        pos=self._position()
        ball=self._ball_xy()
        wall=self._wall_contact()
        sr=self.section_rewards
        sw=self.hurdle_switch
        if (live&(cp==2)).any():
            sr._fin(self.old,pos,live&(cp==2),wall)
        self.old.copy_(pos)
        self.align |= (cp==2)&(sr.fin_index==4)&live
        geometry=alignment_geometry(pos[:,:2],self._robot.heading_w,ball,self.mouth)
        self.held=hold_next(self.held,geometry,wall,self.align & ~self.push & live & (cp==2))
        self.push |= self.held>=10
        flags=stage_flags(cp,sr.fin_index,self.push)
        update=live & ((self.ticks%5==0)|(flags!=self.flags).any(1))
        self.ticks[update]=0
        self.flags=flags
        if update.any():
            ob=curriculum_observation(self.env,self.view,self.course,"full",cp,self.last_command)
            z=torch.cat([ob,flags.float()],1)
            self.obs32[update]=z[update]
            cmd=cmd_for(self.net({"policy":z}),flags)
            self.last_command[update]=cmd[update]
        self.ticks+=1
        command=self.last_command*live[:,None]
        if (live & (cp>=3)).any():
            if k%5==0:
                choose_gate(self,self.gate)
            command=sw.apply(command,live)
            for i,sensor in enumerate(sr.hurdle_sensors):
                self.hits[:,i] |= live & contact(sensor)
        self.contact |= live & contact(self.env.scene.sensors["foot_ball"])
        self._locomotion_command.apply(obs,command)
        actions=sw.actions(obs,self.walk)
        actions[~live]=0.
        return actions,command,wall

def contact(sensor):
    d=sensor.data
    flag=(d.found>0).flatten(1).any(1)
    if d.force_history is not None:
        flag |= d.force_history.norm(dim=-1).flatten(1).amax(1)>1e-6
    return flag

@torch.no_grad()
def run(a):
    out=a.out
    out.mkdir(exist_ok=False,parents=True)
    c=CourseCfg()
    cfg=make_course_env_cfg(c,num_envs=a.runs,spawn_noise=.05,terminate_on_fall=True)
    cfg.seed=a.seed
    add_hurdle_sensors(cfg,c)
    cfg.scene.sensors+=(ball_contact_sensor_cfg(cfg.decimation),)
    u=ManagerBasedRlEnv(cfg=cfg,device=a.device)
    env=RslRlVecEnvWrapper(u,clip_actions=load_rl_cfg(POLICY_TASK_ID).clip_actions)
    ref=Referee(env,c,RefereeCfg(fall_mode="dnf",stuck_timeout=40.,one_shot=True,max_lap_time=600.),
                csv_path=out/"scores.csv",meta=dict(mode="integration",policy=a.checkpoint.name),verbose=False)
    e=Driver(env,c,a.device,a.checkpoint)
    dt=u.step_dt
    assert abs(dt-.02)<1e-6
    n=a.runs
    start=monotonic()
    obs=env.get_observations()
    old_xy=e._position()[:,:2].clone()
    retired=[False]*n
    records=[None]*n
    start_pose=e._position().clone()
    init=dict(qpos=u.sim.data.qpos.clone(),qvel=u.sim.data.qvel.clone(),bias=e._robot.encoder_bias.clone(),
              friction=u.sim.model.geom_friction.clone(),com=u.sim.model.body_ipos.clone())
    torch.save(init,out/"initial.pt")
    assert start_pose[:,:2].abs().max()<.0501 and e._robot.heading_w.abs().max()<.1001
    trace=open(out/"trace.csv","x",newline="")
    writer=csv.writer(trace)
    writer.writerow("id t x y z yaw bx by vx vy wz cp walls touching fins align push ball_contact gate landed mode actual_vx actual_vy actual_wz".split())
    samples=[]
    print("START",n,a.seed,dt,flush=True)
    try:
        for k in range(round(720/dt)):
            # Discard corrupted simulator rows only. A running attempt is lost
            # permanently if this happens, and never continues from a reset.
            bad=~(torch.isfinite(u.sim.data.qpos).all(1)&torch.isfinite(u.sim.data.qvel).all(1)&torch.isfinite(u.sim.data.qacc).all(1))
            failed={}
            if bad.any():
                ids=bad.nonzero(as_tuple=True)[0]
                for idx in ids.tolist():
                    print("NUMERICAL",k,idx,"already ended",retired[idx],flush=True)
                    if not retired[idx]:
                        failed[idx]=old_xy[idx].tolist()
                fresh,_=u.reset(env_ids=ids)
                obs["actor"][ids]=fresh["actor"][ids]
            old_xy=e._position()[:,:2].clone()
            _,respawn=ref.step()
            assert not any(respawn)
            timers=ref.timers
            live=torch.tensor([not (r or tm.lap_time is not None or ref.retired[i]) for i,(r,tm) in enumerate(zip(retired,timers))],device=a.device)
            cp=torch.tensor([t.checkpoints for t in timers],device=a.device)
            done=(~live).tolist()
            assert all(done[i] for i in failed), "numerical row re-entered"
            assert torch.isfinite(u.sim.data.qpos).all()
            actions,command,wall=e.step(obs,live,cp,k)
            sw=e.hurdle_switch
            if k%5==0 or done!=retired:
                xy=e._position()
                v=e._robot
                hits=torch.tensor([t.wall_hits for t in timers],device=a.device)
                cols=[*xy.unbind(1),v.heading_w,*e._ball_xy().unbind(1),*command.unbind(1),cp,hits,wall,
                      e.section_rewards.fin_index,e.align,e.push,e.contact,sw.starts,sw.landing.index,sw.active,
                      v.root_link_lin_vel_b[:,0],v.root_link_lin_vel_b[:,1],v.root_link_ang_vel_b[:,2]]
                raw=torch.stack(cols,1).cpu().numpy()
                for i,row in enumerate(raw):
                    if retired[i]:continue
                    if done[i]:
                        tm=timers[i]
                        records[i]=dict(id=i,elapsed=round(k*dt,3),start=tm.started,start_t=tm.t_start,
                            cp=tm.checkpoints,cp_times=tm.cp_times,score=tm.goal_scored,
                            finished=tm.status in ("finished","bonus"),lap=tm.lap_time,reason=tm.fail_reason,
                            wall_hits=tm.wall_hits,respawns=tm.respawns,hurdle_hits=e.hits[i].tolist(),
                            location=list(tm.fail_xy) if tm.status=="dnf" else row[:2].tolist())
                    if i in failed:
                        records[i].update(reason="numerical failure",location=failed[i])
                    if done[i] and k and int(u.episode_length_buf[i])==0: continue
                    if k%5==0 or done[i]:
                        writer.writerow([i,round(k*dt,3),*row.tolist()])
                if k%5==0 and k%25==0:
                    samples.append((k,live.cpu().clone(),e.obs32.cpu().clone()))
                retired=done
            if all(retired):break
            obs,*_=env.step(actions)
            if k%1000==0:
                trace.flush()
                print("tick",k,round(monotonic()-start,2),sum(retired),torch.bincount(cp,minlength=5).tolist(),flush=True)
        ref.finalize()
        for i,tm in enumerate(ref.timers):
            if records[i] is None:
                records[i]=dict(id=i,elapsed=720.,start=tm.started,start_t=tm.t_start,cp=tm.checkpoints,
                   cp_times=tm.cp_times,score=tm.goal_scored,finished=False,lap=None,reason="headless limit",
                   wall_hits=tm.wall_hits,respawns=tm.respawns,hurdle_hits=e.hits[i].tolist(),location=e._position()[i,:2].tolist())
        assert not any(r["respawns"] for r in records)
        (out/"results.json").write_text(json.dumps(records,indent=2,allow_nan=False))
        torch.save(samples,out/"inputs.pt")
        print("COMPLETE",len(records),sum(r["finished"] for r in records),round(monotonic()-start,1))
    finally:
        trace.close()
        env.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,default=SOURCE/"A_decay_200.pt")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--runs",type=int,default=64)
    p.add_argument("--seed",type=int,default=2026121353)
    p.add_argument("--out",required=True,type=Path)
    run(p.parse_args())

