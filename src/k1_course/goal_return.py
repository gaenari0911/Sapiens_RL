"""Stage 5-1. Restore physical post-goal states and train the velocity actor only."""
from functools import wraps
import math
import numpy as np
import torch
from torch.nn.functional import normalize
import warp as wp
import mujoco_warp as mw

from .hurdle_chain import corridor
from .hurdle_gate import install_eval
from .policy import OnnxPolicy
from .soccer_push_starts import SoccerPushStarts
from .soccer_rewards import ball_contact_sensor_cfg
from .spawns import SpawnClearance


def bank_config(bank, mapping):
  def wrap(fn,key):
    @wraps(fn)
    def replay(env,env_ids,**kwargs):
      fn(env,env_ids,**kwargs)
      rows=(mapping>=0).nonzero(as_tuple=True)[0]
      field={"friction":lambda:env.sim.model.geom_friction,
             "bias":lambda:env.scene["robot"].data.encoder_bias,
             "com":lambda:env.sim.model.body_ipos}[key]()
      field[rows]=bank[key][mapping[rows]]
    return replay
  def config(cfg,course):
    cfg.scene.sensors+=(ball_contact_sensor_cfg(cfg.decimation),)
    for name,key in [("foot_friction","friction"),("encoder_bias","bias"),("base_com","com")]:
      term=cfg.events[name]
      term.func=wrap(term.func,key)
  return config


class ReturnReward:
  def __init__(self,c,xy):
    self.c=c
    self.targets=xy.new_tensor([[0.,c.L+.10],[0.,c.top_y0-.30]])
    self.phase=torch.full((len(xy),),2,dtype=torch.long,device=xy.device)
    self.heading=xy[:,0].clone()

  def reset(self,ids,from_goal,yaw):
    self.phase[ids]=torch.where(from_goal,0,2)
    self.heading[ids]=yaw

  def step(self,old,pos,yaw,active,down,contact,dt):
    target=self.targets[self.phase.clamp_max(1)]
    delta0=target-old[:,:2]
    delta1=target-pos[:,:2]
    def cosine(d,y):
      return (normalize(d,dim=1)*torch.stack((y.cos(),y.sin()),1)).sum(1)
    returning=active & (self.phase<2)
    ok=returning & ~down
    advance=delta0.norm(dim=1)-delta1.norm(dim=1)
    turn=cosine(delta1,yaw)-cosine(delta0,self.heading)
    self.heading.copy_(yaw)
    corner=ok & (self.phase==0) & (delta1.norm(dim=1)<=.36)
    lane=ok & (pos[:,0].abs()<self.c.half_w) & (pos[:,1]<self.c.top_y0)
    self.phase[corner]=1
    self.phase[lane]=2
    return returning,dict(return_distance=1.5*advance*ok,return_turn=.5*turn*ok,
      corner_once=3.*corner,lane_once=5.*lane,return_wall=-.6*dt*(returning & contact),
      return_fall=-3.*(returning & down))


def make_env(a,mapping,seed=41,corner_poses=None,group=None,attach=True):
  bank=torch.load(a.bank,weights_only=True,map_location=a.device)
  mapping=torch.as_tensor(mapping,dtype=torch.long,device=a.device)
  configure=bank_config(bank,mapping)
  def setup(cfg,course):
    if getattr(a,"paired",False):
      from evaluate_footfall_study import paired_startup
      paired_startup(getattr(a,'pair_width',3))(cfg,course)
    configure(cfg,course)
  e=corridor(len(mapping),a.device,a.prep,seed,configure=setup)
  ids=e._env_ids
  sim=e.env.sim
  sw=e.hurdle_switch
  sw.policy=OnnxPolicy(a.chain/"lower_400.onnx",a.device,cpu_threads=1)
  if attach:
    install_eval(e,ids*0+2,a.gate,[16])
  store=SoccerPushStarts(e,1)
  rew=ReturnReward(e.course,e._position())
  e.bridge=rew
  e.mapping=mapping
  if corner_poses is not None:
    poses=e.last_command.new_tensor(corner_poses)
    def fixed(low,rows):
      e.spawns._write_reset(low,rows,torch.zeros_like(rows),poses[rows])
    e.env.event_manager.get_term_cfg("reset_base").func=fixed
  else:
    def train_reset(low,rows):
      region=torch.where(rows%5==4,4,0)
      if group is not None:
        region=torch.where(group[rows]==4,4,0)
      pick=torch.randint(e.spawns.poses.shape[1],(len(rows),),device=e.device)
      e.spawns._write_reset(low,rows,region,e.spawns.poses[region,pick])
    e.env.event_manager.get_term_cfg("reset_base").func=train_reset
  original_reset=e.reset
  def reset(seed=None,env_ids=None,spawn_case=None):
    rows=ids if env_ids is None else env_ids
    previous=e._low_obs["actor"].clone() if env_ids is not None else None
    original_reset(seed=seed,env_ids=rows,spawn_case=spawn_case)
    if previous is not None:
      previous[rows]=e._low_obs["actor"][rows]
      e._low_obs["actor"].copy_(previous)
    dyn=rows[mapping[rows]>=0]
    if dyn.numel():
      take=mapping[dyn]
      for key,buf in store.buffers().items():
        buf[dyn]=bank[key][take]
      store.mask.zero_()
      store.mask[dyn]=True
      with wp.ScopedDevice(sim.wp_device):
        mw.set_state(sim.wp_model,sim.wp_data,store.wp_state,store.signature,active=store.wp_mask)
      sim.forward()
      sim.sense()
      e.checkpoints[dyn]=3
      e.section_rewards.reset(dyn,e._position())
      sw.reset(dyn)
      e._wall_active[dyn]=e._wall_contact()[dyn]
    rew.reset(rows,mapping[rows]>=0,e._robot.heading_w[rows])
    return e.get_observations()
  e.reset=reset
  e.reset(seed=seed)
  dyn=ids[mapping>=0]
  selected=mapping[dyn]
  for key,x in [("friction",sim.model.geom_friction),("com",sim.model.body_ipos),("bias",e._robot.encoder_bias)]:
    torch.testing.assert_close(x[dyn],bank[key][selected])
  if len(dyn):
    with wp.ScopedDevice(sim.wp_device):
      mw.get_state(sim.wp_model,sim.wp_data,store.wp_state,store.signature,active=store.wp_mask)
    for key,x in store.buffers().items():
      torch.testing.assert_close(x[dyn],bank[key][selected],atol=2e-5,rtol=2e-5,msg=lambda msg:key+" "+msg)
    assert (e._ball_xy()[dyn,1]>e.course.top_y1+e.course.ball_radius).all()
    assert ((e._ball_xy()[dyn,0]-e.course.goal_centre_x).abs()<e.course.goal_width/2).all()
  clearance=SpawnClearance(e.env,e.course)
  # Use a standing configuration for the static sweep, not the live push stance.
  ref=ids[mapping<0][0]
  clearance.data.qpos[:]=sim.data.qpos[ref].cpu().numpy()
  count=0
  for x,y in rew.targets.cpu().tolist():
    for dx,dy in ((0,0),(.1,0),(-.1,0),(0,.1),(0,-.1)):
      for yaw in np.arange(8)*math.pi/4:
        assert clearance.find_height(x+dx,y+dy,0,yaw) is not None,(x,y,dx,dy,yaw)
        count+=1
  print("verified bank",len(dyn),"target checks",count,flush=True)
  original=e.section_rewards.step
  def section(old,pos,active,down,contact,goal):
    terms=original(old,pos,active,down,contact,goal)
    returning,extra=rew.step(old,pos,e._robot.heading_w,active,down,contact,e.env.step_dt)
    # env.step already charges wall onset and -1 on falling. Cancel its default
    # southward progress before lane entry and withhold overlapping hurdle terms.
    terms={key:torch.where(returning,0.,v) for key,v in terms.items()}
    terms["replace_progress"]=(pos[:,1]-old[:,1])*returning
    return {**terms,**extra}
  e.section_rewards.step=section
  return e

