"""Paired online tasks for stage 5-2. The student controls all PPO rollouts."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import torch
from tensordict import TensorDict
from k1_course.goal_return import make_env
from k1_course.navigation_env import NavigationCfg,NavigationEnv
from k1_course.soccer_push_starts import SoccerPushStarts
from k1_course.soccer_straight_push import SoccerStraightPush
from k1_course.integration_ppo import features,to_student,push_start_mask
from evaluate_footfall_study import paired_startup
from export_navigation import checkpoint_actor
from train_return import indices


def teacher(path,device):
  ck=torch.load(path,weights_only=True,map_location="cpu")
  cfg=NavigationCfg(**ck["infos"]["navigation_cfg"])
  actor=checkpoint_actor(ck,cfg,device).requires_grad_(False).eval()
  return actor,replace(cfg,locomotion_onnx="../policies/k1_stairs.onnx")


def paired_road(e):
  pool=e.six_tasks
  pool.fixed_ids=tuple((i//2)%5 for i in range(e.num_envs))
  original=pool._training_batch
  # Cache the partner's start until it reaches the same episode. An arm's
  # episode duration never changes its partner's reset distribution.
  counter=[0]*e.num_envs
  spare={}
  def draws(ids):
    result=[]
    bands=[]
    for i in ids.tolist():
      key=(i//2,counter[i])
      counter[i]+=1
      if key in spare:
        item,band=spare.pop(key)
      else:
        item=original(ids.new_tensor([i]))[0]
        band=pool.start_yaw[i].item()
        spare[key]=(item,band)
      result.append(item)
      bands.append(band)
    pool.start_yaw[ids]=ids.new_tensor(bands)
    return result
  pool._training_batch=draws


def paired_soccer(e,seed):
  starts=e.alignment_starts
  order=np.random.default_rng(seed).permutation(len(starts.poses))
  clock=np.zeros(e.num_envs,dtype=int)
  def reset(env,ids):
    idx=ids.cpu().numpy()
    starts.deck=order[(idx//2+clock[idx]*(e.num_envs//2+1))%len(order)].tolist()
    clock[idx]+=1
    starts.reset_base(env,ids)
  e.env.event_manager.get_term_cfg("reset_base").func=reset


@torch.no_grad()
def prepare_push(e,actor,seed,smoke,cache=None):
  s=SoccerPushStarts(e,1 if smoke else 2)
  e.push_starts=s
  obs=e.reset(seed=seed)
  startup=[e._robot.encoder_bias,e.env.sim.model.geom_friction,e.env.sim.model.body_ipos]
  if cache is not None and cache.exists():
    stored=torch.load(cache,map_location=e.device,weights_only=True)
    assert stored["seed"]==seed
    for x,y in zip(startup,stored["startup"],strict=True):
      torch.testing.assert_close(x.clone(),y)
    s.banks=stored["banks"]
    s.counts.copy_(stored["counts"])
  else:
    for i in range(1000):
      obs,_,_,_=e.step(actor(obs))
      if (s.counts[::2]>=s.capacity).all():
        break
  assert (s.counts[::2]>0).all()
  for buf in s.banks.values():
    buf[1::2]=buf[::2].clone()
  s.counts[1::2]=s.counts[::2].clone()
  if cache is not None and not cache.exists():
    tmp=cache.with_suffix(".part")
    torch.save(dict(seed=seed,startup=[x.clone() for x in startup],banks=s.banks,counts=s.counts),tmp)
    tmp.replace(cache)
  # Corresponding worlds have matching startup parameters and identical states.
  samples=e._env_ids*0
  def restore(ids):
    import warp as wp
    import mujoco_warp as mw
    pick=samples[ids]%s.counts[ids]
    samples[ids]+=1
    for key,buf in s.buffers().items():
      buf[ids]=s.banks[key][ids,pick]
    s.mask.zero_()
    s.mask[ids]=True
    sim=e.env.sim
    with wp.ScopedDevice(sim.wp_device):
      mw.set_state(sim.wp_model,sim.wp_data,s.wp_state,s.signature,active=s.wp_mask)
    sim.forward()
    sim.sense()
    e.straight_push.started[ids]=True
  s.restore=restore
  e.straight_push=SoccerStraightPush(e,None,6.)
  s.ready=True
  print("push bank",int(s.counts[::2].sum()),flush=True)


class PairedTasks:
  def __init__(self,a,seed,evaluation=False):
    self.a=a
    self.device=a.device
    self.envs=[]
    self.teachers=[]
    self.sizes=[15,2,2,2] if a.smoke else ([60,40,40,50] if evaluation else [120,40,40,40])
    self.ab=getattr(a,"push_ab",False)
    if self.ab and not a.smoke and not evaluation:
      self.sizes=[180,60,60,60]
    self.eval=evaluation
    self.seed=seed
    self.return_teacher=a.accepted
    for role,path in enumerate([a.road,a.align,a.push,a.accepted]):
      if path:
        model,cfg=teacher(path,a.device)
      else:
        model,cfg=None,None
      self.teachers.append(model)
      if role<3:
        cfg=replace(cfg,num_envs=2*self.sizes[role],seed=seed+role,
                    max_forward_speed=1. if role==0 else .65)
        e=NavigationEnv(cfg,a.device,configure_startup=paired_startup(2))
        if role==0:
          paired_road(e)
        else:
          paired_soccer(e,seed+role)
          if role==2:
            cache=a.out/"eval_push_starts.pt" if self.ab and evaluation else None
            prepare_push(e,self.teachers[1],seed+role,a.smoke,cache)
            if self.ab:
              assert abs(e.step_dt-.1)<1e-6
        e.reset(seed=seed+role)
      else:
        n=self.sizes[role]
        num=1 if a.smoke else (35 if evaluation else (45 if self.ab else 30))
        selection=indices()[-num:] if evaluation else indices()[:num]
        cases=np.repeat(selection.tolist()+[-1]*(n-num),2)
        corners=np.array(json.loads(a.corners.read_text()))
        start=120 if evaluation else 0
        poses=np.repeat(corners[start:start+n],2,axis=0)
        e=make_env(a,cases,seed+role,poses)
        apply=e.hurdle_switch.apply
        self.moving=torch.zeros_like(e._env_ids,dtype=torch.bool)
        def check(command,running):
          out=apply(command,running)
          self.moving |= running & ~e.hurdle_switch.active
          return out
        e.hurdle_switch.apply=check
      self.envs.append(e)
      for field in [e._robot.encoder_bias,e.env.sim.model.geom_friction,e.env.sim.model.body_ipos,
                    e.env.sim.data.qpos,e.env.sim.data.qvel,e.last_command]:
        torch.testing.assert_close(field[::2],field[1::2])
      print("matched task",role,e.num_envs,flush=True)
    self.roles=torch.arange(4,device=a.device).repeat_interleave(torch.tensor(self.sizes,device=a.device))
    self.n=sum(self.sizes)
    self.labels=torch.cat([torch.arange(self.sizes[0],device=a.device)%5,
                 4+self.roles[self.sizes[0]:]])
    self.obs=self.features([e.get_observations() for e in self.envs])
    torch.testing.assert_close(self.obs["policy"][::2],self.obs["policy"][1::2],atol=2e-4,rtol=1e-4)

  @torch.no_grad()
  def features(self,obs):
    items=[]
    for i,(x,teacher_model) in enumerate(zip(obs,self.teachers)):
      raw=x["policy"]
      ref=raw.new_zeros(len(raw),3)
      valid=raw.new_zeros(len(raw),1)
      if not self.eval and teacher_model is not None:
        ref=to_student(teacher_model(x),.65 if i<3 else 1.,1. if i in (0,3) else .65)
        valid.fill_(1.)
      early=torch.zeros_like(valid)
      if i==2:
        e=self.envs[i]
        early[:,0]=push_start_mask(e.straight_push.steps,e.locomotion_steps)
      items.append(TensorDict({"policy":features(raw,i),"reference":ref,"early":early,
                     "teach":valid,"control":torch.ones_like(valid)},batch_size=[len(raw)]))
    return torch.cat(items,dim=0)

  @torch.no_grad()
  def step(self,actions):
    self.moving.zero_()
    items=[]
    for i,(e,act) in enumerate(zip(self.envs,actions.split([2*x for x in self.sizes]))):
      x,r,d,inf=e.step(act)
      if inf["numerical_failure"].any() or not torch.isfinite(r).all():
        raise RuntimeError(f"invalid integration task {i}")
      lane=inf["reward_terms"].get("lane_once",torch.zeros_like(r))>0
      items.append((x,r,d,inf["time_outs"],inf["goal_reached"],inf["fallen"],inf["wall_contact_starts"],lane))
    self.obs["control"][-len(self.moving):,0]=self.moving.float()
    self.obs=self.features([x[0] for x in items])
    return [torch.cat(t) for t in list(zip(*items))[1:]]

  def close(self):
    for e in self.envs:e.close()

