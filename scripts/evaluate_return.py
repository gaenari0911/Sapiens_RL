"""Held-back evaluation of post-goal return, with frozen gate and lowers."""
import json
import numpy as np
import torch
from k1_course.goal_return import make_env
from export_navigation import checkpoint_actor
from train_return import args,indices


def summarize(data,sl):
  m={k:np.asarray(v)[sl] for k,v in data.items()}
  f=m["finish"]>0
  lane=m["lane"]>0
  n=len(f)
  assert (m["finish"]+m["fall"]+m["timeout"]==1).all()
  assert not (f&~lane).any()
  return dict(n=n,**{k:int(m[k].sum()) for k in ("lane","trigger","land1","land2","land3","finish","fall","timeout",
      "wall","before_wall","after_wall","reverse_stuck","contact_ticks","post_fall")},
      after_finish=int((lane&f).sum()),no_wall_finish=int((f&(m["wall"]==0)).sum()),
      foot_clean=int((f&~m["hit"].any(1)&(m["land3"]>0)).sum()),hit=m["hit"].sum(0).astype(int).tolist())


def decision(reports):
  def eligible(k,split):
    d=reports[k][split]
    return (d["lane"]>=.9*d["n"] and d["finish"]>=.85*d["lane"] and d["finish"]>=.75*d["n"]
          and d["reverse_stuck"]<=.1*d["n"] and d["before_wall"]<=reports["base"][split]["before_wall"])
  # Select on the training starts and independent corner controls, then veto on withheld scores.
  candidates=[k for k in ("200","400") if eligible(k,"train")
              and reports[k]["corner"]["finish"]>=.85*reports[k]["corner"]["n"]]
  winner=max(candidates,key=lambda k:(reports[k]["train"]["finish"],-reports[k]["train"]["wall"]),default=None)
  return dict(candidate=winner,accepted=winner if winner and eligible(winner,"hold") else None)


@torch.inference_mode()
def evaluate(a):
  a.paired=True
  n,held,nc=(5,2,2) if a.smoke else (209,59,100)
  labels=("base","200","400")
  mapping=np.repeat(indices()[:n].tolist()+[-1]*nc,3)
  corners=json.loads(a.corners.read_text())
  poses=np.repeat(np.array([corners[0]]*n+corners[:nc]),3,axis=0)
  e=make_env(a,mapping,seed=13517,corner_poses=poses)
  try:
    paths=[a.prep/"training/model_399.pt"]+[a.out/f"return_{1 if a.smoke else k}.pt" for k in labels[1:]]
    actors=[checkpoint_actor(torch.load(p,weights_only=True,map_location="cpu"),e.cfg,a.device) for p in paths]
    for field in [e._robot.encoder_bias,e.env.sim.model.body_ipos,e.env.sim.model.geom_friction,
                  e.env.sim.data.qpos,e.env.sim.data.qvel,e.last_command]:
      for j in (1,2):
        torch.testing.assert_close(field[::3],field[j::3])
    ids=e._env_ids
    live=torch.ones_like(ids,dtype=torch.bool)
    sw=e.hurdle_switch
    def zero(): return torch.zeros_like(ids)
    r={name:zero() for name in "finish lane fall timeout trigger wall before_wall contact_ticks land1 land2 land3 reverse_stuck post_fall".split()}
    r["hit"]=torch.zeros(len(ids),3,dtype=torch.bool,device=e.device)
    r["lane"][e.mapping<0]=1
    r["xy"]=e._position()[:,:2].clone()
    maxx=e._position()[:,0].clone()
    raw=sw.apply
    def capture(command,running):
      use=live & running
      out=raw(command,running)
      r["trigger"]+=use & e.preparation.entry
      for j in range(3):
        key=f"land{j+1}"
        r[key]=torch.maximum(r[key],(use & (sw.landing.index>j)).long())
      return out
    sw.apply=capture
    term=e.section_rewards.step
    def count(old,pos,active,down,contact,goal):
      use=live & active
      events=term(old,pos,active,down,contact,goal)
      beginning=use & contact & ~count.prior
      r["before_wall"]+=beginning & (r["lane"]==0)
      count.prior.copy_(contact)
      r["contact_ticks"]+=use & contact
      maxx.copy_(torch.where(use,torch.maximum(maxx,pos[:,0]),maxx))
      r["lane"]+=use & (events["lane_once"]>0)
      for j,sensor in enumerate(e.section_rewards.hurdle_sensors):
        data=sensor.data
        hit=(data.found>0).flatten(1).any(1)|(data.force_history.abs()>1e-6).flatten(1).any(1)
        r["hit"][:,j]|=use & hit
      return events
    count.prior=e._wall_active.clone()
    e.section_rewards.step=count
    obs=e.get_observations()
    for step in range(3 if a.smoke else e.max_episode_length):
      actions=torch.stack([actor(obs[j::3]) for j,actor in enumerate(actors)],1).flatten(0,1)
      obs,_,done,info=e.step(actions)
      if (info["numerical_failure"].bool()&live).any():
        raise RuntimeError("invalid evaluation")
      for dest,key in (("wall","wall_contact_starts"),("finish","goal_reached"),("fall","fallen"),("timeout","time_outs")):
        r[dest]+=live*info[key]
      end=live & done.bool()
      r["xy"][end]=info["terminal_xy"][end]
      r["post_fall"]+=live & info["fallen"] & (r["land3"]>0)
      live &= ~end
      if step%50==0:print(step,int(live.sum()),flush=True)
      if not live.any():break
    if a.smoke:
      print("eval smoke OK")
      return
    assert not live.any() and (r["trigger"]<=1).all() and (r["lane"]<=1).all()
    r["reverse_stuck"]=((maxx>e.course.fins()[-1].x)&(r["lane"]==0)&(r["timeout"]>0)).long()
    r["after_wall"]=r["wall"]-r["before_wall"]
    assert (r["after_wall"]>=0).all()
    reports={}
    for i,k in enumerate(labels):
      trial={key:t[i::3].cpu().tolist() for key,t in r.items()}
      reports[k]={name:summarize(trial,sl) for name,sl in
          [("train",slice(0,n-held)),("hold",slice(n-held,n)),("all",slice(n)),("corner",slice(n,None))]}
      print(k,reports[k],flush=True)
      (a.out/f"trials_{k}.json").write_text(json.dumps(trial))
    choice=decision(reports)
    (a.out/"evaluation.json").write_text(json.dumps({**choice,"reports":reports},indent=2))
    print(choice)
  finally:e.close()


if __name__=="__main__":
  evaluate(args())
