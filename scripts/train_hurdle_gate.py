"""On-policy timing PPO. One complete corner-to-finish rollout per update."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from k1_course.hurdle_chain import corridor
from k1_course.hurdle_gate import FEATURES, make_ppo, observe_gate, update
from k1_course.navigation_policy import NavigationOnnxPolicy
from k1_course.policy import OnnxPolicy


DISCOUNT = .995
# Preparation rewards were defined for a separate, fixed-switch velocity actor.
# Exclude them here to avoid directly rewarding activation or waiting.
PREP = ("approach_pose","approach_speed","handoff_pose","handoff_speed","recovery_pose")


@torch.no_grad()
def rollout(e, velocity, actor, seed):
  sw = e.hurdle_switch
  obs = e.reset(seed=seed)
  live = torch.ones_like(sw.active)
  entries = torch.zeros_like(sw.starts)
  switches = torch.zeros_like(e.last_command[:,0])
  keys = ("goal_reached","fallen","time_outs","wall_contact_starts","locomotion_steps")
  totals = {k:torch.zeros_like(switches) for k in keys}
  hit = torch.zeros_like(switches)
  records, rewards = [], []
  for step in range(e.max_episode_length):
    x,valid,gap = observe_gate(e)
    ids = (live & valid).nonzero(as_tuple=True)[0]
    sw.mode_request.zero_()
    if ids.numel():
      inputs = x[ids]
      logits = actor.mlp(inputs)
      choice = torch.bernoulli(logits.sigmoid())
      sw.mode_request[ids] = choice.flatten().bool()
      entries[ids] += choice.flatten().long()
      switches[ids] += gap[ids]*choice.flatten()
      records.append((step,ids,inputs,choice,logits))
    obs,r,done,info = e.step(velocity.actor({"actor":obs["policy"]}))
    if (live & info["numerical_failure"].bool()).any():
      raise RuntimeError("numerical failure during mode training")
    if ((entries!=info["hurdle_switch_starts"]) & live).any():
      raise RuntimeError("a mode choice was not executed")
    terms = info["reward_terms"]
    r = r - sum(terms[k] for k in PREP)
    rewards.append(torch.where(live,r,0.))
    for key in keys:
      totals[key] += live*info[key]
    hit -= live*terms["hurdle_contact"]
    live &= ~done.bool()
    if not live.any():
      break
  if live.any() or not records or (entries>1).any():
    raise RuntimeError("unfinished or invalid rollout")
  # A mode choice receives credit for outcomes even after the third landing.
  future = torch.zeros_like(switches)
  for i in range(len(rewards)-1,-1,-1):
    future = rewards[i] + DISCOUNT*future
    rewards[i] = future
  inputs,actions,logits = [torch.cat([rec[j] for rec in records]) for j in (2,3,4)]
  target = torch.cat([rewards[t][idx] for t,idx,*_ in records]) / 10.
  stats = {k:int(v.sum()) for k,v in totals.items()}
  stats.update(decisions=len(inputs), switches=int(entries.sum()),
    switch_m=float(switches.sum()/entries.sum().clamp_min(1)),
    foot_hits=int(hit.sum()), no_wall_finish=int(((totals["goal_reached"]>0)&
    (totals["wall_contact_starts"]==0)).sum()), mean_return=float(target.mean()))
  return (inputs,actions,logits,target),stats


def train(args):
  out = args.output
  out.mkdir(parents=True,exist_ok=False)
  torch.manual_seed(args.seed)
  e = corridor(args.num_envs,args.device,args.prep,seed=args.seed)
  try:
    pool,sw = e.spawns,e.hurdle_switch
    # Training poses are disjoint from both paired evaluations.
    def reset(env, ids):
      region = torch.zeros_like(ids)
      pick = torch.randint(pool.poses.shape[1],(len(ids),),device=ids.device)
      pool._write_reset(env,ids,region,pool.poses[0,pick])
    e.env.event_manager.get_term_cfg("reset_base").func = reset
    sw.mode_rows = torch.ones_like(sw.active)
    sw.mode_request = torch.zeros_like(sw.active)
    sw.policy = OnnxPolicy(args.chain/f"lower_{args.candidate}.onnx",args.device,cpu_threads=1)
    velocity = NavigationOnnxPolicy(args.prep/"upper_400.onnx",args.device)
    alg = make_ppo(args.device)
    meta = dict(vars(args),features=FEATURES,discount=DISCOUNT,ignored_terms=PREP)
    (out/"settings.json").write_text(json.dumps(meta,default=str,indent=2))
    initial = torch.nn.Sequential(alg.actor.mlp,torch.nn.Sigmoid())
    dummy = torch.zeros(2,len(FEATURES),device=args.device)
    torch.jit.trace(initial,dummy).save(str(out.parent/"gate_0.jit"))
    for i in range(1,max(args.updates)+1):
      start = time.monotonic()
      data,stats = rollout(e,velocity,alg.actor,args.seed+1000+i)
      loss = update(alg,*data)
      assert all(math.isfinite(v) for v in loss.values())
      if i==1 and loss["logit_change"]==0:
        raise RuntimeError("mode logits did not change")
      record = dict(iteration=i,seconds=round(time.monotonic()-start,2),**stats,**loss)
      with (out/"rollouts.jsonl").open("a") as f:
        f.write(json.dumps(record)+"\n")
      print(json.dumps(record),flush=True)
      if i in args.updates:
        path = out/f"mode_{i}.pt"
        tmp = path.with_suffix(".part")
        torch.save(dict(**alg.save(),iter=i,features=FEATURES,candidate=args.candidate),tmp)
        tmp.replace(path)
        mod = torch.nn.Sequential(alg.actor.mlp,torch.nn.Sigmoid())
        traced = torch.jit.trace(mod,data[0][:2])
        jit = out.parent/f"gate_{i}.jit"
        torch.jit.save(traced,str(jit))
        exported = torch.jit.load(str(jit),map_location=args.device)
        torch.testing.assert_close(exported(data[0]),mod(data[0]))
        print("verified gate",i,flush=True)
  finally:
    e.close()


if __name__=="__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--device",default="cpu")
  p.add_argument("--seed",type=int,default=83)
  p.add_argument("--num-envs",type=int,default=256)
  p.add_argument("--prep",type=Path,required=True)
  p.add_argument("--chain",type=Path,required=True)
  p.add_argument("--candidate",type=int,choices=(200,400),default=400)
  p.add_argument("--output",type=Path,required=True)
  p.add_argument("--updates",nargs="+",type=int,default=[4,8,16])
  train(p.parse_args())

