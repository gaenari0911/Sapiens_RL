"""Matched evaluation of unchanged lower vs independent ablations with frozen gate_16."""
import csv,time
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from k1_course.hurdle_chain import corridor
from k1_course.navigation_policy import NavigationOnnxPolicy
from k1_course.policy import OnnxPolicy
from k1_course.spawns import SpawnClearance


def paired_startup(width):
  """Keep the stock randomization distribution, pair draws within each case."""
  from functools import wraps
  def wrap(fn):
    @wraps(fn)
    def paired(env,env_ids,**kwargs):
      assert env_ids is None and env.num_envs%width==0
      ids=torch.arange(env.num_envs,device=env.device)
      rng=torch.cuda if ids.is_cuda else torch
      state=rng.get_rng_state()
      for j in range(width):
        rng.set_rng_state(state)
        fn(env,ids[j::width],**kwargs)
    return paired
  def configure(cfg,course):
    for name in ("foot_friction","encoder_bias","base_com"):
      term=cfg.events[name]
      assert term.mode=="startup"
      term.func=wrap(term.func)
  return configure


def verify_starts(e,width):
  for name,x in [("friction",e.env.sim.model.geom_friction),("center",e.env.sim.model.body_ipos),
                 ("encoder",e._robot.encoder_bias),("qpos",e.env.sim.data.qpos),("qvel",e.env.sim.data.qvel)]:
    grouped=x.reshape(-1,width,*x.shape[1:])
    assert torch.equal(grouped,grouped[:,:1].expand_as(grouped)),name
    if name in ("friction","center","encoder"):
      assert not torch.equal(grouped[0],grouped[1]),name
  print("Paired startup verified: friction, COM, encoders, qpos, qvel",flush=True)


@torch.no_grad()
def run(prep,chain,gate,out,device,count=400):
  assert count%2==0
  output=out/"eval"
  output.mkdir(exist_ok=True)
  labels=["base"]+[f"{name}_{k}" for name in "ABCD" for k in (200,400)]
  n=count*len(labels)
  e=corridor(n,device,prep,configure=paired_startup(len(labels)))
  pool,sw=e.spawns,e.hurdle_switch
  arm=e._env_ids.remainder(len(labels))
  from k1_course.hurdle_gate import install_eval
  install_eval(e,e._env_ids*0+2,gate,[16])
  policies=[OnnxPolicy(chain/"lower_400.onnx" if k=="base" else out/"training"/f"{k}.onnx",
                       device,cpu_threads=1) for k in labels]
  def mixed(obs):
    indices=arm[sw.active]
    result=obs["actor"].new_empty((len(indices),23))
    for j,policy in enumerate(policies):
      idx=(indices==j).nonzero(as_tuple=True)[0]
      if idx.numel():
        result[idx]=policy({"actor":obs["actor"][idx]})
    return result
  sw.policy=mixed
  start=time.monotonic()
  actor = NavigationOnnxPolicy(prep/"upper_400.onnx",device)
  rng = np.random.default_rng(2026121302)
  c = SpawnClearance(e.env,e.course)
  extra = []
  while len(extra)<count:
    x = rng.uniform(-.22,.22)
    y = e.course.L-.38+rng.uniform(-.27,.27)
    heading = -np.pi/2+rng.uniform(-.32,.32)
    z = c.find_height(x,y,e.course.ground_height(x,y),heading)
    if z is not None:
      extra.append([x,y,z,heading])
  starts = pool.poses.new_tensor(extra)
  assert starts.shape==(count,4) and len(torch.unique(starts,dim=0))==count
  poses = starts.repeat_interleave(len(labels),dim=0)
  def fixed(env,ids):
    pool._write_reset(env,ids,torch.zeros_like(ids),poses[ids])
  e.env.event_manager.get_term_cfg("reset_base").func = fixed
  obs = e.reset(seed=7341)
  torch.testing.assert_close(e._position()[:,:2],poses[:,:2],atol=1.e-4,rtol=0.)
  verify_starts(e,len(labels))
  live = torch.ones_like(sw.active)
  keys = "goal_reached fallen numerical_failure time_outs wall_contact_starts hurdle_mode_wall_starts".split()
  sums = {k:torch.zeros_like(e.last_command[:,0]) for k in keys+["entry_m","steps","abs_x","abs_roll","entries","heading_cos"]}
  hits = torch.zeros_like(e.section_rewards.hurdle_hit)
  passed = torch.zeros_like(sw.starts)
  apply = sw.apply
  step = e.preparation.step
  valid_step=torch.zeros_like(live)
  def capture(command,running):
    result = apply(command,running)
    valid = live & running
    valid_step.copy_(valid)
    use = valid & sw.active
    gravity = e._robot.projected_gravity_b
    sums["steps"] += use
    sums["abs_x"] += use*e._position()[:,0].abs()
    sums["abs_roll"] += use*torch.atan2(-gravity[:,1],-gravity[:,2]).rad2deg().abs()
    sums["heading_cos"] += use*(-e._robot.heading_w.sin())
    sums["entries"] += valid & e.preparation.entry
    sums["entry_m"] += (valid & e.preparation.entry)*(sw.distance-e.course.hurdle_thickness/2)
    passed.copy_(torch.maximum(passed,sw.landing.index*valid))
    return result
  def contacts(pos,advance,cleared,eligible,contact):
    # Include pre- and post-landing contacts, as in the PART 1 observational run.
    for b,sensor in enumerate(e.section_rewards.hurdle_sensors):
      data=sensor.data
      hit=(data.found>0).flatten(1).any(1)|(data.force_history.abs()>1.e-6).flatten(1).any(1)
      hits[:,b] |= valid_step & hit
    return step(pos,advance,cleared,eligible,contact)
  sw.apply = capture
  e.preparation.step = contacts
  for j in range(e.max_episode_length):
    obs,_,done,info = e.step(actor.actor({"actor":obs["policy"]}))
    for k in keys:
      sums[k] += live*info[k]
    live &= ~done.bool()
    if j%50==0: print("step",j,int(live.sum()),time.monotonic()-start,flush=True)
    if not live.any():
      break
  assert not live.any()
  e.close()
  all_results={}
  for j,k in enumerate(labels):
    rows = slice(j,None,len(labels))
    data = {name:t[rows].cpu().numpy() for name,t in sums.items()}
    trials = {name:t.tolist() for name,t in data.items()}
    trials.update(passed=passed[rows].tolist(),foot_hits=hits[rows].tolist(),poses=starts.tolist())
    def metrics(s):
      goal = data["goal_reached"][s]>0
      wall = data["wall_contact_starts"][s]
      touched=hits[rows][s].cpu().numpy()
      crossed=passed[rows][s].cpu().numpy()[:,None]>=np.arange(1,4)
      clean=(~touched).all(1)&crossed.all(1)
      steps = max(1,float(data["steps"][s].sum()))
      return {**{key:int(data[key][s].sum()) for key in keys},
        "n":len(goal),"wall_free_finish":int((goal & (wall==0)).sum()),
        "foot_clean_finish":int((goal & clean).sum()),
        "all_clean_finish":int((goal & clean & (wall==0)).sum()),
        "one_switch":int((data["entries"][s]==1).sum()),
        "entry_m":float(data["entry_m"][s].sum()/max(1,data["entries"][s].sum())),
        "landings":[int((passed[rows][s]>=i).sum()) for i in (1,2,3)],
        "clean_landings":(crossed&~touched).sum(0).tolist(),
        "after_last_fall":int((crossed[:,2] & (data["fallen"][s]>0)).sum()),
        "foot_hit_trials":hits[rows][s].sum(0).tolist(),
        "abs_x_cm":None if not data["steps"][s].sum() else 100*float(data["abs_x"][s].sum())/steps,
        "abs_roll_deg":None if not data["steps"][s].sum() else float(data["abs_roll"][s].sum())/steps,
        "heading_cos":None if not data["steps"][s].sum() else float(data["heading_cos"][s].sum())/steps}
    summary = dict(all=metrics(slice(None)),dev=metrics(slice(0,count//2)),check=metrics(slice(count//2,None)))
    all_results[k]=summary
    print(k,summary["all"],flush=True)
    (output/f"{k}.json").write_text(json.dumps(dict(summary=summary,trials=trials),indent=2))
  assert not sums["numerical_failure"].any()
  select(output,all_results)


def select(output,results):
  # Choose with development cases only. A held-back comparison can veto promotion.
  def eligible(k,split):
    b=results["base"][split]
    a=results[k][split]
    return (a["goal_reached"]>=b["goal_reached"] and a["fallen"]<=b["fallen"]
        and a["foot_clean_finish"]>b["foot_clean_finish"] and a["wall_contact_starts"]<=b["wall_contact_starts"]
        and a["abs_roll_deg"] is not None and a["abs_roll_deg"]<=3.
        and a["one_switch"]==a["n"] and a["numerical_failure"]==0)
  def rank(k):
    a=results[k]["dev"]
    return a["foot_clean_finish"],a["goal_reached"],a["all_clean_finish"],-a["wall_contact_starts"]
  options=[k for k in results if eligible(k,"dev")]
  candidate=max(options,key=rank) if options else "base"
  chosen=candidate if eligible(candidate,"check") else "base"
  (output/"selection.json").write_text(json.dumps(dict(development=candidate,selected=chosen,results=results),indent=2))
  with (output/"metrics.csv").open("w",newline="") as f:
    rows=[dict(model=k,split=split,**m) for k,s in results.items() for split,m in s.items()]
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  print("candidate",candidate,"selected",chosen,flush=True)


if __name__=="__main__":
  p=argparse.ArgumentParser()
  for name in ("prep","gate","chain","out"):p.add_argument("--"+name,type=Path,required=True)
  p.add_argument("--device",default="cpu")
  p.add_argument("--count",type=int,default=400)
  run(**vars(p.parse_args()))

