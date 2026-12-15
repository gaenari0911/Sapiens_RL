"""Paired trials with no switch, fixed switch and learned upper mode selection."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from k1_course.hurdle_chain import corridor
from k1_course.navigation_policy import NavigationOnnxPolicy
from k1_course.policy import OnnxPolicy
from k1_course.spawns import SpawnClearance


@torch.no_grad()
def run(prep, chain, output, device, candidate=None, updates=None):
  labels = ["walk","200","400"] if candidate is None else ["walk","fixed"]+[str(u) for u in updates]
  n = 100*len(labels)
  e = corridor(n,device,prep)
  pool,sw = e.spawns,e.hurdle_switch
  arm = e._env_ids.remainder(len(labels))
  sw.switch_distance = torch.where(arm==0, -1., .50)
  if candidate is None:
    policies = {k:OnnxPolicy(chain/f"lower_{k}.onnx",device,cpu_threads=1) for k in (200,400)}
    def mixed(obs):
      indices = arm[sw.active]
      result = obs["actor"].new_empty((len(indices),23))
      assert (indices!=0).all()
      for j,k in enumerate((200,400),1):
        idx = (indices==j).nonzero(as_tuple=True)[0]
        if idx.numel():
          result[idx] = policies[k]({"actor":obs["actor"][idx]})
      return result
    sw.policy = mixed
  else:
    from k1_course.hurdle_gate import install_eval
    sw.policy = OnnxPolicy(chain/f"lower_{candidate}.onnx",device,cpu_threads=1)
    install_eval(e,arm,output.parent,updates)
  actor = NavigationOnnxPolicy(prep/"upper_400.onnx",device)
  rng = np.random.default_rng(131207 if candidate is None else 131213)
  c = SpawnClearance(e.env,e.course)
  extra = []
  while len(extra)<100:
    x = rng.uniform(-.22,.22)
    y = e.course.L-.38+rng.uniform(-.27,.27)
    heading = -np.pi/2+rng.uniform(-.32,.32)
    z = c.find_height(x,y,e.course.ground_height(x,y),heading)
    if z is not None:
      extra.append([x,y,z,heading])
  starts = pool.poses.new_tensor(extra)
  assert starts.shape==(100,4)
  poses = starts.repeat_interleave(len(labels),dim=0)
  def fixed(env,ids):
    pool._write_reset(env,ids,torch.zeros_like(ids),poses[ids])
  e.env.event_manager.get_term_cfg("reset_base").func = fixed
  obs = e.reset(seed=7341)
  torch.testing.assert_close(e._position()[:,:2],poses[:,:2],atol=1.e-4,rtol=0.)
  live = torch.ones_like(sw.active)
  keys = "goal_reached fallen numerical_failure time_outs wall_contact_starts hurdle_mode_wall_starts".split()
  sums = {k:torch.zeros_like(e.last_command[:,0]) for k in keys+["entry_m","steps","abs_x","abs_roll","entries","heading_cos"]}
  hits = torch.zeros_like(e.section_rewards.hurdle_hit)
  passed = torch.zeros_like(sw.starts)
  apply = sw.apply
  step = e.preparation.step
  def capture(command,running):
    result = apply(command,running)
    valid = live & running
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
    hits.logical_or_(live[:,None] & e.section_rewards.hurdle_hit)
    return step(pos,advance,cleared,eligible,contact)
  sw.apply = capture
  e.preparation.step = contacts
  for j in range(e.max_episode_length):
    obs,_,done,info = e.step(actor.actor({"actor":obs["policy"]}))
    for k in keys:
      sums[k] += live*info[k]
    live &= ~done.bool()
    if not live.any():
      break
  assert not live.any()
  e.close()
  for j,k in enumerate(labels):
    rows = slice(j,None,len(labels))
    data = {name:t[rows].cpu().numpy() for name,t in sums.items()}
    trials = {name:t.tolist() for name,t in data.items()}
    trials.update(passed=passed[rows].tolist(),foot_hits=hits[rows].tolist(),poses=starts.tolist())
    def metrics(s):
      goal = data["goal_reached"][s]>0
      wall = data["wall_contact_starts"][s]
      clean = ~hits[rows][s].any(1).cpu().numpy()
      steps = max(1,float(data["steps"][s].sum()))
      return {**{key:int(data[key][s].sum()) for key in keys},
        "n":len(goal),"wall_free_finish":int((goal & (wall==0)).sum()),
        "foot_clean_finish":int((goal & clean).sum()),
        "all_clean_finish":int((goal & clean & (wall==0)).sum()),
        "one_switch":int((data["entries"][s]==1).sum()),
        "entry_m":float(data["entry_m"][s].sum()/max(1,data["entries"][s].sum())),
        "landings":[int((passed[rows][s]>=i).sum()) for i in (1,2,3)],
        "foot_hit_trials":hits[rows][s].sum(0).tolist(),
        "abs_x_cm":None if not data["steps"][s].sum() else 100*float(data["abs_x"][s].sum())/steps,
        "abs_roll_deg":None if not data["steps"][s].sum() else float(data["abs_roll"][s].sum())/steps,
        "heading_cos":None if not data["steps"][s].sum() else float(data["heading_cos"][s].sum())/steps}
    summary = dict(all=metrics(slice(None)))
    print(k,summary,flush=True)
    (output/(("fixed_" if candidate is None else "gate_")+k+".json")).write_text(json.dumps(dict(summary=summary,trials=trials),indent=2))
  assert not sums["numerical_failure"].any()


if __name__=="__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--prep",type=Path,required=True)
  p.add_argument("--output",type=Path,required=True)
  p.add_argument("--device",default="cpu")
  p.add_argument("--chain",type=Path,required=True)
  p.add_argument("--candidate",type=int)
  p.add_argument("--updates",type=int,nargs="+")
  run(**vars(p.parse_args()))


