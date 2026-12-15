import argparse
from pathlib import Path
from k1_course.goal_return import make_env

def args():
  p=argparse.ArgumentParser()
  for n in ('bank','prep','chain','gate','corners','out'):
    p.add_argument('--'+n,type=Path,required=True)
  p.add_argument('--device',default='cpu')
  p.add_argument('--smoke',action='store_true')
  return p.parse_args()

import json,math,time
import numpy as np
import torch
from train_navigation import NavigationRunner,ppo_config
from export_navigation import checkpoint_actor


def indices():
  return np.random.default_rng(1351).permutation(209)


def train(a):
  a.out.mkdir(parents=True,exist_ok=False)
  train_n,corner_n,steps,milestones=(3,2,4,(1,)) if a.smoke else (150,100,16,(200,400))
  source=a.prep/"training/model_399.pt"
  torch.manual_seed(41)
  start=time.monotonic()
  mapping=indices()[:train_n].tolist()+[-1]*corner_n
  e=make_env(a,mapping)
  try:
    cfg=ppo_config(41,steps,len(mapping))
    runner=NavigationRunner(e,cfg,None,a.device)
    runner.load(str(source),map_location=a.device)
    assert runner.current_learning_iteration==399
    alg=runner.alg
    alg.learning_rate=alg.optimizer.param_groups[0]['lr']
    print("restored",source,alg.learning_rate,"rows",train_n,corner_n,"steps",steps,flush=True)
    (a.out/"settings.json").write_text(json.dumps(dict(mapping=mapping,held_out=indices()[train_n:].tolist(),
        args=vars(a),steps=steps,initial_lr=alg.learning_rate,source=source,updates=milestones),default=str))
    obs=e.get_observations()
    if a.smoke:
      chosen=e._env_ids[[1,3]]
      old=e.env.sim.data.qpos.clone()
      obs=e.reset(env_ids=chosen)
      torch.testing.assert_close(old[[0,2,4]],e.env.sim.data.qpos[[0,2,4]])
    for it in range(1,max(milestones)+1):
      tick=time.monotonic()
      stats={}
      with torch.inference_mode():
        for _ in range(steps):
          act=alg.act(obs)
          obs,reward,done,info=e.step(act)
          if info["numerical_failure"].any() or not torch.isfinite(reward).all():
            raise RuntimeError("nonfinite rollout")
          alg.process_env_step(obs,reward,done,info)
          t=info["reward_terms"]
          for name,val in dict(reward=reward,dist=t["return_distance"],turn=t["return_turn"],
                corner=t["corner_once"]/3,lane=t["lane_once"]/5,finish=info["goal_reached"],
                falls=info["fallen"],timeout=info["time_outs"],walls=info["wall_contact_starts"]).items():
            stats[name]=stats.get(name,0)+torch.stack((val[:train_n].sum(),val[train_n:].sum()))
        alg.compute_returns(obs)
      loss=alg.update()
      assert all(math.isfinite(x) for x in loss.values())
      rec=dict(it=it,seconds=round(time.monotonic()-tick,3),elapsed=round(time.monotonic()-start,2),
               lr=alg.learning_rate,loss=loss,**{k:x.tolist() for k,x in stats.items()})
      assert rec["lane"][1]==0 and rec["corner"][1]==0
      with (a.out/"train.jsonl").open("a") as f:
        f.write(json.dumps(rec)+"\n")
      if it<4 or it%10==0:
        print("update",it,rec["seconds"],rec["elapsed"],rec["lane"],rec["finish"],flush=True)
      if it in milestones:
        runner.current_learning_iteration=399+it
        path=a.out/f"return_{it}.pt"
        runner.save(str(path),dict(additional_updates=it))
        restored=checkpoint_actor(torch.load(path,weights_only=True,map_location="cpu"),e.cfg,a.device)
        with torch.inference_mode():
          torch.testing.assert_close(restored(obs),alg.actor(obs))
        print("verified",path,flush=True)
  finally:
    e.close()


if __name__=="__main__":
  train(args())

