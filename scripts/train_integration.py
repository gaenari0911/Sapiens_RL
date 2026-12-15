import argparse
from pathlib import Path
import json
import torch
from integration_tasks import PairedTasks


def parse():
  p=argparse.ArgumentParser()
  for key in ("road","align","push","study","out","prep","gate","chain","bank","corners"):
    p.add_argument("--"+key,type=Path,required=True)
  p.add_argument("--device",default="cpu")
  p.add_argument("--smoke",action="store_true")
  p.add_argument("--push-ab",action="store_true",help="Two teacher-assisted arms, preserve early push in B")
  p.add_argument("--updates",type=int,default=100)
  p.add_argument("--steps",type=int,default=8)
  a=p.parse_args()
  a.paired=True
  a.pair_width=2
  if a.smoke:
    a.steps,a.updates=2,2
    a.accepted=a.prep/"training/model_399.pt"
  else:
    key=json.loads((a.study/"evaluation.json").read_text())["accepted"]
    a.accepted=a.study/f"return_{key}.pt" if key else None
  return a

from copy import deepcopy
from dataclasses import replace
from time import monotonic
from mjlab.rl import MjlabOnPolicyRunner
from k1_course.integration_ppo import initialize,coefficient
from train_navigation import ppo_config

TASKS=("flat","rough","corner","stairs","zigzag","alignment","push","return")
ARMS=("ppo","distill")

def arms(a):
  return ("A_decay","B_push10") if a.push_ab else ARMS


class View:
  num_actions=3
  def __init__(self,tasks,j):
    self.tasks=tasks
    self.j=j
    self.num_envs=tasks.n
    self.device=tasks.device
    self.unwrapped=tasks.envs[0].unwrapped
    self.cfg=replace(tasks.envs[0].cfg,num_envs=self.num_envs)
  def get_observations(self):
    return self.tasks.obs[self.j::2]


def learners(task,a):
  source=torch.load(a.road,map_location="cpu",weights_only=True)
  cfg=ppo_config(41,a.steps,task.n)
  cfg["algorithm"].update(class_name="k1_course.integration_ppo:IntegrationPPO",learning_rate=3.e-4,
                          schedule="fixed",desired_kl=None)
  result=[]
  for j in range(2):
    view=View(task,j)
    runner=MjlabOnPolicyRunner(view,deepcopy(cfg),None,a.device)
    for name in ("actor","critic"):
      initialize(getattr(runner.alg,name),source[name+"_state_dict"])
    with torch.no_grad():
      ob=view.get_observations()
      pred=runner.alg.actor(ob)
      expected=task.teachers[0]({"policy":ob["policy"][:,:29]})
      torch.testing.assert_close(pred,expected,atol=3.e-5,rtol=1.e-5)
    runner.alg.train_mode()
    result.append(runner)
  return result,cfg


def paired_sample(rng,call):
  state=rng.get_rng_state()
  results=[]
  for idx in range(2):
    rng.set_rng_state(state)
    results.append(call(idx))
  return results


def save(a,runners,cfg,it):
  for j,r in enumerate(runners):
    p=a.out/f"{arms(a)[j]}_{it}.pt"
    r.current_learning_iteration=it-1
    r.save(str(p),dict(runner_cfg=cfg,arm=arms(a)[j],input_flags=["align","push","after_goal"],
           command_limits=[1.,.65,.65,1.],source=str(a.road),teacher=str(a.accepted) if a.accepted else None))
    raw=torch.load(p,map_location=a.device,weights_only=True)
    for k,x in r.alg.actor.state_dict().items():
      torch.testing.assert_close(x,raw["actor_state_dict"][k])
    for key in ("actor_state_dict","critic_state_dict"):
      assert all(torch.isfinite(x).all() for x in raw[key].values())
  if a.push_ab:
    (a.out/f"ready_{it}").write_text("verified\n")


def train(a):
  a.out.mkdir(parents=True,exist_ok=True)
  if (a.out/"rollouts.jsonl").exists():raise FileExistsError(a.out)
  task=PairedTasks(a,2252)
  try:
    runners,cfg=learners(task,a)
    alg=[r.alg for r in runners]
    alg[1].keep_start=a.push_ab
    rng=torch.cuda if task.obs["policy"].is_cuda else torch
    torch.manual_seed(41)
    quotas=(torch.bincount(task.labels)*a.steps).tolist()
    if a.push_ab and not a.smoke:
      assert task.n==360 and a.steps==16 and a.updates==400 and a.accepted is None
      assert quotas==[576]*5+[960]*3
    settings=dict(arms=arms(a),args=vars(a),runner_cfg=cfg,env_sizes=task.sizes,quotas=dict(zip(TASKS,quotas)),
                  seed=41,spawn_seed=2252,return_supervised=bool(a.accepted))
    (a.out/"settings.json").write_text(json.dumps(settings,indent=2,default=str))
    print("training",settings["quotas"],"return teacher",a.accepted,flush=True)
    t0=monotonic()
    for it in range(1,a.updates+1):
      first=monotonic()
      totals=torch.zeros(2,8,5,device=a.device)
      alg[1].weight=coefficient(it,a.updates)
      if a.push_ab:
        alg[0].weight=alg[1].weight
      with torch.no_grad():
        for tick in range(a.steps):
          before=task.obs
          actions=paired_sample(rng,lambda j:alg[j].act(before[j::2]))
          if it==1 and tick==0:
            torch.testing.assert_close(*actions,rtol=1.e-4,atol=1.e-4)
          reward,done,timeout,goal,fall,wall,lane=task.step(torch.stack(actions,1).flatten(0,1))
          for j in range(2):
            sl=slice(j,None,2)
            alg[j].transition.observations["control"].copy_(before["control"][sl])
            alg[j].process_env_step(task.obs[sl],reward[sl],done[sl],{"time_outs":timeout[sl]})
            counts=torch.stack((done,goal,fall,wall,lane),1).float()
            totals[j].index_add_(0,task.labels,counts[sl])
        for j in range(2):
          alg[j].compute_returns(task.obs[j::2])
          assert alg[j].storage.step==a.steps
      starts=[int(x.storage.observations["early"].sum()) for x in alg]
      if it==1 and a.push_ab and not a.smoke:
        assert starts==[600,600],starts
      loss=paired_sample(rng,lambda j:alg[j].update())
      rec=dict(update=it,early=starts,weight=alg[1].weight,loss=loss,seconds=round(monotonic()-first,2),
               elapsed=round(monotonic()-t0,1),counts=totals.int().tolist())
      with (a.out/"rollouts.jsonl").open("a") as f:f.write(json.dumps(rec)+"\n")
      if it<=2 or it%10==0:
        print("update",it,rec["seconds"],rec["elapsed"],"mse",[round(l["teacher_mse"],4) for l in loss],flush=True)
      if (it in (a.updates//2,a.updates)) or (a.push_ab and it%100==0):
        save(a,runners,cfg,it)
    assert any(not torch.equal(v,alg[1].actor.state_dict()[k]) for k,v in alg[0].actor.state_dict().items() if "mlp" in k)
  finally:task.close()


if __name__=="__main__":
  train(parse())

