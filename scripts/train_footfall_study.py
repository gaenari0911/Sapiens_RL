"""Four independent RSL-RL learners, one vectorised physics step for all worlds."""
import argparse, json, time, math
from dataclasses import asdict,replace
from pathlib import Path
import torch
import onnx
from k1_course.footfall_study import ARMS, FootfallStudy, CENTERS_M, SIGMA_M
from k1_course.hurdle_chain import HurdleChain
from train_hurdle import HurdleRunner
from train_hurdle_chain import verify
from train_navigation import ppo_config


class Slice:
  def __init__(self,env,j,n):
    self.rows=slice(j*n,(j+1)*n)
    self.env=env
    self.num_actions=env.num_actions
    self.num_envs=n
    self.cfg=replace(env.cfg,num_envs=n)
    self.device=env.device
    self.unwrapped=env.unwrapped
    self.max_episode_length=env.max_episode_length
    self.episode_length_buf=env.episode_length_buf[self.rows]
  def get_observations(self):
    return self.env.get_observations()[self.rows]


def save(runner,root,arm,i):
  name=f"{arm}_{i}"
  runner.current_learning_iteration=1499+i
  tmp=root/(name+".tmp")
  runner.save(str(tmp),dict(study_arm=arm,additional_updates=i))
  tmp.replace(root/(name+".pt"))
  runner.export_policy_to_onnx(str(root),name+".onnx")
  file=root/(name+".onnx")
  graph=onnx.load(file)
  for v in (*graph.graph.input,*graph.graph.output):
    v.type.tensor_type.shape.dim[0].dim_param="batch"
  onnx.checker.check_model(graph)
  onnx.save(graph,file)
  verify(runner,file)
  runner.alg.train_mode()


def train(a):
  start=time.monotonic()
  a.out.mkdir(parents=True,exist_ok=False)
  n=a.n
  study=FootfallStudy(n,a.device,a.chain,a.gate)
  env=HurdleChain(4*n,a.device,a.prep,study=study)
  root=a.out
  try:
    runners=[]
    source=a.chain/"training/model_1499.pt"
    for j in range(4):
      view=Slice(env,j,n)
      cfg=ppo_config(41,24,n)
      runner=HurdleRunner(view,cfg,None,a.device)
      runner.load(str(source),map_location=a.device)
      assert runner.current_learning_iteration==1499
      runner.alg.learning_rate=runner.alg.optimizer.param_groups[0]["lr"]
      verify(runner,a.chain/"lower_400.onnx")
      runner.alg.train_mode()
      runners.append(runner)
    assert len({id(r.alg.optimizer) for r in runners})==4
    obs=env.get_observations()
    for r in runners:
      torch.testing.assert_close(obs["policy"][:n],obs["policy"][r.env.rows],atol=2e-4,rtol=1e-4)
    settings=dict(resume=str(source),sizes=env.sizes,per_arm=n,steps=24,updates=a.updates,
        seed=41,arm_rows=[torch.bincount(env.group[r.env.rows]).tolist() for r in runners],
        centers=CENTERS_M,sigma=SIGMA_M,lr=runners[0].alg.learning_rate,
        config=asdict(runners[0].env.cfg),arms=list(ARMS))
    print("verified",settings,flush=True)
    (root/"settings.json").write_text(json.dumps(settings,indent=2))
    rng=torch.cuda if obs["policy"].is_cuda else torch
    torch.manual_seed(41)
    for it in range(1,max(a.updates)+1):
      clock=time.monotonic()
      stats={}
      with torch.inference_mode():
        for tick in range(24):
          state=rng.get_rng_state()
          actions=[]
          for r in runners:
            rng.set_rng_state(state)
            actions.append(r.alg.act(obs[r.env.rows]))
          obs,rew,done,info=env.step(torch.cat(actions))
          if info["numerical_failure"].any() or not torch.isfinite(rew).all():
            raise RuntimeError("invalid lower rollout")
          for r in runners:
            sl=r.env.rows
            r.alg.process_env_step(obs[sl],rew[sl],done[sl],{"time_outs":info["time_outs"][sl]})
          terms=info["reward_terms"]
          for key,val in dict(reward=rew,plant=terms["plant"],edge=terms["edge_clearance"],
                  extra=terms["clean_extra"],wall=terms["wall"],landed=info["landed"],
                  clean=info["clean"],fail=terms["fall_or_exit"]<0,done=done).items():
            stats[key]=stats.get(key,0)+val.view(4,n).sum(1)
        for r in runners:
          r.alg.compute_returns(obs[r.env.rows])
      losses=[]
      state=rng.get_rng_state()
      for r in runners:
        rng.set_rng_state(state)
        loss=r.alg.update()
        assert all(math.isfinite(x) for x in loss.values())
        losses.append(loss)
      rec=dict(it=it,seconds=round(time.monotonic()-clock,2),elapsed=round(time.monotonic()-start,1),
               lr=[r.alg.learning_rate for r in runners],loss=losses,**{k:v.tolist() for k,v in stats.items()})
      assert rec["plant"][0]==0 and not any(rec["edge"][:2]) and not any(rec["extra"][:3])
      with (root/"results.jsonl").open("a") as f:
        f.write(json.dumps(rec)+"\n")
      if it<4 or it%10==0:
        print("update",it,rec["seconds"],rec["elapsed"],"plant",rec["plant"],"extra",rec["extra"],flush=True)
      if it in a.updates:
        for j,r in enumerate(runners):
          save(r,root,ARMS[j],it)
        (root/f"verified_{it}").write_text("four checkpoints and batched exports checked\n")
        print("milestone",it,flush=True)
  finally:
    env.close()


if __name__=="__main__":
  p=argparse.ArgumentParser()
  for name in ("prep","gate","chain","out"):p.add_argument("--"+name,type=Path,required=True)
  p.add_argument("--n",type=int,default=128)
  p.add_argument("--device",default="cpu")
  p.add_argument("--updates",type=int,nargs="+",default=[200,400])
  train(p.parse_args())

