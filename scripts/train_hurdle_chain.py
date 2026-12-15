"""Resume original D+400 with three real hurdles, no distillation."""
import argparse
from pathlib import Path
from dataclasses import asdict
import json
import torch
import onnx
from train_hurdle import HurdleRunner
from train_navigation import ppo_config
from k1_course.policy import OnnxPolicy
from k1_course.hurdle_chain import HurdleChain


@torch.no_grad()
def verify(runner, path):
  env = runner.env
  ref = OnnxPolicy(path, env.device, cpu_threads=1)
  obs = env.get_observations()
  torch.testing.assert_close(runner.get_inference_policy(env.device)(obs),
                             ref({"actor":obs["policy"]}),rtol=2e-4,atol=2e-4)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--device",default="cpu")
  p.add_argument("--prep",type=Path,required=True)
  p.add_argument("--resume",type=Path,required=True)
  p.add_argument("--output",type=Path,required=True)
  p.add_argument("--num-envs",type=int,default=128)
  p.add_argument("--updates",type=int,nargs="+",default=[100,200,400])
  args = p.parse_args()
  args.output.mkdir(parents=True,exist_ok=False)
  env = HurdleChain(args.num_envs,args.device,args.prep)
  try:
    config = ppo_config(env.cfg.seed,24,env.num_envs)
    config["experiment_name"] = "hurdle_chain"
    runner = HurdleRunner(env,config,str(args.output),args.device)
    runner.load(str(args.resume),map_location=args.device)
    base = runner.current_learning_iteration
    assert base==1099
    runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
    verify(runner,args.prep/"hurdle_batched.onnx")
    settings = dict(resume=str(args.resume),start_lr=runner.alg.learning_rate,
      steps_per_env=24, command=[.50,0,0],teacher=False,hurdle_cfg=asdict(env.cfg),
      milestones=args.updates,bank_counts=env.sizes,group_rows=torch.bincount(env.group).tolist())
    print("D+400 verified",settings,flush=True)
    (args.output/"settings.json").write_text(json.dumps(settings,indent=2))
    runner.checkpoint_iterations = {base+i for i in args.updates}
    prev = 0
    for stop in args.updates:
      runner.current_learning_iteration = base+prev+1
      runner.learn(num_learning_iterations=stop-prev)
      assert (args.output/f"model_{base+stop}.pt").is_file()
      name = f"lower_{stop}.onnx"
      runner.export_policy_to_onnx(str(args.output.parent), name)
      path = args.output.parent/name
      graph = onnx.load(path)
      for item in [*graph.graph.input,*graph.graph.output]:
        item.type.tensor_type.shape.dim[0].dim_param = "batch"
      onnx.checker.check_model(graph)
      onnx.save(graph,path)
      verify(runner,path)
      print("Verified milestone",stop,flush=True)
      prev = stop
  finally:
    env.close()


if __name__ == "__main__":
  main()

