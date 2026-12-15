"""Play a saved paired evaluation pose with an original or fine-tuned lower actor."""
import argparse
import json
from pathlib import Path
import torch
from k1_course.hurdle_chain import corridor
from k1_course.hurdle_gate import install_eval
from k1_course.navigation_policy import NavigationOnnxPolicy
from k1_course.policy import OnnxPolicy
from view_curriculum import replay


def main():
  p=argparse.ArgumentParser()
  p.add_argument("--study",type=Path,default=Path("logs/footfall-abcd-20261212T1703Z"))
  p.add_argument("--model",default="selected",choices=["selected","base"]+[f"{a}_{n}" for a in "ABCD" for n in (200,400)])
  p.add_argument("--case",type=int,default=0)
  args=p.parse_args()
  study=args.study
  label=args.model
  if label=="selected":
    label=json.loads((study/"eval/selection.json").read_text())["selected"]
  poses=json.loads((study/"eval/base.json").read_text())["trials"]["poses"]
  if not 0<=args.case<len(poses):
    p.error(f"use a case between 0 and {len(poses)-1}")
  prep=Path("logs/upper-hurdle-prep-20261212T1422Z")
  actor=NavigationOnnxPolicy(prep/"upper_400.onnx","cpu")
  env=corridor(1,"cpu",prep)
  try:
    lower=Path("logs/hurdle-chain-20261212T1543Z/lower_400.onnx") if label=="base" else study/"training"/f"{label}.onnx"
    env.hurdle_switch.policy=OnnxPolicy(lower,"cpu",cpu_threads=1)
    install_eval(env,env._env_ids+2,Path("logs/hurdle-gate-20261212T1607Z"),[16])
    start=env.spawns.poses.new_tensor(poses[args.case])[None]
    def fixed(low,ids):
      env.spawns._write_reset(low,ids,torch.zeros_like(ids),start[ids])
    env.env.event_manager.get_term_cfg("reset_base").func=fixed
    replay(env,actor,7341,f"D+400 +400 / {label} / gate 16 / {args.case}")
  finally:
    env.close()


if __name__=="__main__":
  main()
