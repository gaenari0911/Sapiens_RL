"""Replay a chained lower model with the original fixed or a trained upper gate."""
import argparse
from pathlib import Path

from k1_course.hurdle_chain import corridor
from k1_course.navigation_policy import NavigationOnnxPolicy
from k1_course.policy import OnnxPolicy
from view_curriculum import replay


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--case",type=int,choices=range(20),default=0)
  p.add_argument("--extra",type=int,choices=(0,100,200,400),default=400)
  p.add_argument("--gate",type=Path,help="optional trained gate_N.jit")
  a = p.parse_args()
  prep = Path("logs/upper-hurdle-prep-20261212T1422Z")
  lower = Path("logs/hurdle-chain-20261212T1543Z")/f"lower_{a.extra}.onnx"
  if a.gate and not a.gate.is_file():
    p.error(f"missing {a.gate}")
  if a.extra and not lower.is_file():
    p.error(f"missing {lower}")
  env = corridor(1,"cpu",prep)
  try:
    actor = NavigationOnnxPolicy(prep/"upper_400.onnx","cpu")
    if a.extra:
      env.hurdle_switch.policy = OnnxPolicy(lower,"cpu",cpu_threads=1)
    mode = "fixed 50 cm"
    if a.gate:
      from k1_course.hurdle_gate import install_eval
      k = int(a.gate.stem.split("_")[-1])
      install_eval(env,env._env_ids+2,a.gate.parent,[k])
      mode = f"gate {k}"
    label = f"D+400 +{a.extra} | {mode} | case {a.case}"
    replay(env,actor,7341,label,a.case*5)
  finally:
    env.close()


if __name__=="__main__":
  main()

