"""Evaluate a deterministic curriculum actor on the five fixed promotion seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from k1_course.curriculum import CURRICULUM_CONTRACT, STAGES
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.navigation_policy import NavigationOnnxPolicy
from k1_course.spawns import EVALUATION_POSES

SEEDS = (101, 102, 103, 104, 105)


def evaluate(env, policy, seed, spawn_case=None):
  obs = env.reset(seed=seed, spawn_case=spawn_case)
  start = env._position()[0, :2].tolist()
  region = None if spawn_case is None else env.spawns.regions[env.spawns.region.item()].name
  yaw = env._robot.heading_w.item()
  contacts = steps = second_fin_passes = 0
  hurdle_passes = hurdle_clean = hurdle_contacts = hurdle_mode_walls = 0
  while True:
    action = policy.actor({"actor": obs["policy"]})
    obs, _, done, info = env.step(action)
    steps += info["locomotion_steps"].item()
    second_fin_passes += int(info["second_fin_pass"].item())
    contacts += info["wall_contact_starts"].item()
    if env.stage == "hurdles":
      terms = info["reward_terms"]
      hurdle_passes += round(terms["hurdle_pass"].item())
      hurdle_clean += round(terms["hurdle_clean"].item() / 2)
      hurdle_contacts -= round(terms["hurdle_contact"].item())
      if env.hurdle_switch is not None:
        hurdle_mode_walls += info["hurdle_mode_wall_starts"].item()
    if done.item():
      break
  status = next(key for key in ("goal_reached", "fallen", "numerical_failure", "missed_checkpoint", "time_outs")
                if info[key].item())
  result = {"seed": seed, "start_xy": start, "end_xy": info["terminal_xy"][0].tolist(),
          "status": status, "seconds": steps * env.env.step_dt, "wall_contact_starts": contacts,
          "checkpoints": info["checkpoints"].item()}
  if env.section_rewards is not None:
    result["second_fin_passes"] = second_fin_passes
  if env.stage == "hurdles":
    result.update(hurdle_passes=hurdle_passes, clean_hurdle_passes=hurdle_clean,
                  hurdle_contacts=hurdle_contacts, hurdle_mode_wall_starts=hurdle_mode_walls,
                  hurdle_switches=info["hurdle_switch_starts"].item() if env.hurdle_switch is not None else 0)
  if spawn_case is not None:
    result.update(spawn_case=spawn_case, region=region, start_yaw=yaw)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("onnx", type=Path)
  parser.add_argument("--stage", required=True, choices=STAGES)
  trials = parser.add_mutually_exclusive_group()
  trials.add_argument("--diagnostic-seed", type=int, help="one section trial without a promotion decision")
  trials.add_argument("--spawn-suite", type=int, metavar="COUNT",
                      help="evaluate this many held-out spawns (1 to 100)")
  parser.add_argument("--spawn-mode", choices=("coverage", "diverse"), default="coverage",
                      help="sampler for the held-out suite")
  parser.add_argument("--gate-metrics", action="store_true", help="measure the physical second fin crossing")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--hurdle-switch-distance", type=float, help="entry distance from hurdle front in metres")
  parser.add_argument("--hurdle-lean-guard", action=argparse.BooleanOptionalAction, default=True,
                      help="soften continuous hurdle turning during lateral lean")
  parser.add_argument("--continuous-hurdles", action="store_true",
                      help="keep the low-hurdle policy active through the last landing")
  parser.add_argument("--hurdle-landing-switch", action="store_true",
                      help="return to walking on supported landing without waiting for scoring")
  parser.add_argument("--fixed-hurdle-actor", action="store_true")
  parser.add_argument("--hurdle-onnx", type=Path)
  parser.add_argument("--locomotion-onnx", type=Path)
  args = parser.parse_args()
  if args.spawn_suite is not None and not 1 <= args.spawn_suite <= EVALUATION_POSES:
    parser.error("--spawn-suite must be between 1 and 100")
  if args.hurdle_onnx and args.stage != "hurdles":
    parser.error("--hurdle-onnx requires --stage hurdles")
  policy = NavigationOnnxPolicy(args.onnx, args.device)
  if policy.contract != CURRICULUM_CONTRACT:
    parser.error("curriculum evaluation requires a curriculum ONNX")
  lower = {"locomotion_onnx": str(args.locomotion_onnx.resolve())} if args.locomotion_onnx else {}
  env = NavigationEnv(NavigationCfg(stage=args.stage, lap_observations=policy.lap_observations,
                                    reward_mode="section_v1" if args.gate_metrics or args.stage == "hurdles" else "baseline",
                                    fixed_hurdle_actor=args.fixed_hurdle_actor,
                                    hurdle_landing_switch=args.hurdle_landing_switch,
                                    continuous_hurdles=args.continuous_hurdles,
                                    hurdle_lean_guard=args.hurdle_lean_guard,
                                    hurdle_switch_distance=(args.hurdle_switch_distance
                                                            if args.hurdle_switch_distance is not None else .85),
                                    hurdle_onnx=str(args.hurdle_onnx.resolve()) if args.hurdle_onnx else None,
                                    max_forward_speed=policy.limits[0].item(),
                                    spawn_mode=args.spawn_mode if args.spawn_suite else "fixed", **lower),
                      device=args.device)
  try:
    with torch.inference_mode():
      seeds = SEEDS if args.diagnostic_seed is None else (args.diagnostic_seed,)
      rows = ([evaluate(env, policy, 10000 + i, i) for i in range(args.spawn_suite)]
              if args.spawn_suite else [evaluate(env, policy, seed) for seed in seeds])
  finally:
    env.close()
  n = len(rows)
  success = sum(r["status"] == "goal_reached" for r in rows) / n
  collision = sum(r["wall_contact_starts"] > 0 for r in rows) / n
  fall = sum(r["status"] == "fallen" for r in rows) / n
  numerical_failures = sum(r["status"] == "numerical_failure" for r in rows)
  passed = None
  if args.diagnostic_seed is None and args.spawn_suite is None:
    passed = success >= 0.8 and collision <= 0.2 and fall <= 0.2 and numerical_failures == 0
  index = STAGES.index(args.stage)
  result = {"stage": args.stage, "upper_onnx": str(args.onnx),
            "upper_sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
            "lower_onnx": env.cfg.locomotion_onnx,
            "lower_sha256": hashlib.sha256(Path(env.cfg.locomotion_onnx).read_bytes()).hexdigest(),
            "episode_budget_steps": env.max_episode_length, "episodes": rows,
            "success_rate": success, "collision_episode_rate": collision, "fall_rate": fall,
            "numerical_failures": numerical_failures,
            "minimum_success": 0.8, "maximum_collision": 0.2, "maximum_fall": 0.2,
            "passed": passed, "next_stage": STAGES[index + 1] if passed and index + 1 < len(STAGES) else None}
  if args.spawn_suite is not None:
    result["evaluation_start"] = "held_out_spawns"
    result["spawn_mode"] = args.spawn_mode
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open("x") as f:
    json.dump(result, f, indent=2)
    f.write("\n")
  print(json.dumps(result))


if __name__ == "__main__":
  main()
