"""Replay an upper PPO ONNX from a curriculum spawn in the MuJoCo GUI."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import torch

from k1_course.curriculum import CURRICULUM_CONTRACT, STAGES
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.navigation_policy import COMMAND_LIMITS, NavigationOnnxPolicy
from k1_course.soccer_straight_push import SoccerStraightPush


def replay(env: NavigationEnv, policy: NavigationOnnxPolicy, seed: int, label: str | None = None,
           spawn_case: int | None = None) -> None:
  sim = env.unwrapped.sim
  model = sim.mj_model
  display_data = mujoco.MjData(model)
  obs = env.reset(seed=seed, spawn_case=spawn_case)
  total = dict(walls=0, passed=0, clean=0, hurdle_contacts=0)
  with mujoco.viewer.launch_passive(model, display_data) as viewer, torch.inference_mode():
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = env.unwrapped.scene["robot"].indexing.root_body_id
    viewer.cam.distance = 3.0
    while viewer.is_running():
      start = time.monotonic()
      display_data.qpos[:] = sim.data.qpos[0].numpy()
      display_data.qvel[:] = sim.data.qvel[0].numpy()
      if label or env.hurdle_switch is not None:
        lower = "ROBOTIS walk"
        if env.hurdle_switch is not None and env.hurdle_switch.active.item():
          lower = "Hurdle actor"
        viewer.set_texts([(
          mujoco.mjtFontScale.mjFONTSCALE_150.value,
          mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
          label or "Upper PPO", f"{lower} | hurdles {total['passed']} | walls {total['walls']}",
        )])
      viewer.sync(state_only=True)
      action = policy.actor({"actor": obs["policy"]})
      obs, _, done, info = env.step(action)
      total["walls"] += int(info["wall_contact_starts"].item())
      for key, term, factor in (("passed", "hurdle_pass", 1), ("clean", "hurdle_clean", 2),
                                ("hurdle_contacts", "hurdle_contact", -1)):
        value = info["reward_terms"].get(term)
        if value is not None:
          total[key] += round(value.item() / factor)
      if env.straight_push is not None and info["alignment_for_push"].item():
        cosine, heading, error, _ = info["push_alignment_stats"][0].tolist()
        print(f"aligned: cosine={cosine:.5f}, heading cosine={heading:.5f}, "
              f"target error={error:.3f} m; pushing at {env.straight_push.speed:.2f} m/s", flush=True)
      if done.item():
        status = next(key for key in ("goal_reached", "fallen", "numerical_failure",
                                     "missed_checkpoint", "time_outs", "alignment_ball_disturbed")
                      if key in info and info[key].item())
        switches = info.get("hurdle_switch_starts")
        print(f"{env.stage} seed={seed}: {status}, xy={info['terminal_xy'][0].tolist()}, "
              f"hurdles={total['passed']}, clean={total['clean']}, hurdle contacts={total['hurdle_contacts']}, "
              f"walls={total['walls']}, switches={0 if switches is None else switches.item()}", flush=True)
        total = dict.fromkeys(total, 0)
        if env.alignment_starts is None:
          obs = env.reset(seed=seed, spawn_case=spawn_case)
        elif env.straight_push is None:
          cosine, heading, error, _ = info["alignment_stats"][0].tolist()
          print(f"cosine={cosine:.5f}, heading cosine={heading:.5f}, target error={error:.3f} m", flush=True)
      time.sleep(max(0.0, env.step_dt - (time.monotonic() - start)))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("onnx", type=Path)
  parser.add_argument("--stage", required=True, choices=STAGES)
  parser.add_argument("--seed", type=int, default=101)
  parser.add_argument("--reward-mode", choices=("soccer_align55",),
                      help="use the soccer alignment task and varied kickoff poses")
  parser.add_argument("--alignment-cosine", type=float, default=.98)
  parser.add_argument("--alignment-heading-deg", type=float, default=20.)
  parser.add_argument("--push-speed", type=float, help="walk straight after alignment, in m/s")
  parser.add_argument("--hurdle-lean-guard", action=argparse.BooleanOptionalAction, default=True,
                      help="soften continuous hurdle turning during lateral lean")
  parser.add_argument("--continuous-hurdles", action="store_true",
                      help="keep the low-hurdle policy active through the last landing")
  parser.add_argument("--hurdle-landing-switch", action="store_true",
                      help="return to walking on supported landing without waiting for scoring")
  parser.add_argument("--fixed-hurdle-actor", action="store_true")
  parser.add_argument("--hurdle-onnx", type=Path, help="enable a fixed low-hurdle lower actor")
  parser.add_argument("--hurdle-switch-distance", type=float, default=.85,
                      help="maximum switch distance from the front face in metres")
  parser.add_argument("--hurdle-case", type=int, help="held-out pose index for hurdle preparation")
  parser.add_argument("--hurdle-preparation", action="store_true")
  parser.add_argument("--hurdle-report", action="store_true", help="show hurdle contacts and crossings")
  parser.add_argument("--viewer-label", help="model name shown in the top-left overlay")
  args = parser.parse_args()
  policy = NavigationOnnxPolicy(args.onnx, "cpu")
  if policy.contract != CURRICULUM_CONTRACT:
    parser.error("curriculum replay requires a curriculum ONNX")
  if args.reward_mode and args.stage != "soccer":
    parser.error("soccer alignment playback requires --stage soccer")
  if args.push_speed is not None and (
      args.reward_mode != "soccer_align55" or not 0 < args.push_speed <= COMMAND_LIMITS[0]):
    parser.error("--push-speed requires soccer_align55 and a positive supported speed")
  if args.hurdle_case is not None and not args.hurdle_preparation:
    parser.error("--hurdle-case requires --hurdle-preparation")
  report = args.hurdle_report or args.hurdle_onnx
  if report and args.stage not in ("hurdles", "full"):
    parser.error("hurdle playback and reporting require --stage hurdles or full")
  cfg = NavigationCfg(lap_observations=policy.lap_observations, stage=args.stage,
                      reward_mode="section_v1" if report else args.reward_mode,
                      hurdle_preparation=args.hurdle_preparation, hurdle_alignment_reward=args.hurdle_preparation,
                      spawn_mode="diverse" if args.hurdle_preparation else "fixed",
                      fixed_hurdle_actor=args.fixed_hurdle_actor,
                      hurdle_landing_switch=args.hurdle_landing_switch,
                      continuous_hurdles=args.continuous_hurdles,
                      hurdle_lean_guard=args.hurdle_lean_guard,
                      hurdle_onnx=str(args.hurdle_onnx) if args.hurdle_onnx else None,
                      hurdle_switch_distance=args.hurdle_switch_distance,
                      max_forward_speed=policy.limits[0].item(),
                      seed=args.seed if args.reward_mode else 0,
                      soccer_align_cosine=args.alignment_cosine,
                      soccer_align_heading_deg=args.alignment_heading_deg)
  env = NavigationEnv(cfg)
  try:
    if args.push_speed is not None:
      env.straight_push = SoccerStraightPush(env, args.push_speed, seconds=6.)
    replay(env, policy, args.seed, args.viewer_label, args.hurdle_case)
  finally:
    env.close()


if __name__ == "__main__":
  main()
