"""Evaluate matching deterministic starts for all ablation checkpoints."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import torch

from export_navigation import checkpoint_actor
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.navigation_policy import velocity_command
from k1_course.spawns import SpawnClearance

SOCCER_SUITE = ("soccer", 300)

SEEDS = (101, 102, 103, 104, 105)
NEAR_FIN_OFFSETS = ((.70, -.15, 0.), (.58, -.08, .08), (.85, -.23, -.08),
                    (.68, .08, .10), (.90, .21, -.10))
SUITES = {"zigzag": ("zigzag", 600), "fin_2": ("zigzag", 120), "rough": ("full", 250),
          "flat": ("flat", 70), "corner": ("corner", 150), "stairs": ("stairs", 400)}


WALL_SUITES = tuple(f"fin_{i}" for i in range(1, 5))


def reset_suite(env, name, cases=None):
  event = env.env.event_manager.get_term_cfg("reset_base")
  original = event.params["pose_range"]
  wall_index = WALL_SUITES.index(name) if name in WALL_SUITES else None
  clearance = SpawnClearance(env.env, env.course) if wall_index is not None or cases else None
  try:
    seeds = SEEDS if cases is None else [case["seed"] for case in cases]
    for i, seed in enumerate(seeds):
      if cases is not None:
        x, y, z, yaw = cases[i]["xyz_yaw"]
        event.params["pose_range"] = {"x": (x, x), "y": (y, y), "yaw": (yaw, yaw),
                                    "z": (z-clearance.height, z-clearance.height)}
      elif wall_index is not None:
        fin = env.course.fins()[wall_index]
        dx, dy, dyaw = NEAR_FIN_OFFSETS[i]
        direction = 1 if fin.side == "south" else -1
        tip_y = fin.y1 if fin.side == "south" else fin.y0
        x, y, yaw = fin.x+dx, tip_y+direction*dy, math.pi+direction*dyaw
        z = clearance.find_height(x, y, env.course.ground_height(x, y), yaw)
        if z is None:
          raise ValueError(f"unsafe fixed fin pose: {(x, y, yaw)}")
        event.params["pose_range"] = {"x": (x, x), "y": (y, y), "yaw": (yaw, yaw),
                                    "z": (z-clearance.height, z-clearance.height)}
      env.reset(seed=seed, env_ids=env._env_ids[i:i+1])
  finally:
    event.params["pose_range"] = original
  return env.get_observations()


def trial(env, actor, name, trace_path, cases=None):
  obs = reset_suite(env, name, cases)
  seeds = SEEDS if cases is None else [case["seed"] for case in cases]
  start = env._position()[:, :2].tolist()
  n = env.num_envs
  active = torch.ones(n, dtype=torch.bool, device=env.device)
  near = torch.zeros_like(active)
  passed = torch.zeros_like(active)
  clean = torch.zeros_like(active)
  hits = env._env_ids.new_zeros(n)
  steps = torch.zeros_like(hits)
  terminal = env._position()[:, :2].clone()
  status = [None] * n
  fin = env.course.fins()[1]
  fences = terminal.new_tensor([f.x for f in env.course.fins()])
  wall_approaches = torch.zeros((n, len(fences)), dtype=torch.bool, device=env.device)
  fin_start = env.section_rewards.fin_index.clone()
  fin_end = fin_start.clone()
  max_lateral = terminal[:, 1].abs()
  max_forward = terminal[:, 0].clone()
  end_tilt = torch.zeros_like(max_forward)
  end_yaw = env._robot.heading_w.clone()
  ball_start = env._ball_xy().clone() if env.stage == "soccer" else None
  ball_end = ball_start
  if ball_start is not None:
    aligned_step = torch.where(env.soccer_rewards.ready_seen, torch.zeros_like(steps), -1)
    push_step = torch.full_like(steps, -1)
  initial = env.env.sim.data.qpos.detach().cpu().numpy().tobytes()
  with gzip.open(trace_path, "wt", newline="") as file:
    trace = csv.writer(file)
    trace.writerow(("step", "seed", "x", "y", "contact_starts", "second_fin_pass",
                    "vx_command", "vy_command", "yaw_rate_command", "yaw", "tilt_deg",
                    "fin_index", "checkpoint", "ball_x", "ball_y"))
    for t in range(env.max_episode_length):
      actions = actor(obs)
      commands = velocity_command(actions, env._command_limits)
      obs, _, done, info = env.step(actions)
      xy = torch.where(done[:, None].bool(), info["terminal_xy"], env._position()[:, :2])
      x, y = xy.unbind(1)
      gate = info["second_fin_pass"]
      max_lateral = torch.maximum(max_lateral, torch.where(active, y.abs(), max_lateral))
      max_forward = torch.maximum(max_forward, torch.where(active, x, max_forward))
      tilt = (-info["projected_gravity"][:, 2]).clamp(-1, 1).acos().rad2deg()
      end_tilt = torch.where(active, tilt, end_tilt)
      end_yaw = torch.where(active, info["heading_yaw"], end_yaw)
      if ball_start is not None:
        terms = info["reward_terms"]
        aligned_step = torch.where(active & (aligned_step < 0) & (terms.get("soccer_ready", 0.) > 0),
                                   t+1, aligned_step)
        push_step = torch.where(active & (aligned_step >= 0) & (push_step < 0) & (terms.get("soccer_push", 0.) > 0),
                                t+1, push_step)
        ball_end = torch.where(active[:, None], info["ball_xy"], ball_end)
      if name == "zigzag" or name in WALL_SUITES:
        wall_approaches |= (active[:, None] & (x[:, None] >= fences)
                            & (x[:, None] < fences + .77) & (y[:, None] >= env.course.top_y0)
                            & (y[:, None] <= env.course.top_y1))
        fin_end = torch.where(active, info["fin_index"], fin_end)
        near |= active & (x < fin.x+.77) & (x >= fin.x) & (y >= env.course.top_y0)
        near |= active & gate
        passed |= active & gate
        clean |= active & gate & (info["reward_terms"]["fin_clean"] > 0)
      hits += info["wall_contact_starts"] * active
      steps += info["locomotion_steps"] * active
      terminal = torch.where(active[:, None], xy, terminal)
      rough = active & (x >= env.course.cp1_x+.20) & (y.abs() < env.course.half_w)
      success = rough if name == "rough" else info["goal_reached"]
      if name in WALL_SUITES:
        wall_index = WALL_SUITES.index(name)
        success = (fin_start <= wall_index) & (fin_end > wall_index)
      alive = active.tolist()
      motion = torch.cat((commands, info["heading_yaw"][:, None], tilt[:, None]), dim=1).tolist()
      ball_trace = info["ball_xy"].tolist() if ball_start is not None else [(None, None)] * n
      fins = info["fin_index"].tolist()
      checkpoints = info["checkpoints"].tolist()
      for i, (point, contacts, crossed) in enumerate(zip(
          xy.tolist(), info["wall_contact_starts"].tolist(), gate.tolist(), strict=True)):
        if alive[i]:
          trace.writerow((t+1, seeds[i], *point, contacts, int(crossed),
                          *motion[i], fins[i], checkpoints[i], *ball_trace[i]))
      for label, flag in (("numerical_failure", info["numerical_failure"]), ("fall", info["fallen"]),
                          ("success", success), ("section_end_without_pass", info["goal_reached"]),
                          ("missed_checkpoint", info["missed_checkpoint"]),
                          ("timeout", info["time_outs"])):
        finished = active & flag
        for i in finished.nonzero(as_tuple=True)[0].tolist():
          status[i] = label
        active &= ~finished
      if (done.bool() & active).any():
        raise RuntimeError("Unknown evaluation termination")
      if not active.any():
        break
  return {"initial_sha256": hashlib.sha256(initial).hexdigest(), "episodes": [
    dict(seed=seed, start_xy=start[i], end_xy=terminal[i].tolist(), status=status[i],
         second_fin_approach=bool(near[i]), second_fin_pass=bool(passed[i]), second_fin_clean=bool(clean[i]),
         contact_starts=int(hits[i]), seconds=steps[i].item()*env.env.step_dt,
         max_abs_y=float(max_lateral[i]), max_x=float(max_forward[i]),
         end_tilt_deg=float(end_tilt[i]), end_yaw_rad=float(end_yaw[i]),
         walls_approached=sorted(set(j+1 for j, a in enumerate(wall_approaches[i].tolist()) if a)
                                 | set(range(int(fin_start[i])+1, int(fin_end[i])+1))),
         walls_passed=list(range(int(fin_start[i])+1, int(fin_end[i])+1)),
         **({"ball_start_xy": ball_start[i].tolist(), "ball_end_xy": ball_end[i].tolist(),
             "first_aligned_s": float(aligned_step[i])*env.step_dt if aligned_step[i] >= 0 else None,
             "first_aimed_push_after_align_s": float(push_step[i])*env.step_dt if push_step[i] >= 0 else None,
             "ball_goalward_y_m": float(ball_end[i, 1] - ball_start[i, 1])} if ball_start is not None else {}))
    for i, seed in enumerate(seeds)]}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoints", type=Path, nargs="+")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--suites", choices=(*SUITES, "soccer", *[name for name in WALL_SUITES if name not in SUITES]), nargs="+")
  parser.add_argument("--locomotion-onnx", type=Path)
  parser.add_argument("--pose-manifest", type=Path, help="evaluate the frozen held-out poses")
  parser.add_argument("--development", action="store_true", help="use the development split of the manifest")
  args = parser.parse_args()
  if args.development and args.pose_manifest is None:
    parser.error("--development requires --pose-manifest")
  manifest = json.loads(args.pose_manifest.read_text()) if args.pose_manifest else None
  cases_by_suite = None
  if manifest is not None:
    cases_by_suite = ({name: suite["cases"] for name, suite in manifest["development"].items()}
                      if args.development else manifest["held_out"])
  suites = args.suites or list(SUITES if cases_by_suite is None else cases_by_suite)
  if cases_by_suite is not None and any(name not in cases_by_suite for name in suites):
    parser.error("every selected suite must appear in the selected manifest split")
  labels = [f"{path.parent.name}-{path.stem}" for path in args.checkpoints]
  if len(set(labels)) != len(labels):
    labels = [f"{i+1}-{path.parent.parent.name}-{label}"
              for i, (path, label) in enumerate(zip(args.checkpoints, labels, strict=True))]
  args.output.mkdir(parents=True, exist_ok=True)
  for name in suites:
    stage, budget = ("zigzag", 120) if name in WALL_SUITES else (
      SOCCER_SUITE if name == "soccer" else SUITES[name])
    cases = cases_by_suite[name] if cases_by_suite is not None else None
    cfg = NavigationCfg(stage=stage, num_envs=len(cases) if cases is not None else len(SEEDS), max_episode_length=budget,
                        lap_observations=True, reward_mode="course_v2" if name == "soccer" else "section_v1")
    if args.locomotion_onnx:
      cfg = replace(cfg, locomotion_onnx=str(args.locomotion_onnx.resolve()))
    env = NavigationEnv(cfg, device=args.device)
    reference = None
    try:
      with torch.inference_mode():
        for path, label in zip(args.checkpoints, labels, strict=True):
          checkpoint = torch.load(path, map_location="cpu", weights_only=True)
          actor = checkpoint_actor(checkpoint, cfg, args.device)
          result = trial(env, actor, name, args.output / f"{name}-{label}.csv.gz", cases)
          initial = result["initial_sha256"]
          if reference is not None and initial != reference:
            raise RuntimeError(f"Unmatched evaluation starts in {name}: {path}")
          reference = initial
          out = args.output / f"{name}-{label}.json"
          out.write_text(json.dumps(dict(suite=name, checkpoint=str(path), **result), indent=2) + "\n")
          print(f"Evaluated {name} {label}", flush=True)
    finally:
      env.close()


if __name__ == "__main__":
  main()
