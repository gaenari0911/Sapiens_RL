"""Measure the fixed K1 ONNX policies with paired CPU rollouts.

Run from mission/: python scripts/probe_locomotion.py --output logs/locomotion_probe/seed0
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

from k1_course import (
  DEFAULT_ONNX, POLICY_TASK_ID, CourseCfg, CourseController, CourseState,
  OnnxPolicy, Referee, RefereeCfg, make_course_env_cfg,
)
from k1_course.referee import WALL_SENSOR

Command = tuple[float, float, float]
STOP: Command = (0.0, 0.0, 0.0)


class Sample(NamedTuple):
  policy: str
  trial: str
  command_t_s: float
  state_t_s: float
  cmd_vx: float
  cmd_vy: float
  cmd_wz: float
  vx: float
  vy: float
  wz: float
  x: float
  y: float
  z: float
  yaw: float
  tilt_deg: float
  clearance_m: float
  phase_sin: float
  phase_cos: float
  wall_contact: int
  fallen: int
  reached: int


@dataclass(frozen=True)
class Trial:
  name: str
  spawn: tuple[float, float, float]  # Course x, y and yaw.
  phases: tuple[tuple[float, Command], ...]  # Duration and body velocity command.
  finish_y: float | None = None

  def reset(self) -> None:
    pass

  def command(self, state: CourseState) -> Command:
    end = 0.0
    for duration, cmd in self.phases:
      end += duration
      if state.t < end - 1e-9:
        return cmd
    return STOP


def flat_trials() -> list[Trial]:
  spawn = (1.5, 0.0, 0.0)
  commands = {"stand": STOP}
  for axis, speeds in (
    ("vx", (0.4, 0.65, 1.0, 1.5)),
    ("vy", (-0.5, -0.25, 0.25, 0.5)),
    ("wz", (-1.0, -0.6, 0.6, 1.0)),
  ):
    for speed in speeds:
      commands[f"{axis}_{speed:g}"] = tuple(speed if a == axis else 0.0 for a in ("vx", "vy", "wz"))
  commands["combined"] = (0.65, 0.25, 0.6)
  return [Trial(name, spawn, ((2.0, cmd),)) for name, cmd in commands.items()] + [
    Trial("transitions", spawn, (
      (0.8, STOP), (1.2, (0.65, 0.0, 0.0)), (0.8, STOP),
      (1.0, (0.0, 0.25, 0.0)), (1.0, (0.0, -0.25, 0.0)), (0.8, STOP),
    )),
  ]


def stair_trials(course: CourseCfg) -> list[Trial]:
  return [
    Trial(f"stairs_{leg}_{speed:g}", (course.L, start_y, math.pi / 2),
          ((10.0, (speed, 0.0, 0.0)),), finish_y)
    for leg, start_y, finish_y in (
      ("up", course.stairs_y0 - 0.65, course.stairs_top_y[0] + 0.4),
      ("down", course.stairs_top_y[1] - 0.85, course.stairs_y1 + 0.4),
    )
    for speed in (0.45, 0.65)
  ]


def wall_contact(sensor) -> bool:
  data = sensor.data
  return bool((data.found > 0).any() or (
    data.force_history is not None and (data.force_history.norm(dim=-1) > 1e-6).any()
  ))


@torch.inference_mode()
def rollout(env, course, trial, policy, policy_name, seed, write_sample):
  u = env.unwrapped
  x, y, yaw = trial.spawn
  z = course.ground_height(x, y)
  reset_base = u.event_manager.get_term_cfg("reset_base")
  reset_base.params["pose_range"] = {key: (v, v) for key, v in zip(("x", "y", "z", "yaw"), (x, y, z, yaw))}
  obs, _ = u.reset(seed=seed)
  ref = Referee(env, course, RefereeCfg(fall_mode="dnf", one_shot=True), verbose=False)
  ctrl = CourseController(env, policy, ref, [trial])
  if ctrl.cmd_slice != slice(6, 9):
    raise RuntimeError(f"unexpected locomotion command slice: {ctrl.cmd_slice}")
  robot = u.scene["robot"].data
  wall = u.scene.sensors[WALL_SENSOR]
  rows = []
  max_steps = round(sum(duration for duration, _ in trial.phases) / u.step_dt)
  for step in range(max_steps):
    action = ctrl(obs)
    cmd = ctrl.last_cmd[0]
    clock = obs["actor"][0, 9:11].tolist()
    if not torch.equal(obs["actor"][0, ctrl.cmd_slice], torch.from_numpy(cmd)):
      raise RuntimeError("driver command was not passed to the low-level actor")
    if not torch.isfinite(action).all():
      raise RuntimeError(f"nonfinite action for {policy_name}/{trial.name} at step {step}")
    obs, _, done, _ = env.step(action)
    if bool(done[0]):
      raise RuntimeError("the probe expects to measure falls before any automatic reset")
    px, py, pz = (robot.root_link_pos_w[0] - u.scene.env_origins[0]).tolist()
    vx, vy = robot.root_link_lin_vel_b[0, :2].tolist()
    wz = robot.root_link_ang_vel_b[0, 2].item()
    yaw = robot.heading_w[0].item()
    tilt_cos = -robot.projected_gravity_b[0, 2].item()
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, tilt_cos))))
    clearance = pz - course.ground_height(px, py)
    fallen = clearance < course.fall_height or tilt > ref.cfg.fall_tilt_deg
    reached = trial.finish_y is not None and py >= trial.finish_y
    row = Sample(policy_name, trial.name, step * u.step_dt, (step + 1) * u.step_dt,
                 *cmd, vx, vy, wz, px, py, pz, yaw, tilt, clearance, *clock,
                 int(wall_contact(wall)), int(fallen), int(reached))
    if not np.isfinite(row[2:]).all():
      raise RuntimeError(f"nonfinite state for {policy_name}/{trial.name} at step {step}")
    write_sample(row)
    rows.append(row)
    if fallen or reached:
      break

  tail = rows[len(rows) // 2:]
  actual = np.asarray([(r.vx, r.vy, r.wz) for r in tail])
  commanded = np.asarray([(r.cmd_vx, r.cmd_vy, r.cmd_wz) for r in tail])
  mae = np.abs(actual - commanded).mean(axis=0)
  last = rows[-1]
  return (policy_name, trial.name, last.state_t_s, *actual.mean(axis=0), *mae,
          last.x - x, last.y - y, max(r.tilt_deg for r in rows), min(r.clearance_m for r in rows),
          sum(r.wall_contact for r in rows), last.fallen, last.reached)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", required=True, type=Path, help="new directory for samples.csv and summary.csv")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--stairs-onnx", type=Path, default=DEFAULT_ONNX)
  parser.add_argument("--flat-onnx", type=Path, default=DEFAULT_ONNX.with_name("k1_flat.onnx"))
  parser.add_argument("--terrain", choices=("both", "flat", "stairs"), default="both")
  args = parser.parse_args()

  courses = {"flat": CourseCfg(track_width=4.0, rough_x0=5.0), "stairs": CourseCfg()}
  policies = {name: OnnxPolicy(path, "cpu") for name, path in (
    ("stairs", args.stairs_onnx), ("flat", args.flat_onnx),
  )}
  args.output.mkdir(parents=True, exist_ok=False)
  with (args.output / "samples.csv").open("w", newline="") as samples, (args.output / "summary.csv").open("w", newline="") as summary:
    sample_out = csv.writer(samples)
    sample_out.writerow(Sample._fields)
    summary_out = csv.writer(summary)
    summary_out.writerow(("policy", "trial", "elapsed_s", "tail_vx", "tail_vy", "tail_wz",
                          "tail_mae_vx", "tail_mae_vy", "tail_mae_wz", "dx_m", "dy_m",
                          "max_tilt_deg", "min_clearance_m", "wall_contact_steps", "fallen", "reached"))
    for terrain, course in courses.items():
      if args.terrain not in ("both", terrain):
        continue
      cfg = make_course_env_cfg(course)
      cfg.seed = args.seed
      env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"),
                              clip_actions=load_rl_cfg(POLICY_TASK_ID).clip_actions)
      try:
        trials = flat_trials() if terrain == "flat" else stair_trials(course)
        for trial in trials:
          for name, policy in policies.items():
            stats = rollout(env, course, trial, policy, name, args.seed, sample_out.writerow)
            summary_out.writerow(stats)
            samples.flush()
            summary.flush()
            print(f"{name:6s} {trial.name:18s} {stats[2]:5.2f} s  "
                  f"wall steps={stats[-3]}  fallen={stats[-2]}  reached={stats[-1]}", flush=True)
      finally:
        env.close()


if __name__ == "__main__":
  main()
