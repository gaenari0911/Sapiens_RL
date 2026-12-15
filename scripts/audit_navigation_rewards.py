"""CPU trajectory audit. Replay a reference ONNX or drive the frozen gait with test commands."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.navigation_policy import COMMAND_LIMITS, NavigationOnnxPolicy, velocity_command
from k1_course.curriculum import section
from k1_course.section_rewards import REWARD_MODES


def action_for(case, x, y, yaw, contacts, passed, fin):
  if case == "rough":
    # Hold the corridor centre until the rough exit; then wait for the time budget.
    vx = 0.45 if x < 8.65 else 0.0
    vy = max(-0.15, min(0.15, -0.8 * y))
    desired_heading = 0.0
  else:
    vx = vy = 0.0
    desired_heading = math.pi
    if case != "stop" and not passed:
      if case == "push" or (case == "recover" and contacts == 0):
        vx = 0.33
      elif y < fin.y1 + 0.38:
        vy = -0.23  # Facing west: move north toward the open side.
      else:
        vx = 0.40
  delta = desired_heading - yaw
  omega = max(-0.45, min(0.45, math.atan2(math.sin(delta), math.cos(delta))))
  return torch.tensor([[vx / COMMAND_LIMITS[0], vy / COMMAND_LIMITS[1], omega / COMMAND_LIMITS[2]]])


def signature(*tensors):
  h = hashlib.sha256()
  for tensor in tensors:
    h.update(tensor.contiguous().cpu().numpy().tobytes())
  return h.hexdigest()


def rear_clearance(env, fin):
  """Conservative x clearance of every robot collision geom behind the fin."""
  sim = env.env.sim
  model = sim.mj_model
  data = mujoco.MjData(model)
  data.qpos[:] = sim.data.qpos[0].numpy()
  mujoco.mj_forward(model, data)
  ids = env.env.scene["robot"].indexing.geom_ids.cpu().numpy()
  ids = ids[(model.geom_contype[ids] != 0) | (model.geom_conaffinity[ids] != 0)]
  bounds = model.geom_aabb[ids]
  rotation_x = data.geom_xmat[ids, :3]
  east = data.geom_xpos[ids, 0] + np.sum(rotation_x * bounds[:, :3]
                                          + abs(rotation_x) * bounds[:, 3:], axis=1)
  east -= env.env.scene.env_origins[0, 0].item()
  return fin.x - env.course.fin_thickness / 2 - float(east.max())


def run(args, env, policy=None):
  case = args.case
  probe = case in ("fin_reference", "clean", "recover", "stop", "push")
  fin = env.course.fins()[1]
  if probe or case in ("rough", "rough_reference"):
    start = (fin.x + 0.70, fin.y1 - 0.15, math.pi) if probe else (0.75, 0.0, 0.0)
    if probe:
      start = tuple(a + b for a, b in zip(start, args.offset, strict=True))
    pose = env.env.event_manager.get_term_cfg("reset_base").params["pose_range"]
    pose.update({key: (v, v) for key, v in zip(("x", "y", "yaw"), start, strict=True)})
  obs = env.reset(seed=args.seed)
  sim = env.env.sim.data
  initial = signature(sim.qpos, sim.qvel, env._low_obs["actor"], obs["policy"])
  contacts = 0
  crossed = passed = False
  total = candidate = environment_return = 0.0
  totals = {}
  base_keys = {"progress", "goal", "wall_contact", "fall", "numerical_failure", "time",
               "command_change", "checkpoint", "missed_checkpoint"}
  rows = []
  for step in range(env.max_episode_length):
    x, y, _ = env._position()[0].tolist()
    yaw = env._robot.heading_w.item()
    features = obs["policy"][0].tolist()
    if case == "hurdle":
      delta = -math.pi / 2 - yaw
      action = torch.tensor([[args.speed / COMMAND_LIMITS[0], -np.clip(x, -.15, .15) / COMMAND_LIMITS[1],
                              np.clip(math.atan2(math.sin(delta), math.cos(delta)), -.5, .5) / COMMAND_LIMITS[2]]])
    elif case.startswith("corner_"):
      # The late turn deliberately stays on the approach heading until first contact.
      turning = contacts > 0 if case == "corner_late" else x >= env.course.L - .35
      dx, dy = (env.course.L - x, section(env.course, "corner").target[1] - y) if turning else (1., 0.)
      delta = math.atan2(dy, dx) - yaw
      angle = math.atan2(math.sin(delta), math.cos(delta))
      action = torch.tensor([[args.speed * max(0., math.cos(angle)) / COMMAND_LIMITS[0], 0.,
                              np.clip(1.5 * angle, -.6, .6) / COMMAND_LIMITS[2]]])
    else:
      action = (policy.actor({"actor": obs["policy"]}) if policy else
                action_for(case, x, y, yaw, contacts, passed, fin))
    vx, vy, omega = velocity_command(action, env._command_limits)[0].tolist()
    obs, reward, done, info = env.step(action)
    if done.item():
      nx, ny = info["terminal_xy"][0].tolist()
      status = next(k for k in ("goal_reached", "fallen", "time_outs", "numerical_failure",
                                "missed_checkpoint") if info[k].item())
    else:
      nx, ny = env._position()[0, :2].tolist()
      status = "active"
    hits = int(info["wall_contact_starts"].item())
    contacts += hits
    if x >= fin.x > nx:
      crossing_y = y + (ny - y) * (x - fin.x) / (x - nx)
      crossed = fin.y1 < crossing_y < env.course.top_y1
    elif nx >= fin.x:
      crossed = False
    clearance = None
    bonus = 0.
    if probe and crossed and not passed and nx <= fin.x - 0.30 and status in ("active", "time_outs"):
      if not done.item():  # A completed upper step has already reset the physical state.
        clearance = rear_clearance(env, fin)
        if clearance > 0:
          passed = True
          bonus = 1.0 + float(contacts == 0)
    terms = {k: v.item() for k, v in info["reward_terms"].items()}
    assert abs(reward.item() - sum(terms.values())) < 1e-5
    baseline = sum(v for k, v in terms.items() if k in base_keys)
    environment_return += args.gamma ** step * reward.item()
    for key, value in terms.items():
      totals[key] = totals.get(key, 0.) + value
    total += args.gamma ** step * baseline
    candidate += args.gamma ** step * (baseline + bonus)
    row = dict(step=step, t=step*env.step_dt, x=x, y=y, yaw=yaw, end_x=nx, end_y=ny,
               goal_bx=features[0], goal_by=features[1], distance=features[2],
               measured_vx=features[3], measured_vy=features[4], measured_omega=features[8],
               vx=vx, vy=vy, omega=omega, hits=hits, cp=info["checkpoints"].item(),
               second_fin_pass=bool(info["second_fin_pass"].item()), status=status, base=baseline, pass_bonus=bonus, clearance=clearance, base_return=total,
               candidate_return=candidate, env_reward=reward.item(), env_return=environment_return, **terms)
    row.update(zip(("ray_right", "ray_front_right", "ray_front", "ray_front_left", "ray_left",
                    "height_15", "height_30", "height_50", "height_75"), features[15:24], strict=True))
    rows.append(row)
    if done.item():
      break
  with (args.output / f"{case}.csv").open("x") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
  print(json.dumps(dict(case=case, initial=initial, steps=len(rows), contacts=contacts,
                        passed=passed, second_fin_passes=sum(r["second_fin_pass"] for r in rows), status=status, end=[nx, ny], baseline=total,
                        candidate=candidate, environment_return=environment_return, totals=totals,
                        seed=args.seed, gamma=args.gamma)), flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("case", choices=("reference", "fin_reference", "flat", "rough", "rough_reference", "clean", "recover",
                                      "stop", "push", "hurdle", "corner_careful", "corner_late"))
  parser.add_argument("--onnx", type=Path)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--seed", type=int, default=101)
  parser.add_argument("--gamma", type=float, default=0.99)
  parser.add_argument("--reward-mode", choices=REWARD_MODES, default="baseline")
  parser.add_argument("--offset", type=float, nargs=3, default=(0., 0., 0.), metavar=("DX", "DY", "DYAW"))
  parser.add_argument("--speed", type=float, default=.45)
  parser.add_argument("--steps", type=int)
  args = parser.parse_args()
  replay = args.case in ("reference", "fin_reference", "flat", "rough_reference")
  if replay and args.onnx is None:
    parser.error("--onnx is required to replay the reference policy")
  args.output.mkdir(parents=True, exist_ok=True)
  stage = {"hurdle": "hurdles", "corner_careful": "corner", "corner_late": "corner",
           "flat": "flat", "rough": "full", "rough_reference": "full"}.get(args.case, "zigzag")
  budget = {"hurdle": 200, "corner_careful": 220, "corner_late": 220, "rough": 235,
            "rough_reference": 235, "flat": None, "reference": None}.get(args.case, 120)
  policy = NavigationOnnxPolicy(args.onnx, "cpu") if replay else None
  env = NavigationEnv(NavigationCfg(stage=stage, max_episode_length=args.steps or budget,
                                    lap_observations=bool(policy and policy.lap_observations),
                                    reward_mode=args.reward_mode))
  try:
    with torch.inference_mode():
      run(args, env, policy)
  finally:
    env.close()


if __name__ == "__main__":
  main()
