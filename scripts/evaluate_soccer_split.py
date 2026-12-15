"""Compare checkpoint actors from paired soccer alignment, push, and last-wall starts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from export_navigation import checkpoint_actor
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.spawns import SpawnClearance


def fixed_starts(env, count, seed):
  rng = np.random.default_rng(seed)
  c = env.course
  nominal = np.asarray(c.ball_pos[:2])
  ball = np.broadcast_to(nominal, (3 * count, 2)).copy()
  for group in range(3):
    moved = ball[group * count + (3 * count // 4):(group+1) * count]
    moved[:, 0] += rng.uniform(-.24, .24, len(moved))
    moved[:, 1] -= rng.uniform(.04, .10, len(moved))
  fixed = env.last_command.new_tensor(ball)
  targets, axes, valid = env.soccer_rewards.setup(fixed)
  if not valid.all():
    raise ValueError("Fixed evaluation found a ball start without a safe setup point")
  targets, axes = targets.cpu().numpy(), axes.cpu().numpy()
  clearance = SpawnClearance(env.unwrapped, c)
  starts = []
  last_fin = c.fins()[-1]
  for i, (target, axis) in enumerate(zip(targets, axes, strict=True)):
    heading = math.atan2(axis[1], axis[0])
    if i < count:
      # Include both corrections in most cases and position-only in a quarter.
      x, y = target + (rng.choice((-1., 1.)) * rng.uniform(.16, .28), rng.uniform(-.04, .04))
      yaw = heading + (rng.uniform(-.65, .65) if i % 4 else 0.)
    elif i < 2 * count:
      x, y = target + rng.uniform(-.025, .025, 2)
      yaw = heading + rng.uniform(-.08, .08)
    else:
      x = last_fin.x - rng.uniform(.55, .85)
      y = last_fin.gap_y + rng.uniform(-.10, .10)
      yaw = math.pi + rng.uniform(-.14, .14)
    if clearance.find_height(x, y, c.ground_height(x, y), yaw) is None:
      raise ValueError(f"Unsafe fixed evaluation pose {(x, y, yaw)}")
    starts.append((float(x), float(y), float(yaw)))
  return starts, fixed


def install_poses(env, starts, ball):
  manager = env.unwrapped.event_manager
  base, ball_event = (manager.get_term_cfg(name) for name in ("reset_base", "reset_ball"))
  reset_robot, defaults = base.func, dict(base.params)
  reset_sphere, ball_defaults = ball_event.func, dict(ball_event.params)

  def reset_pose(low_env, ids):
    for i in ids.tolist():
      ranges = {k: (v, v) for k, v in zip(("x", "y", "yaw"), starts[i], strict=True)}
      pose_range = {**defaults["pose_range"], **ranges}
      reset_robot(low_env, ids.new_tensor([i]), **dict(defaults, pose_range=pose_range))

  def reset_ball(low_env, ids):
    reset_sphere(low_env, ids, **ball_defaults)
    pose = ball.new_zeros((ids.numel(), 7))
    pose[:, :2] = ball[ids]
    pose[:, 2] = env.course.ball_radius
    pose[:, :3] += low_env.scene.env_origins[ids]
    pose[:, 3] = 1.
    low_env.scene["ball"].write_root_link_pose_to_sim(pose, env_ids=ids)

  base.func, base.params = reset_pose, {}
  ball_event.func, ball_event.params = reset_ball, {}


@torch.inference_mode()
def trial(env, actor, count, seed):
  obs = env.reset(seed=seed)
  reward = env.soccer_rewards
  active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  held = torch.zeros_like(env.episode_length_buf)
  aligned, contact, scored, fallen = [torch.zeros_like(active) for _ in range(4)]
  with torch.inference_mode():
    for _ in range(env.max_episode_length):
      actions = actor(obs).masked_fill(~active[:, None], 0.)
      obs, _, done, info = env.step(actions)
      ball = info["ball_xy"]
      target, axis, valid = reward.setup(ball)
      error, _, ready, _ = reward._alignment(env._position()[:, :2], env._robot.heading_w, ball, target, axis)
      settled = active & ~done.bool() & valid & ready & (error <= .12)
      held = torch.where(settled, held + 1, 0)
      aligned |= held >= math.ceil(.20 / env.step_dt)
      contact |= active & info["foot_ball_contacts"].any(1)
      scored |= active & (info["reward_terms"]["soccer_score"] > 0)
      fallen |= active & info["fallen"]
      active &= ~done.bool()
      if not active.any():
        break
  metrics = dict(aligned=aligned, contact=contact, goal=scored, fall=fallen)
  return {label: {key: int(value[i*count:(i+1)*count].sum()) for key, value in metrics.items()}
          for i, label in enumerate(("alignment", "push", "last_wall_exit"))}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", nargs="+", type=Path)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--cases", type=int, default=20)
  parser.add_argument("--seed", type=int, default=952)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  cfg = NavigationCfg(stage="soccer", lap_observations=True, reward_mode="course_v2",
                      soccer_recovery_reward=True, max_episode_length=220,
                      num_envs=3*args.cases, seed=args.seed)
  env = NavigationEnv(cfg, device=args.device)
  try:
    starts, ball = fixed_starts(env, args.cases, args.seed)
    install_poses(env, starts, ball)
    result = dict(seed=args.seed, cases_per_group=args.cases, poses=starts,
                  balls=ball.tolist(), results={})
    for path in args.checkpoint:
      checkpoint = torch.load(path, map_location="cpu", weights_only=True)
      actor = checkpoint_actor(checkpoint, cfg, device=args.device)
      scores = trial(env, actor, args.cases, args.seed)
      result["results"][str(path)] = scores
      args.output.write_text(json.dumps(result, indent=2)+"\n")
      print(path, scores, flush=True)
  finally:
    env.close()


if __name__ == "__main__":
  main()
