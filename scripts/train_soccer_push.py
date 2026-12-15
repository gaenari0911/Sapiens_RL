"""Fine-tune a separate upper PPO on uninterrupted snapshots of alignment success."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import torch

from export_navigation import checkpoint_actor
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.soccer_push_starts import SoccerPushStarts
from k1_course.soccer_straight_push import (
  ALIGNMENT_BALL_RANGE, ALIGNMENT_PROGRESS_PER_METRE,
  BALL_PROGRESS_PER_METRE, ROBOT_APPROACH_PER_METRE, SoccerStraightPush,
)
from train_navigation import NavigationRunner


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("alignment_checkpoint", type=Path)
  parser.add_argument("--init-push-checkpoint", type=Path, help="initialize the push policy from a separate checkpoint")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--snapshots-per-env", type=int, default=4)
  parser.add_argument("--iterations", type=int, default=200)
  parser.add_argument("--preview-traces", action="store_true", help="record up to 16 complete training episodes")
  parser.add_argument("--milestones", nargs="*", type=int, default=())
  args = parser.parse_args()
  if min(args.num_envs, args.snapshots_per_env, args.iterations) <= 0:
    parser.error("positive environment, snapshot and iteration counts are required")
  milestones = sorted(set(args.milestones))
  if any(not 0 < step < args.iterations for step in milestones):
    parser.error("milestones must fall strictly within the learning run")
  ckpt = torch.load(args.alignment_checkpoint, map_location="cpu", weights_only=True)
  nav = replace(NavigationCfg(**ckpt["infos"]["navigation_cfg"]), num_envs=args.num_envs)
  if nav.reward_mode != "soccer_align55":
    parser.error("the starting checkpoint must be from soccer_align55")
  train = deepcopy(ckpt["infos"]["runner_cfg"])
  train["num_steps_per_env"] = 16
  train["save_interval"] = 50
  train["algorithm"]["learning_rate"] = 3e-4
  args.output.mkdir(parents=True, exist_ok=False)
  env = NavigationEnv(nav, device=args.device)
  try:
    frozen = checkpoint_actor(ckpt, nav, args.device)
    starts = SoccerPushStarts(env, args.snapshots_per_env)
    env.push_starts = starts
    env.straight_push = None
    # Install the push phase only after using the alignment policy to collect.
    with torch.inference_mode():
      obs = env.reset(seed=nav.seed)
      for _ in range(env.max_episode_length * 5):
        obs, _, _, _ = env.step(frozen(obs))
        if (starts.counts == starts.capacity).all():
          break
      if (starts.counts == 0).any():
        raise RuntimeError("No successful alignment snapshot for at least one simulation world")
    env.straight_push = SoccerStraightPush(env, speed=None, seconds=6.)
    starts.ready = True
    with torch.inference_mode():
      env.reset()
    settings = dict(align_checkpoint=str(args.alignment_checkpoint),
                    push_initial_checkpoint=str(args.init_push_checkpoint or args.alignment_checkpoint),
                    push_seconds=6.,
                    n_envs=env.num_envs, n_steps=16, snapshots=int(starts.counts.sum()),
                    least_snapshots_per_env=int(starts.counts.min()), iterations=args.iterations,
                    milestones=milestones, goal_reward=8., first_wall_reward=-3.,
                    ball_progress_per_metre=BALL_PROGRESS_PER_METRE,
                    robot_approach_per_metre=ROBOT_APPROACH_PER_METRE,
                    alignment_progress_per_metre=ALIGNMENT_PROGRESS_PER_METRE,
                    alignment_ball_range=ALIGNMENT_BALL_RANGE,
                    optimizer="fresh Adam", learning_rate=3e-4)
    (args.output / "push_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"K1_PUSH_STARTS {settings}", flush=True)
    if args.preview_traces:
      env.record_soccer_rollouts = True
      train["algorithm"].update(
        class_name="k1_course.soccer_push_preview:SoccerPushPreviewPPO",
        preview_directory=str(args.output / "preview"),
        locomotion_dt=env.unwrapped.step_dt,
      )
    runner = NavigationRunner(env, train, str(args.output), args.device)
    init = (torch.load(args.init_push_checkpoint, map_location="cpu", weights_only=True)
            if args.init_push_checkpoint else ckpt)
    runner.alg.actor.load_state_dict(init["actor_state_dict"])
    runner.alg.critic.load_state_dict(init["critic_state_dict"])
    previous = 0
    for milestone in (*milestones, args.iterations):
      runner.learn(num_learning_iterations=milestone - previous)
      if milestone < args.iterations:
        runner.current_learning_iteration += 1
      previous = milestone
  finally:
    env.close()


if __name__ == "__main__":
  main()
