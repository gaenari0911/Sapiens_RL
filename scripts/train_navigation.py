"""Train or resume the upper K1 PPO policy on the point-goal or staged course tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from k1_course.coverage_spawns import ROLLOUT_MIXES, SPLIT_SOCCER_MIX, TRACKED_TASK_MIXES, WEIGHTED_TASK_MIX
from k1_course.curriculum import STAGES
from k1_course.section_rewards import REWARD_MODES
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.spawns import SPAWN_MODES


def ppo_config(seed: int, steps: int, num_envs: int) -> dict:
  cfg = RslRlOnPolicyRunnerCfg(
    seed=seed, num_steps_per_env=steps, experiment_name="k1_navigation",
    obs_groups={"actor": ("policy",), "critic": ("policy",)},
    logger="tensorboard", upload_model=False,
    algorithm=RslRlPpoAlgorithmCfg(num_mini_batches=math.gcd(4, steps * num_envs)),
  )
  cfg.actor.hidden_dims = (512, 256, 128)
  cfg.critic.hidden_dims = cfg.actor.hidden_dims
  cfg.actor.obs_normalization = cfg.critic.obs_normalization = True
  cfg.actor.distribution_cfg = {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "log"}
  return asdict(cfg)


class NavigationRunner(MjlabOnPolicyRunner):
  def __init__(self, env, cfg, log_dir, device):
    # The RSL-RL constructor consumes class names from its configuration.
    self.checkpoint_info = {"navigation_cfg": asdict(env.cfg), "runner_cfg": deepcopy(cfg)}
    super().__init__(env, cfg, log_dir, device)

  def save(self, path: str, infos: dict | None = None) -> None:
    info = {**(infos or {}), **self.checkpoint_info}
    if self.env.coverage is not None and self.env.coverage.mix:
      info["spawn_curriculum"] = self.env.coverage.curriculum_state()
    super().save(path, info)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, required=True, help="new run directory")
  parser.add_argument("--iterations", type=int, default=1, help="number of PPO updates to run")
  parser.add_argument("--milestones", nargs="+", type=int, default=[],
                      help="save after these update counts within this invocation")
  parser.add_argument("--num-envs", type=int)
  parser.add_argument("--steps-per-env", type=int)
  parser.add_argument("--seed", type=int)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--stage", choices=("point", *STAGES))
  parser.add_argument("--reward-mode", choices=REWARD_MODES, help="six-task training defaults to course_v2; resume uses the saved reward")
  parser.add_argument("--spawn-mode", choices=SPAWN_MODES, help="defaults to fixed or the resumed setting")
  parser.add_argument("--partial-goals", action=argparse.BooleanOptionalAction, default=None)
  parser.add_argument("--zigzag-ablation", choices=("A", "B", "C", "D"))
  parser.add_argument("--zigzag-exit-waypoint", action=argparse.BooleanOptionalAction, default=None,
                      help="continue six-task last-wall episodes to the zigzag endpoint")
  parser.add_argument("--rollout-mix", choices=ROLLOUT_MIXES, help="full coverage curriculum with lap actor observations")
  parser.add_argument("--lap-observations", action=argparse.BooleanOptionalAction, default=None)
  parser.add_argument("--adaptive-spawns", action=argparse.BooleanOptionalAction, default=None)
  parser.add_argument("--stairs-heading-reward", action=argparse.BooleanOptionalAction, default=None,
                      help="reward new northward progress with aligned heading in the stairs section")
  parser.add_argument("--soccer-commit-reward", action=argparse.BooleanOptionalAction, default=None,
                      help="reward actual forward movement from soccer alignment to first ball movement")
  parser.add_argument("--soccer-recovery-reward", action=argparse.BooleanOptionalAction, default=None,
                      help="use wall-aware soccer alignment, pushing, and recovery shaping")
  parser.add_argument("--soccer-directional-push-reward", action=argparse.BooleanOptionalAction, default=None,
                      help="use signed progress to the goal mouth and penalize lateral ball motion")
  parser.add_argument("--hurdle-preparation", action=argparse.BooleanOptionalAction, default=None,
                      help="train walking approach and recovery with fixed D+400 handoffs through the finish")
  parser.add_argument("--hurdle-alignment-reward", action=argparse.BooleanOptionalAction, default=None,
                      help="reward corridor alignment and forward progress through low hurdles to the finish")
  parser.add_argument("--soccer-align-position-scale", type=float,
                      help="signed setup distance reward per metre for the alignment task")
  parser.add_argument("--soccer-align-success-reward", type=float,
                      help="one-time reward for completing the alignment task")
  parser.add_argument("--soccer-align-cosine", type=float,
                      help="minimum three-point cosine for soccer_align55 success")
  parser.add_argument("--soccer-align-heading-deg", type=float,
                      help="maximum facing error in degrees for soccer_align55 success")
  parser.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"))
  parser.add_argument("--locomotion-onnx", type=Path)
  start = parser.add_mutually_exclusive_group()
  start.add_argument("--resume", type=Path, help="resume a checkpoint with its optimizer and configuration")
  start.add_argument("--initialize-from", type=Path, help="copy Actor and Critic weights for a new task")
  parser.add_argument("--hurdle-onnx", type=Path, help="fixed lower actor for the low hurdles")
  parser.add_argument("--hurdle-switch-distance", type=float, help="entry distance from hurdle front in metres")
  parser.add_argument("--hurdle-lean-guard", action=argparse.BooleanOptionalAction, default=None,
                      help="soften continuous hurdle turning during lateral lean")
  parser.add_argument("--continuous-hurdles", action=argparse.BooleanOptionalAction, default=None,
                      help="keep the low-hurdle policy active through the last landing")
  parser.add_argument("--hurdle-landing-switch", action=argparse.BooleanOptionalAction, default=None,
                      help="use physical landing to advance the low-hurdle controller")
  parser.add_argument("--fixed-hurdle-actor", action=argparse.BooleanOptionalAction, default=None,
                      help="route all hurdle-section joint control through the hurdle actor")
  parser.add_argument("--max-forward-speed", type=float, help="upper forward command limit in m/s")
  parser.add_argument("--record-soccer-rollouts", action="store_true",
                      help="save each scored soccer training episode with its PPO advantages")
  args = parser.parse_args()

  if args.iterations < 1 or any(v is not None and v < 1 for v in (args.num_envs, args.steps_per_env)):
    parser.error("iterations, number of environments and rollout length must be positive")
  if any(not 0 < step < args.iterations for step in args.milestones):
    parser.error("milestones must be between zero and the final update count")
  checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
  if checkpoint is None:
    nav_cfg = NavigationCfg(num_envs=2, stage=args.stage or "point", rollout_mix=args.rollout_mix)
    train_cfg = None
    steps = args.steps_per_env if args.steps_per_env is not None else 16
  else:
    nav_cfg = NavigationCfg(**checkpoint["infos"]["navigation_cfg"])
    train_cfg = deepcopy(checkpoint["infos"]["runner_cfg"])
    steps = args.steps_per_env if args.steps_per_env is not None else train_cfg["num_steps_per_env"]
  if args.resume and args.stage and (args.stage == "point") != (nav_cfg.stage == "point"):
    parser.error("point and curriculum actors use different observation dimensions")
  if args.goal and (args.stage or nav_cfg.stage) != "point":
    parser.error("--goal applies to the point stage only")
  overrides = {
    "stage": args.stage, "rollout_mix": args.rollout_mix, "lap_observations": args.lap_observations, "reward_mode": args.reward_mode,
    "spawn_mode": args.spawn_mode, "partial_goals": args.partial_goals, "adaptive_spawns": args.adaptive_spawns,
    "zigzag_ablation": args.zigzag_ablation,
    "zigzag_exit_waypoint": args.zigzag_exit_waypoint, "stairs_heading_reward": args.stairs_heading_reward,
    "soccer_commit_reward": args.soccer_commit_reward,
    "soccer_recovery_reward": args.soccer_recovery_reward,
    "soccer_directional_push_reward": args.soccer_directional_push_reward,
    "hurdle_alignment_reward": args.hurdle_alignment_reward, "hurdle_preparation": args.hurdle_preparation,
    "soccer_align_position_scale": args.soccer_align_position_scale,
    "soccer_align_success_reward": args.soccer_align_success_reward,
    "soccer_align_cosine": args.soccer_align_cosine,
    "soccer_align_heading_deg": args.soccer_align_heading_deg,
    "num_envs": args.num_envs, "seed": args.seed,
    "goal_xy": tuple(args.goal) if args.goal is not None else None,
    "locomotion_onnx": str(args.locomotion_onnx.resolve()) if args.locomotion_onnx else None,
    "hurdle_onnx": str(args.hurdle_onnx.resolve()) if args.hurdle_onnx else None,
    "max_forward_speed": args.max_forward_speed,
    "fixed_hurdle_actor": args.fixed_hurdle_actor,
    "hurdle_landing_switch": args.hurdle_landing_switch,
    "continuous_hurdles": args.continuous_hurdles,
    "hurdle_lean_guard": args.hurdle_lean_guard,
    "hurdle_switch_distance": args.hurdle_switch_distance,
  }
  nav_cfg = replace(nav_cfg, **{key: value for key, value in overrides.items() if value is not None})
  if nav_cfg.spawn_mode != "fixed" and nav_cfg.stage == "point":
    parser.error("sampled spawns require a course stage")
  if nav_cfg.partial_goals and nav_cfg.spawn_mode == "fixed":
    parser.error("partial goals require sampled spawns")
  if nav_cfg.adaptive_spawns and nav_cfg.spawn_mode != "coverage":
    parser.error("--adaptive-spawns requires --spawn-mode coverage")
  if nav_cfg.num_envs * steps < 2:
    parser.error("the PPO rollout needs at least two transitions for advantage normalization")
  if train_cfg is None:
    train_cfg = ppo_config(nav_cfg.seed, steps, nav_cfg.num_envs)
  else:
    train_cfg.update(seed=nav_cfg.seed, num_steps_per_env=steps)
    train_cfg["algorithm"]["num_mini_batches"] = math.gcd(
      train_cfg["algorithm"]["num_mini_batches"], nav_cfg.num_envs * steps)

  six_tasks = nav_cfg.rollout_mix in TRACKED_TASK_MIXES
  if args.record_soccer_rollouts and (nav_cfg.rollout_mix != "six-task-transitions"
                                    or nav_cfg.reward_mode != "course_v2" or not nav_cfg.partial_goals):
    parser.error("--record-soccer-rollouts requires the six-task course_v2 training setup")
  if six_tasks:
    train_cfg["algorithm"].update(class_name="k1_course.six_task_ppo:SixTaskPPO",
                                  fixed_task_rows=nav_cfg.rollout_mix in ("six-task-transitions", WEIGHTED_TASK_MIX, SPLIT_SOCCER_MIX),
                                  assignment=nav_cfg.rollout_mix)
  elif train_cfg["algorithm"].pop("fixed_task_rows", None) is not None:
    train_cfg["algorithm"].pop("assignment", None)
    train_cfg["algorithm"]["class_name"] = "PPO"

  args.output.mkdir(parents=True, exist_ok=False)
  settings = {"navigation_cfg": asdict(nav_cfg), "runner_cfg": train_cfg,
              "device": args.device, "iterations": args.iterations, "milestones": sorted(set(args.milestones)),
              "resume": str(args.resume.resolve()) if args.resume else None,
              "initialize_from": str(args.initialize_from.resolve()) if args.initialize_from else None,
              "record_soccer_rollouts": args.record_soccer_rollouts}
  (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
  env = NavigationEnv(nav_cfg, device=args.device)
  runner = None
  try:
    if checkpoint and six_tasks:
      pool = env.six_tasks
      pool.counts.zero_()
      pool.yaw_counts.zero_()
      pool.fallbacks = pool.sampled_poses = 0
      pool.sampling_seconds = 0.
      env.reset(seed=nav_cfg.seed + checkpoint["iter"] + 1)
    elif checkpoint and nav_cfg.rollout_mix and "spawn_curriculum" in checkpoint["infos"]:
      env.coverage.restore_curriculum(checkpoint["infos"]["spawn_curriculum"])
      env.coverage.counts.zero_()
      env.reset(seed=nav_cfg.seed + checkpoint["iter"] + 1)
    if (six_tasks or nav_cfg.zigzag_ablation) and checkpoint is None:
      torch.manual_seed(nav_cfg.seed)
    runner = NavigationRunner(env, train_cfg, str(args.output), args.device)
    if args.initialize_from:
      initial = torch.load(args.initialize_from, map_location=args.device, weights_only=True)
      runner.alg.actor.load_state_dict(initial["actor_state_dict"])
      runner.alg.critic.load_state_dict(initial["critic_state_dict"])
      runner.save(str(args.output / "initial.pt"))
    if checkpoint is not None:
      runner.load(str(args.resume), map_location=args.device)
      # The stock loader restores Adam groups, while adaptive PPO tracks its rate separately.
      runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
      runner.current_learning_iteration += 1  # The saved index already finished updating.
      print(f"Resumed {args.resume}; next iteration {runner.current_learning_iteration}; "
            f"learning rate {runner.alg.learning_rate:.8g}")

    if args.record_soccer_rollouts:
      from k1_course.soccer_rollout_recording import SoccerRolloutRecorder

      alg = runner.alg
      if alg.normalize_advantage_per_mini_batch:
        raise ValueError("Recording requires rollout-wide advantage normalization")
      batch_size = nav_cfg.num_envs * steps
      if batch_size % alg.num_mini_batches:
        raise ValueError("Recording requires PPO to use every transition")
      env.record_soccer_rollouts = True
      alg.soccer_recorder = SoccerRolloutRecorder(
        args.output / "soccer_rollouts", env, runner.current_learning_iteration + 1)

    if (nav_cfg.reward_mode == "soccer_align55" or nav_cfg.fixed_hurdle_actor) and not (checkpoint or args.initialize_from):
      runner.save(str(args.output / "initial.pt"))

    models = {"actor": runner.alg.actor, "critic": runner.alg.critic}
    if (six_tasks or nav_cfg.zigzag_ablation) and checkpoint is None:
      initial = hashlib.sha256()
      for name, model in models.items():
        for key, value in model.state_dict().items():
          initial.update(f"{name}.{key}".encode())
          initial.update(value.detach().cpu().contiguous().numpy().tobytes())
      digest = initial.hexdigest()
      (args.output / "initial_state.sha256").write_text(digest + "\n")
      print(f"Initial actor/critic and normalizers SHA-256 {digest}", flush=True)
    before = {name: [p.detach().clone() for p in model.mlp.parameters()]
              for name, model in models.items()}
    previous = 0
    for milestone in (*settings["milestones"], args.iterations):
      runner.learn(num_learning_iterations=milestone-previous)
      if milestone < args.iterations:
        runner.current_learning_iteration += 1
      previous = milestone
    for name, model in models.items():
      max_change = max((p.detach() - old).abs().max().item()
                       for p, old in zip(model.mlp.parameters(), before[name], strict=True))
      print(f"{name} max MLP parameter change: {max_change:.8g}")
  finally:
    if env.coverage is not None:
      stats = env.coverage.stats()
      if six_tasks and runner is not None:
        stats["ppo_updates"] = runner.alg.task_counts
      (args.output / "spawn_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    env.close()


if __name__ == "__main__":
  main()
