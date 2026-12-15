"""Train or evaluate the K1 height-conditioned lower hurdle policy."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from k1_course.flat_walk import FlatWalkEnv
from k1_course.policy import OnnxPolicy
from k1_course.hurdle_env import HurdleCfg, HurdleEnv, SIDES
from train_navigation import ppo_config


class HurdleRunner(MjlabOnPolicyRunner):
  checkpoint_iterations: set[int] | None = None

  def save(self, path, infos=None):
    if self.checkpoint_iterations is None or self.current_learning_iteration in self.checkpoint_iterations:
      super().save(path, {**(infos or {}), "hurdle_cfg": asdict(self.env.cfg)})


class HurdleDistillationPPO(PPO):
  """Keep teacher transitions out of PPO storage and learn their actions separately."""

  def set_teacher(self, env, teacher, steps):
    self.flat_env = env
    self.flat_teacher = teacher
    self.flat_steps = steps

  def update(self):
    losses = super().update()
    observations, actions = [], []
    with torch.no_grad():
      obs = self.flat_env.observations()
      for _ in range(self.flat_steps):
        target = self.flat_teacher(self.flat_env.low_obs)
        observations.append(obs["policy"])
        actions.append(target)
        obs, _, metrics = self.flat_env.step(target)
        if metrics["bad"].any():
          raise RuntimeError("non-finite state during the reference walking rollout")
      inputs = torch.cat(observations)
      targets = torch.cat(actions)
      if not torch.isfinite(inputs).all() or not torch.isfinite(targets).all():
        raise RuntimeError("non-finite reference walking observations or actions")
      obs = TensorDict({"policy": inputs}, batch_size=[len(inputs)])
      self.actor.update_normalization(obs)
    distillation_losses = []
    for rows in torch.randperm(len(obs), device=self.device).tensor_split(self.num_mini_batches):
      predicted = self.actor(obs[rows])
      loss = torch.nn.functional.mse_loss(predicted, targets[rows])
      self.optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      self.optimizer.step()
      distillation_losses.append(loss.detach())
    losses["flat_imitation_mse"] = torch.stack(distillation_losses).mean().item()
    losses["flat_teacher_transitions"] = len(obs)
    return losses


@torch.inference_mode()
def evaluate_flat(env, actor, seed):
  obs = env.reset(seed=seed)
  pending = torch.ones(env.num_envs, device=env.env.device, dtype=torch.bool)
  results = {key: torch.zeros_like(pending) for key in ("fallen", "outside", "bad", "finished")}
  distances = env.command.new_zeros(env.num_envs)
  error = env.command.new_zeros(env.num_envs)
  count = torch.zeros_like(distances)
  for _ in range(env.steps):
    obs, done, info = env.step(actor(obs))
    finished = pending & done
    for key in results:
      results[key] |= finished & info[key]
    distances = torch.where(finished & ~info["bad"], info["distance"], distances)
    valid = pending & ~info["bad"]
    error += torch.where(valid, (info["speed"] - env.SPEED).abs(), 0.)
    count += valid
    pending &= ~finished
    if not pending.any():
      break
  if pending.any():
    raise RuntimeError("flat evaluation did not terminate all trials")
  return {"flat": {"trials": env.num_envs,
                   **{key: int(rows.sum()) for key, rows in results.items()},
                   "mean_forward_distance_m": float(distances.mean()),
                   "mean_forward_speed_error_mps": float(error.sum() / count.sum().clamp_min(1))}}


@torch.no_grad()
def initialize_actor_from_walking(actor, path):
  """Transfer the matching ELU walking MLP and keep new obstacle inputs neutral."""
  import onnx
  from onnx import numpy_helper

  graph = onnx.load(path).graph
  params = {tensor.name: numpy_helper.to_array(tensor).copy() for tensor in graph.initializer}
  nodes = [node for node in graph.node if node.op_type == "Gemm"]
  layers = [layer for layer in actor.mlp.modules() if isinstance(layer, torch.nn.Linear)]
  if ([node.op_type for node in graph.node] !=
      ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"]
      or len(nodes) != len(layers)):
    raise ValueError("expected the ROBOTIS ELU walking Actor with input normalization")
  width = params[nodes[0].input[1]].shape[1]
  if width != 80 or layers[0].in_features != width + 6:
    raise ValueError("incompatible walking or hurdle observation layout")
  for i, (node, layer) in enumerate(zip(nodes, layers, strict=True)):
    destination = layer.weight[:, :width] if i == 0 else layer.weight
    weight, bias = (params[name] for name in node.input[1:])
    if weight.shape != tuple(destination.shape) or bias.shape != tuple(layer.bias.shape):
      raise ValueError("walking Actor has different layer sizes")
    destination.copy_(torch.as_tensor(weight))
    layer.bias.copy_(torch.as_tensor(bias))
  layers[0].weight[:, width:].zero_()
  norm = actor.obs_normalizer
  mean = torch.as_tensor(params[graph.node[0].input[1]])
  denom = torch.as_tensor(params[graph.node[1].input[1]])
  norm._mean[:, :width].copy_(mean)
  norm._std[:, :width].copy_((denom - norm.eps).clamp_min(0.))
  norm._var.copy_(norm._std.square())
  # Keep a finite prior weight for normalization while it adapts to hurdle data.
  norm.count.fill_(4096)


@torch.inference_mode()
def evaluate(env, actor):
  obs = env.reset(seed=env.cfg.seed)
  pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  names = ("clean", "landed", "touched", "fallen", "time_outs", "numerical_failure")
  approach_abs_error = torch.zeros(env.num_envs, device=env.device)
  approach_sample_count = torch.zeros_like(approach_abs_error)
  if env.cfg.post_landing_seconds:
    names += ("post_walk_completed", "clean_post_walk", "wall_touched", "post_wall_touched")
  track_approach = env.cfg.reward_mode in ("second_step", "second_landing")
  if track_approach:
    names += ("second_top_cross", "second_clean_cross", "second_front_hit",
              "second_qualified_landing", "approach_reached")
    approach_speed = torch.zeros(env.num_envs, device=env.device)
  if env.cfg.reward_mode == "second_landing":
    names += ("first_front_hit", "first_top_touch", "first_top_support", "second_top_touch",
              "first_clean_ground_landing", "first_clean_stable_landing", "first_safe_ground_landing",
              "second_clean_ground_landing",
              "second_clean_stable_landing")
  results = {name: torch.zeros_like(pending) for name in names}
  max_center = torch.zeros(env.num_envs, device=env.device)
  max_post_roll = torch.zeros_like(max_center)
  sum_post_roll = torch.zeros_like(max_center)
  post_steps = torch.zeros_like(max_center)
  for side in SIDES:
    for metric in ("crossed", "foot_contact", "shin_contact"):
      results[f"{side}_{metric}"] = torch.zeros_like(pending)
  for _ in range(env.max_episode_length):
    obs, _, done, info = env.step(actor(obs))
    finished = pending & done.bool()
    valid = pending & ~info["numerical_failure"]
    post = valid & info["both_feet_past"]
    approaching = valid & info["approach_phase"]
    error = (info["forward_speed_mps"] - env.command[:, 0]).abs()
    approach_abs_error += torch.where(approaching, error, 0.)
    approach_sample_count += approaching
    roll = info["torso_roll_deg"]
    max_center = torch.maximum(max_center, torch.where(valid, info["center_error_m"], 0.))
    max_post_roll = torch.maximum(max_post_roll, torch.where(post, roll.abs(), 0.))
    sum_post_roll += torch.where(post, roll, 0.)
    post_steps += post
    for name in names:
      results[name] |= finished & info[name]
    for i, side in enumerate(SIDES):
      results[f"{side}_crossed"] |= finished & info["feet_crossed"][:, i]
      results[f"{side}_foot_contact"] |= finished & info["foot_contact"][:, i]
      results[f"{side}_shin_contact"] |= finished & info["shin_contact"][:, i]
    if track_approach:
      approach_speed = torch.where(finished, info["approach_speed_mps"], approach_speed)
    pending &= ~finished
    if not pending.any():
      break
  if pending.any():
    raise RuntimeError("evaluation did not terminate all trials")
  report = {}
  for i, height in enumerate(env.cfg.heights):
    rows = env.ids % len(env.cfg.heights) == i
    report[str(height)] = {"trials": int(rows.sum()),
                           **{name: int((value & rows).sum()) for name, value in results.items()}}
    speed_rows = rows & (approach_sample_count > 0)
    report[str(height)]["mean_approach_speed_error_mps"] = (
      float((approach_abs_error[speed_rows] / approach_sample_count[speed_rows]).mean())
      if speed_rows.any() else None)
    post_rows = rows & (post_steps > 0)
    report[str(height)].update(
      mean_peak_center_error_m=float(max_center[rows].mean()),
      post_clear_trials=int(post_rows.sum()),
      mean_peak_post_clear_roll_deg=float(max_post_roll[post_rows].mean()) if post_rows.any() else None,
      mean_signed_post_clear_roll_deg=float((sum_post_roll[post_rows] / post_steps[post_rows]).mean())
      if post_rows.any() else None,
    )
    if track_approach:
      reached = rows & results["approach_reached"]
      report[str(height)]["mean_approach_speed_mps"] = (
        float(approach_speed[reached].mean()) if reached.any() else None)
  return report


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, help="new training directory")
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument("--resume", type=Path, help="resume with Actor, Critic and optimizer")
  mode.add_argument("--evaluate", type=Path, help="evaluate one deterministic episode per environment")
  mode.add_argument("--init-walking", type=Path, help="start the Actor from the stock K1 walking ONNX")
  parser.add_argument("--reset-optimizer", action="store_true", help="resume weights with a fresh optimizer")
  parser.add_argument("--flat-teacher", type=Path,
                      help="collect a flat walking batch from this stock ONNX")
  parser.add_argument("--flat-teacher-envs", type=int, help="reference walking environments, defaulting to the hurdle count")
  parser.add_argument("--evaluate-flat", action="store_true", help="evaluate the checkpoint on level ground")
  parser.add_argument("--export-onnx", action="store_true", help="export the trained Actor to policy.onnx")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--iterations", type=int, default=1)
  parser.add_argument("--milestones", type=int, nargs="+", default=[],
                      help="save after these update counts within this invocation")
  parser.add_argument("--milestones-only", action="store_true", help="save only milestones and final checkpoint")
  parser.add_argument("--steps-per-env", type=int, default=24)
  parser.add_argument("--num-envs", type=int)
  parser.add_argument("--seed", type=int)
  parser.add_argument("--heights", type=float, nargs="+", help="hurdle heights in metres")
  parser.add_argument("--site", choices=("first", "low", "bonus"), help="hurdle position on the official layout")
  parser.add_argument("--start-mode", choices=("near", "mixed", "corner"))
  parser.add_argument("--post-landing-seconds", type=float, help="continuous walking after landing")
  parser.add_argument("--track-approach-speed", action=argparse.BooleanOptionalAction, default=None)
  parser.add_argument("--approach", type=float, nargs=2, metavar=("MIN", "MAX"),
                      help="starting distance from the front edge in metres")
  parser.add_argument("--seconds", type=float, help="maximum episode duration in seconds")
  parser.add_argument("--clearance", action=argparse.BooleanOptionalAction, default=None,
                      help="apply the local clearance term")
  parser.add_argument("--reward-mode", choices=("clearance", "second_step", "second_landing", "clean_aligned"))
  parser.add_argument("--first-front-penalty", type=float, help="nonnegative first-foot front contact penalty")
  parser.add_argument("--first-top-penalty", type=float, help="nonnegative first-foot top contact penalty")
  parser.add_argument("--first-clean-landing-bonus", type=float, help="reward safe first-foot ground contact once")
  parser.add_argument("--contact-landing-reward", type=float, help="stable landing reward when the hurdle was touched")
  parser.add_argument("--second-top-penalty", type=float, help="nonnegative second-foot top contact penalty")
  parser.add_argument("--second-front-penalty", type=float, help="nonnegative second-foot front contact penalty")
  args = parser.parse_args()
  milestones = sorted(set(args.milestones))
  if any(not 0 < update < args.iterations for update in milestones):
    parser.error("milestones must be between 1 and iterations - 1")
  if args.iterations < 1 or args.steps_per_env < 1:
    parser.error("positive iterations and rollout length are required")
  if args.evaluate is None and args.output is None:
    parser.error("training requires --output")
  if args.evaluate and (args.output or args.export_onnx):
    parser.error("--evaluate writes metrics to stdout")
  if args.evaluate_flat and not args.evaluate:
    parser.error("--evaluate-flat requires --evaluate")
  if args.flat_teacher and not args.resume:
    parser.error("--flat-teacher requires a resumed hurdle policy")
  if args.flat_teacher_envs is not None and (not args.flat_teacher or args.flat_teacher_envs < 1):
    parser.error("--flat-teacher-envs requires --flat-teacher and a positive count")
  if args.reset_optimizer and not args.resume:
    parser.error("--reset-optimizer requires --resume")
  checkpoint_path = args.resume or args.evaluate
  cfg = HurdleCfg()
  if checkpoint_path:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "hurdle_cfg" not in (checkpoint.get("infos") or {}):
      parser.error("provide a checkpoint from train_hurdle.py")
    cfg = HurdleCfg(**checkpoint["infos"]["hurdle_cfg"])
  cfg = replace(cfg, **{key: value for key in ("num_envs", "seed", "heights", "site", "approach", "seconds", "clearance", "reward_mode",
                                                    "start_mode", "post_landing_seconds", "track_approach_speed",
                                                    "first_front_penalty", "first_top_penalty", "first_clean_landing_bonus",
                                                    "second_top_penalty", "second_front_penalty", "contact_landing_reward")
                       if (value := getattr(args, key)) is not None})
  flat_teacher_envs = (args.flat_teacher_envs or cfg.num_envs) if args.flat_teacher else 0
  if cfg.num_envs * args.steps_per_env < 2:
    parser.error("the PPO rollout needs at least two transitions")
  if args.output:
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "settings.json").write_text(json.dumps({
      "hurdle_cfg": asdict(cfg), "rollout_steps": args.steps_per_env, "iterations": args.iterations,
      "milestones": milestones, "milestones_only": args.milestones_only, "resume": str(args.resume) if args.resume else None,
      "init_walking": str(args.init_walking) if args.init_walking else None,
      "flat_teacher": str(args.flat_teacher) if args.flat_teacher else None,
      "flat_teacher_envs": flat_teacher_envs,
      "reset_optimizer": args.reset_optimizer,
    }, indent=2) + "\n")
  env = HurdleEnv(cfg, args.device)
  flat = None
  try:
    train = ppo_config(cfg.seed, args.steps_per_env, env.num_envs)
    train["experiment_name"] = "k1_hurdle"
    if args.flat_teacher:
      train["algorithm"]["class_name"] = "__main__:HurdleDistillationPPO"
    runner = HurdleRunner(env, train, str(args.output) if args.output else None, args.device)
    if args.evaluate:
      runner.alg.actor.load_state_dict(checkpoint["actor_state_dict"])
      actor = runner.get_inference_policy(args.device)
      if args.evaluate_flat:
        flat = FlatWalkEnv(cfg.num_envs, cfg.seed, args.device)
        report = evaluate_flat(flat, actor, cfg.seed)
      else:
        report = evaluate(env, actor)
      print(json.dumps(report, indent=2))
      return
    if args.resume:
      if args.reset_optimizer:
        runner.alg.actor.load_state_dict(checkpoint["actor_state_dict"])
        runner.alg.critic.load_state_dict(checkpoint["critic_state_dict"])
        runner.current_learning_iteration = checkpoint["iter"] + 1
      else:
        runner.load(str(args.resume), map_location=args.device)
        runner.current_learning_iteration += 1
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
    if args.flat_teacher:
      flat = FlatWalkEnv(flat_teacher_envs, cfg.seed + 1, args.device)
      teacher = OnnxPolicy(args.flat_teacher, args.device, batch_locomotion=True)
      if not teacher.batched_locomotion:
        raise RuntimeError("reference is not a verified ROBOTIS locomotion ONNX")
      runner.alg.set_teacher(flat, teacher, args.steps_per_env)
    if args.init_walking:
      initialize_actor_from_walking(runner.alg.actor, args.init_walking)
    if args.milestones_only:
      runner.checkpoint_iterations = {
        runner.current_learning_iteration + update - 1 for update in (*milestones, args.iterations)
      }
    previous = 0
    for milestone in (*milestones, args.iterations):
      runner.learn(num_learning_iterations=milestone - previous)
      if milestone < args.iterations:
        runner.current_learning_iteration += 1
      previous = milestone
    if args.export_onnx:
      runner.export_policy_to_onnx(str(args.output))
  finally:
    if flat is not None:
      flat.close()
    env.close()


if __name__ == "__main__":
  main()
