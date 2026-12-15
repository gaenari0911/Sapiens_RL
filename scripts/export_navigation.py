"""Export a navigation checkpoint to ONNX and verify it against PyTorch on CPU."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import onnx
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from k1_course.coverage_spawns import SPLIT_SOCCER_MIX, WEIGHTED_TASK_MIX
from k1_course.six_task_spawns import TASKS
from k1_course.curriculum import CURRICULUM_CONTRACT, CURRICULUM_DIM
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.navigation_policy import (
  COMMAND_LIMITS, OBSERVATION_DIM, ONNX_CONTRACT, NavigationDriver, NavigationOnnxPolicy, velocity_command,
)


def validation_rows(cfg: NavigationCfg, default: int) -> int:
  if cfg.rollout_mix == SPLIT_SOCCER_MIX:
    return 12
  if cfg.rollout_mix == WEIGHTED_TASK_MIX:
    return 20
  if cfg.rollout_mix == "six-task-transitions":
    return len(TASKS)
  return default


def validation_observations(actor: MLPModel, cfg: NavigationCfg) -> torch.Tensor:
  rows = validation_rows(cfg, 1)
  env = NavigationEnv(replace(cfg, num_envs=rows))
  try:
    obs = env.get_observations()
    actual = []
    with torch.inference_mode():
      for step in range(16):
        actual.append(obs["policy"][[step % rows]])
        obs, _, _, _ = env.step(actor(obs))
    generator = torch.Generator().manual_seed(cfg.seed)
    synthetic = torch.randn(16, env.observation_dim, generator=generator)
    return torch.cat((*actual, synthetic))
  finally:
    env.close()


def checkpoint_actor(checkpoint, cfg, device="cpu"):
  info = checkpoint["infos"]
  groups = info["runner_cfg"]["obs_groups"]
  options = deepcopy(info["runner_cfg"]["actor"])
  options.pop("class_name")
  options.pop("cnn_cfg", None)
  template = TensorDict({"policy": torch.zeros(1, OBSERVATION_DIM if cfg.stage == "point" else CURRICULUM_DIM)}, batch_size=[1])
  actor = MLPModel(template, groups, "actor", len(COMMAND_LIMITS), **options)
  actor.load_state_dict(checkpoint["actor_state_dict"])
  return actor.to(device).eval()



def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--locomotion-onnx", type=Path, help="local copy of the fixed locomotion actor")
  args = parser.parse_args()

  checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  info = checkpoint["infos"]
  cfg = NavigationCfg(**info["navigation_cfg"])
  if args.locomotion_onnx:
    cfg = replace(cfg, locomotion_onnx=str(args.locomotion_onnx.resolve()))
  actor = checkpoint_actor(checkpoint, cfg)

  exportable = actor.as_onnx(verbose=False).eval()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=args.output.parent) as directory:
    staged = Path(directory) / "navigation.onnx"
    torch.onnx.export(
      exportable, exportable.get_dummy_inputs(), str(staged), opset_version=18,
      input_names=exportable.input_names, output_names=exportable.output_names,
      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}}, dynamo=False,
    )
    model = onnx.load(staged)
    onnx.helper.set_model_props(model, {
      "navigation_contract": ONNX_CONTRACT if cfg.stage == "point" else CURRICULUM_CONTRACT,
      "training_stage": cfg.stage,
      "actor_goal": "lap" if cfg.rollout_mix or cfg.lap_observations else "stage",
      "goal_xy": json.dumps(cfg.goal_xy),
      "training_iteration": str(checkpoint["iter"]),
      "max_forward_speed": str(cfg.max_forward_speed),
    })
    onnx.checker.check_model(model)
    onnx.save(model, staged)

    observations = validation_observations(actor, cfg)
    onnx_policy = NavigationOnnxPolicy(staged, "cpu")
    with torch.inference_mode():
      expected = actor(TensorDict({"policy": observations}, batch_size=[len(observations)]))
      actual = onnx_policy.actor({"actor": observations})
      expected_cmd = velocity_command(expected, onnx_policy.limits)
      actual_cmd = onnx_policy(observations)
      for output, reference in ((actual, expected), (actual_cmd, expected_cmd)):
        torch.testing.assert_close(output[:16], reference[:16], rtol=1e-5, atol=1e-6)
        # Off-distribution synthetic inputs also exercise rarely active normalized features.
        tolerance = 1e-6 if cfg.stage == "point" else 3e-6
        torch.testing.assert_close(output[16:], reference[16:], rtol=1e-5, atol=tolerance)
      torch.testing.assert_close(onnx_policy(observations[:1]), expected_cmd[:1], rtol=1e-5, atol=1e-6)
    if cfg.rollout_mix:
      rows = validation_rows(cfg, 4)
      env = NavigationEnv(replace(cfg, num_envs=rows))
      try:
        drivers = [NavigationDriver(env, onnx_policy, i, env.course, env.perception) for i in range(4)]
        representatives = {}
        for case, (task, _) in enumerate(env.spawns.evaluation):
          representatives.setdefault(env.spawns.regions[task].checkpoints, case)
        phases = set()
        max_error = 0.
        with torch.inference_mode():
          for phase, case in sorted(representatives.items()):
            row = phase % 4
            obs = env.reset(env_ids=torch.tensor([row]), spawn_case=case)
            drivers[row].reset()
            cp = env.checkpoints[row].item()
            phases.add(cp)
            for _ in range(2):
              actions = actor(obs)
              cmd = velocity_command(actions, onnx_policy.limits)[row]
              actual_cmd_row = torch.tensor(drivers[row].command(SimpleNamespace(checkpoints=cp)))
              torch.testing.assert_close(cmd, actual_cmd_row, rtol=1e-5, atol=1e-6)
              max_error = max(max_error, (cmd-actual_cmd_row).abs().max().item())
              for _ in range(env.locomotion_steps-1):
                drivers[row].command(SimpleNamespace(checkpoints=cp))
              obs, _, done, _ = env.step(actions)
              if done[row]:
                break
              cp = env.checkpoints[row].item()
        if phases != set(range(5)):
          raise ValueError(f"Deployment parity missed phases: {phases}")
        print(f"Deployment driver CP0-4 vs training actor max command error: {max_error:.8g}")
      finally:
        env.close()
    print(f"Compared {len(observations)} observations (16 simulation, 16 synthetic) and batch size 1")
    print(f"Max absolute actor error: {(actual - expected).abs().max().item():.8g}")
    print(f"Max absolute velocity command error: {(actual_cmd - expected_cmd).abs().max().item():.8g}")
    staged.replace(args.output)
  print(f"Saved {args.output}")


if __name__ == "__main__":
  main()
