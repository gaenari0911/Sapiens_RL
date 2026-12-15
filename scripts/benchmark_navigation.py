"""Validate and time one actual K1 simulation batch, then compare fixed and batched ONNX."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import resource
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import onnxruntime as ort
import torch

from k1_course.curriculum import CoursePerception
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.policy import OnnxPolicy


def elapsed_call(fn, device, repeats):
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  start = perf_counter()
  for _ in range(repeats):
    result = fn()
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  return (perf_counter() - start) * 1000 / repeats, result


def contact_reset(env, action):
  # Put just row 0 beside a wall facing north. Every other row stays at its own spawn.
  ids = torch.tensor([0], device=env.device)
  term = env.env.event_manager.get_term_cfg("reset_base")
  previous = term.params["pose_range"]
  try:
    term.params["pose_range"] = {"x": (1.1, 1.1), "y": (0.5, 0.5), "yaw": (math.pi/2, math.pi/2)}
    obs = env.reset(env_ids=ids)
  finally:
    term.params["pose_range"] = previous
  forward = obs["policy"][0, 17].item()
  assert 0 < forward < 0.2, forward
  env.episode_length_buf[0] = env.max_episode_length - 1
  before = env.episode_length_buf.clone()
  obs, _, done, info = env.step(action)
  assert info["wall_contact_starts"][0].item() > 0
  assert done[0] and info["time_outs"][0] and not done[1:].any()
  assert env.episode_length_buf[0] == 0 and env.env.episode_length_buf[0] == 0
  assert env.last_command[0].count_nonzero() == 0 and env.checkpoints[0] == 0
  torch.testing.assert_close(env.episode_length_buf[1:], before[1:] + 1)
  torch.testing.assert_close(env._position()[0, :2], action.new_zeros(2), rtol=0, atol=0.051)
  assert obs["policy"].isfinite().all()
  return {"front_range_m": forward, "contact_starts": info["wall_contact_starts"][0].item(),
          "reset_rows": done.nonzero(as_tuple=True)[0].tolist()}


def benchmark(env, steps, repeats):
  device = env.device
  n = env.num_envs
  action = torch.zeros(n, 3, device=device)
  action[:, 0] = 1
  # Compare the CUDA sensor backend against the CPU geometry before advancing physics.
  ray_metrics = {}
  if device.type == "cuda":
    pos = env.env.scene["robot"].data.root_link_pos_w
    yaw = env.env.scene["robot"].data.heading_w
    native = CoursePerception(env.env)
    expected = native.scan(pos.cpu(), yaw.cpu())
    ray_ms, rays = elapsed_call(lambda: env.perception.scan(pos, yaw), device, repeats)
    torch.testing.assert_close(rays.cpu(), expected, atol=1e-4, rtol=1e-5)
    ray_metrics = {"batch_scan_ms": ray_ms, "ray_max_error_m": (rays.cpu()-expected).abs().max().item()}
  check = contact_reset(env, action)
  env.reset(seed=env.cfg.seed)
  env.step(action)
  env.step(action)
  # Copy samples outside the timed rollout. Inputs include gait phase and distinct reset noise.
  samples = env._low_obs["actor"].clone()
  if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
  start = perf_counter()
  valid_low_steps = torch.zeros((), dtype=torch.long, device=device)
  for _ in range(steps):
    obs, reward, _, info = env.step(action)
    valid_low_steps += info["locomotion_steps"].sum()
  if device.type == "cuda":
    torch.cuda.synchronize(device)
  seconds = perf_counter() - start
  assert obs["policy"].isfinite().all() and reward.isfinite().all()
  cpu = torch.device("cpu")
  low = env._policy
  host = samples.cpu()
  reference = OnnxPolicy(env.cfg.locomotion_onnx, "cpu")
  assert reference.fixed_batch_1 and low.batched_locomotion
  expected = reference({"actor": host})
  actual = low({"actor": samples})
  assert actual.device == samples.device
  torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=2e-5)
  fixed_ms, _ = elapsed_call(lambda: reference({"actor": host}), cpu, repeats)
  batch_ms, _ = elapsed_call(lambda: low({"actor": samples}), device, repeats)
  report = {"num_envs": n, "upper_steps_per_env": steps, "rollout_wall_s": seconds,
            "upper_transitions_per_s": n * steps / seconds,
            "active_locomotion_transitions_per_s": int(valid_low_steps) / seconds,
            "actor_input_shape": list(samples.shape), "providers": low.sess.get_providers(),
            "io_binding": low.cuda_stream is not None, "max_abs_error": (actual.cpu()-expected).abs().max().item(),
            "original_cpu_row_loop_ms": fixed_ms, "batched_resident_ms": batch_ms,
            "inference_repeats": repeats, "wall_and_reset_probe": check,
            "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
  if device.type == "cuda":
    h2d, _ = elapsed_call(lambda: host.to(device), device, repeats)
    d2h, _ = elapsed_call(lambda: actual.cpu(), device, repeats)
    free, total = torch.cuda.mem_get_info(device)
    report.update(**ray_metrics, input_h2d_ms=h2d, output_d2h_ms=d2h,
                  torch_peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                  device_used_mib=(total-free)/2**20, device_total_mib=total/2**20,
                  gpu=torch.cuda.get_device_name(device))
  return report


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--device", default="cpu")
  p.add_argument("--num-envs", type=int, required=True)
  p.add_argument("--steps", type=int, default=8)
  p.add_argument("--repeats", type=int, default=20)
  p.add_argument("--seed", type=int, default=101)
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()
  if min(args.num_envs, args.steps, args.repeats) < 1:
    p.error("batch, steps and repeats must be positive")
  if args.output.exists():
    p.error("choose a new output path")
  env = NavigationEnv(NavigationCfg(stage="full", num_envs=args.num_envs, seed=args.seed), device=args.device)
  try:
    with torch.inference_mode():
      report = benchmark(env, args.steps, args.repeats)
    source = Path(env.cfg.locomotion_onnx)
    report.update(stage=env.stage, seed=args.seed, device=args.device, policy=source.name,
                  sha256=hashlib.sha256(source.read_bytes()).hexdigest(), platform=platform.platform(),
                  torch=torch.__version__, ort=ort.__version__, mujoco=version("mujoco"),
                  mujoco_warp=version("mujoco-warp"), warp=version("warp-lang"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
      json.dump(report, f, indent=2)
      f.write("\n")
    print(json.dumps(report))
  finally:
    env.close()


if __name__ == "__main__":
  main()
