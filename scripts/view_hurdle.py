"""Replay a lower hurdle ONNX in the local MuJoCo viewer."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import torch

from k1_course.hurdle_env import HurdleCfg, HurdleEnv
from k1_course.policy import OnnxPolicy


def copy_state(env, display):
  data = env.unwrapped.sim.data
  display.qpos[:] = data.qpos[0].numpy()
  display.qvel[:] = data.qvel[0].numpy()
  display.mocap_pos[:] = data.mocap_pos[0].numpy()
  display.mocap_quat[:] = data.mocap_quat[0].numpy()


def contact_label(left, right):
  return " + ".join(side for side, hit in (("left", left), ("right", right)) if hit) or "none"


@torch.inference_mode()
def replay(env, policy, label, speed, headless):
  obs = env.reset(seed=env.cfg.seed)
  model = env.unwrapped.sim.mj_model
  display = mujoco.MjData(model)
  copy_state(env, display)
  context = nullcontext(None) if headless else mujoco.viewer.launch_passive(model, display)
  with context as viewer:
    if viewer:
      origin = env.origin[0].tolist()
      with viewer.lock():
        extra = max(0., env.cfg.approach[1] - .65)
        viewer.cam.lookat[:] = [origin[0], origin[1] + env.hurdle_y + .15 + extra / 2, origin[2] + .45]
        viewer.cam.distance = 2.6 + extra
        viewer.cam.azimuth = 12
        viewer.cam.elevation = -28
    attempt = 1
    while viewer is None or viewer.is_running():
      for step in range(env.max_episode_length):
        if viewer is not None and not viewer.is_running():
          return
        start = time.monotonic()
        obs, _, done, info = env.step(policy({"actor": obs["policy"]}), reset_done=False)
        foot = contact_label(*info["foot_contact"][0].tolist())
        shin = contact_label(*info["shin_contact"][0].tolist())
        status = "approach / crossing"
        if done.item():
          status = next((text for key, text in (
            ("clean", "clean landing"), ("landed", "landed after contact"),
            ("numerical_failure", "numerical failure"), ("fallen", "fell"),
            ("time_outs", "time limit")) if info[key].item()), "left corridor")
        if not info["numerical_failure"].item():
          with viewer.lock() if viewer else nullcontext():
            copy_state(env, display)
        if viewer:
          viewer.set_texts([(
            mujoco.mjtFontScale.mjFONTSCALE_150.value,
            mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
            label, f"{status} | foot: {foot} | shin: {shin}",
          )])
          viewer.sync(state_only=True)
          time.sleep(max(0., env.step_dt / speed - (time.monotonic() - start)))
        if done.item():
          elapsed = (step + 1) * env.step_dt
          print(f"{label} | attempt {attempt} | {elapsed:.2f} s | {status} | foot: {foot} | shin: {shin}",
                flush=True)
          if headless:
            mujoco.mj_forward(model, display)
            return
          time.sleep(.8)
          obs = env.reset()
          attempt += 1
          break


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("onnx", type=Path)
  parser.add_argument("--seed", type=int, default=953)
  parser.add_argument("--height", type=float, default=.143)
  parser.add_argument("--site", choices=("low", "bonus"), default="low")
  parser.add_argument("--approach", type=float, nargs=2, default=(.35, .65), metavar=("MIN", "MAX"))
  parser.add_argument("--seconds", type=float, default=5.)
  parser.add_argument("--speed", type=float, default=1., help="playback multiplier")
  parser.add_argument("--label", help="name shown in the window")
  parser.add_argument("--headless", action="store_true", help="run one episode and print its result")
  args = parser.parse_args()
  if not math.isfinite(args.speed) or args.speed <= 0:
    parser.error("--speed must be positive")
  policy = OnnxPolicy(args.onnx, "cpu")
  cfg = HurdleCfg(num_envs=1, seed=args.seed, heights=(args.height,), site=args.site,
                  approach=tuple(args.approach), seconds=args.seconds)
  env = HurdleEnv(cfg)
  try:
    label = args.label or f"{args.onnx.parent.name} | {args.height * 100:g} cm"
    replay(env, policy, label, args.speed, args.headless)
  finally:
    env.close()


if __name__ == "__main__":
  main()
