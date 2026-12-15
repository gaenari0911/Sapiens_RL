"""Author K1 hurdle keyframes and test them through the stock joint position controller."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import select
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from k1_course.hurdle_env import HURDLE_BODY, HurdleCfg, HurdleEnv
from view_hurdle import copy_state


HELP = """Terminal commands (press Enter after each):
  joints                   list the joint angles in degrees
  joint NAME DEG            set one joint angle in degrees
  move DX DY DZ             move the base by metres in course coordinates (-Y is forward)
  check                    print the robot parts touching the selected hurdle
  save NAME [SECONDS]       save a keyframe (first at t=0, later +SECONDS, default .35)
  load NAME                restore a saved keyframe for editing
  replace NAME             update a saved pose, keeping its time
  quit                     close editor
"""


def save_json(path, payload):
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(path.suffix + ".part")
  temporary.write_text(json.dumps(payload, indent=2) + "\n")
  temporary.replace(path)


def configure_camera(viewer, env):
  if viewer:
    origin = env.origin[0].tolist()
    with viewer.lock():
      viewer.cam.lookat[:] = [origin[0], origin[1] + env.hurdle_y + .1, origin[2] + .45]
      viewer.cam.distance = 2.5
      viewer.cam.azimuth = 12
      viewer.cam.elevation = -22
      viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True


def edit(env, display, viewer, output, frames):
  model = env.unwrapped.sim.mj_model
  term = env.unwrapped.action_manager.get_term("joint_pos")
  joints = {name: model.joint(f"robot/{name}") for name in term.target_names}
  hurdle_geom = env.unwrapped.scene[HURDLE_BODY].indexing.geom_ids.item()
  print(HELP, flush=True)
  while viewer is None or viewer.is_running():
    if viewer:
      viewer.sync(state_only=True)
      if not select.select([sys.stdin], [], [], .03)[0]:
        continue
    words = sys.stdin.readline().split()
    if not words or words == ["quit"]:
      return
    with viewer.lock() if viewer else nullcontext():
      try:
        command, *args = words
        if command == "joint":
          name, raw_angle = args
          joint = joints[name]
          angle = math.radians(float(raw_angle))
          if not math.isfinite(angle) or (joint.limited and not joint.range[0] <= angle <= joint.range[1]):
            raise ValueError(f"{name} is outside its joint limits")
          display.qpos[joint.qposadr[0]] = angle
        elif command == "move":
          delta = np.array([float(v) for v in args])
          if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("use move DX DY DZ")
          display.qpos[:3] += delta
        elif command == "joints" and not args:
          for name, joint in joints.items():
            print(f"{name}: {math.degrees(display.qpos[joint.qposadr[0]]):.2f} deg", flush=True)
        elif command == "check" and not args:
          mujoco.mj_forward(model, display)
          hits = set()
          for contact in display.contact[:display.ncon]:
            if hurdle_geom in (contact.geom1, contact.geom2) and contact.dist <= 0.:
              other = contact.geom2 if contact.geom1 == hurdle_geom else contact.geom1
              if model.geom(other).name.startswith("robot/"):
                hits.add(model.body(model.geom_bodyid[other]).name)
          print("Hurdle contact in this pose: " + (", ".join(sorted(hits)) or "none"), flush=True)
        elif (command == "save" and len(args) in (1, 2)) or (command == "replace" and len(args) == 1):
          name = args[0]
          index = next((i for i, frame in enumerate(frames) if frame["name"] == name), None)
          if command == "save" and index is not None:
            raise ValueError("use a unique keyframe name")
          if command == "replace" and index is None:
            raise ValueError("unknown keyframe")
          duration = float(args[1]) if len(args) == 2 else .35
          if not math.isfinite(duration) or duration <= 0.:
            raise ValueError("duration must be positive")
          when = frames[index]["time_s"] if index is not None else (frames[-1]["time_s"] + duration if frames else 0.)
          frame = {"name": name, "time_s": when, "qpos": display.qpos.tolist(),
                   "joint_rad": {key: float(display.qpos[joint.qposadr[0]])
                                 for key, joint in joints.items()}}
          if index is None:
            frames.append(frame)
          else:
            frames[index] = frame
          save_json(output, {"site": env.cfg.site, "height_m": env.cfg.heights[0], "frames": frames})
          print(f"Saved {name} at {when:.2f}s in {output}", flush=True)
        elif command == "load" and len(args) == 1:
          frame = next((frame for frame in frames if frame["name"] == args[0]), None)
          if frame is None:
            raise ValueError("unknown keyframe")
          display.qpos[:] = frame["qpos"]
        else:
          print(HELP, flush=True)
        mujoco.mj_forward(model, display)
      except (KeyError, ValueError) as error:
        print(f"Edit rejected: {error}", flush=True)


def replay(env, display, viewer, frames, output, speed):
  sim = env.unwrapped.sim
  term = env.unwrapped.action_manager.get_term("joint_pos")
  times = np.array([frame["time_s"] for frame in frames])
  if len(frames) < 2 or times[0] != 0. or not np.isfinite(times).all() or not (np.diff(times) > 0.).all():
    raise ValueError("replay requires at least two keyframes with increasing times, starting at zero")
  targets = np.array([[frame["joint_rad"][name] for name in term.target_names] for frame in frames])
  initial = env.origin.new_tensor(frames[0]["qpos"])
  if initial.shape != sim.data.qpos[0].shape or not torch.isfinite(initial).all() or not np.isfinite(targets).all():
    raise ValueError("keyframes do not match the compiled K1 course model")
  # Initialize once, then advance the actual physics with joint targets only.
  sim.data.qpos[0] = initial
  sim.data.qvel[0] = 0.
  sim.forward()
  sim.sense()
  trace = []
  for tick in range(math.ceil((times[-1] + .50) / env.step_dt)):
    if viewer and not viewer.is_running():
      break
    start = time.monotonic()
    when = tick * env.step_dt
    target = env.origin.new_tensor([[np.interp(when, times, col) for col in targets.T]])
    action = (target - term.offset) / term.scale
    prior_qpos = sim.data.qpos[0].tolist()
    prior_qvel = sim.data.qvel[0].tolist()
    _, _, done, info = env.step(action, reset_done=False)
    trace.append({"time_s": when, "qpos_before": prior_qpos, "qvel_before": prior_qvel,
                  "joint_targets_rad": target[0].tolist(), "action": action[0].tolist(),
                  "qpos_after": sim.data.qpos[0].tolist(), "qvel_after": sim.data.qvel[0].tolist(),
                  "foot_contact_so_far": info["foot_contact"][0].tolist(),
                  "shin_contact_so_far": info["shin_contact"][0].tolist(),
                  **{name: bool(info[name].item()) for name in ("touched", "landed", "clean", "fallen", "numerical_failure")}})
    if viewer and not trace[-1]["numerical_failure"]:
      with viewer.lock():
        copy_state(env, display)
      viewer.sync(state_only=True)
      time.sleep(max(0., env.step_dt / speed - (time.monotonic() - start)))
    if done.item():
      break
  if output:
    save_json(output, {"site": env.cfg.site, "height_m": env.cfg.heights[0],
                       "joint_order": term.target_names, "steps": trace})
  if trace:
    end = trace[-1]
    print(f"Replay: contact={end['touched']}, landed={end['landed']}, clean={end['clean']}, fell={end['fallen']}",
          flush=True)
  while viewer and viewer.is_running():
    time.sleep(.05)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, help="save authored keyframes or a physics replay trace")
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument("--replay", type=Path, help="check saved keyframes using physical simulation")
  mode.add_argument("--edit", type=Path, help="open keyframes for editing and save to a new output")
  parser.add_argument("--headless", action="store_true", help="operate without opening a window")
  parser.add_argument("--speed", type=float, default=.5, help="replay playback multiplier")
  args = parser.parse_args()
  if not math.isfinite(args.speed) or args.speed <= 0.:
    parser.error("--speed must be positive")
  if args.replay is None and args.output is None:
    parser.error("editing requires --output")
  if args.output and args.output.exists():
    parser.error("--output must be a new file")
  source = args.replay or args.edit
  saved = json.loads(source.read_text()) if source else None
  cfg = HurdleCfg(num_envs=1, approach=(.45, .45))
  if saved:
    cfg = HurdleCfg(num_envs=1, site=saved["site"], heights=(saved["height_m"],),
                    seconds=max(5., saved["frames"][-1]["time_s"] + .6))
  env = HurdleEnv(cfg)
  try:
    with torch.inference_mode():
      model = env.unwrapped.sim.mj_model
      display = mujoco.MjData(model)
      copy_state(env, display)
      mujoco.mj_forward(model, display)
      context = nullcontext(None) if args.headless else mujoco.viewer.launch_passive(model, display)
      with context as viewer:
        configure_camera(viewer, env)
        if args.replay:
          replay(env, display, viewer, saved["frames"], args.output, args.speed)
        else:
          edit(env, display, viewer, args.output, saved["frames"] if saved else [])
  finally:
    env.close()


if __name__ == "__main__":
  main()
