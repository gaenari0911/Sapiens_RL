"""View a fixed soccer start with the reference controller or a trained ONNX."""

import argparse
import json
from contextlib import nullcontext
import math
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import torch

from evaluate_soccer_split import install_poses
from k1_course.spawns import SpawnClearance
from k1_course.controller import CourseState
from k1_course.follower import PoseTask, PushTask
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.navigation_policy import CURRICULUM_CONTRACT, NavigationOnnxPolicy


@torch.inference_mode()
def run(env, side, policy, headless, policy_label=None, trace=None):
    course = env.course
    ball_x, ball_y, _ = course.ball_pos
    offset = {"left": -.75, "right": .75, "behind": 0.0}.get(side, 0.0)
    start = (ball_x + offset, ball_y - .68, math.pi / 2)
    if trace is not None:
        *start, ball_x, ball_y = trace["steps"][0]["start"]
    x, y, yaw = start
    clearance = SpawnClearance(env.unwrapped, course)
    if clearance.find_height(x, y, course.ground_height(x, y), yaw) is None:
        raise ValueError(f"Unsafe soccer start: {start}")
    install_poses(env, [start], torch.tensor([[ball_x, ball_y]]))

    tasks = [
        PoseTask(ball_x, y, yaw, tol=.055),
        PoseTask(ball_x, ball_y - .38, yaw, tol=.04, x_from_ball=True),
        PushTask((course.goal_centre_x, course.top_y1 + .3), course.top_y1 - .6, .60),
    ]
    stage = 0
    sim = env.unwrapped.sim
    display = mujoco.MjData(sim.mj_model)
    label = f"{side} | {policy_label or ('PPO' if policy else 'Reference')}"
    font = mujoco.mjtFontScale.mjFONTSCALE_150.value
    corner = mujoco.mjtGridPos.mjGRID_TOPLEFT.value
    obs = env.reset(seed=101)
    context = nullcontext(None) if headless else mujoco.viewer.launch_passive(sim.mj_model, display)
    status = "recorded_commands_finished"
    elapsed = 0.0
    with context as viewer:
        if viewer:
            viewer.cam.lookat[:] = [ball_x, ball_y, .2]
            viewer.cam.distance = 4.6
            viewer.cam.elevation = -65
            viewer.cam.azimuth = 90
            viewer.set_texts([(font, corner, "Soccer", label)])
        steps = len(trace["steps"]) if trace is not None else env.max_episode_length
        for step in range(steps):
            if viewer and not viewer.is_running():
                return
            started = time.monotonic()
            if viewer:
                display.qpos[:] = sim.data.qpos[0].numpy()
                viewer.sync(state_only=True)
            if trace is not None:
                action = env.last_command.new_tensor([trace["steps"][step]["action"]])
            elif policy:
                action = policy.actor({"actor": obs["policy"]})
            else:
                px, py, pz = env._position()[0].tolist()
                bx, by = env._ball_xy()[0].tolist()
                state = CourseState(0, step * env.step_dt, env.step_dt, px, py, pz,
                                    env._robot.heading_w.item(), bx, by, "running", 2)
                command = None
                while stage < len(tasks) and command is None:
                    command = tasks[stage].command(state)
                    if command is None:
                        stage += 1
                action = env.last_command.new_tensor([command or (0., 0., 0.)]) / env._command_limits
            obs, _, done, info = env.step(action)
            elapsed = (step + 1) * env.step_dt
            if done.item():
                status = next(key for key in ("goal_reached", "fallen", "time_outs", "numerical_failure", "missed_checkpoint")
                              if info[key].item())
                break
            if viewer:
                time.sleep(max(0., env.step_dt - (time.monotonic() - started)))
        print(f"{label} | {status} | {elapsed:.1f}s", flush=True)
        if viewer and viewer.is_running():
            if status == "recorded_commands_finished":
                display.qpos[:] = sim.data.qpos[0].numpy()
            viewer.set_texts([(font, corner, "Soccer", f"{label} | {status}")])
            viewer.sync(state_only=True)
            while viewer.is_running():
                time.sleep(.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", nargs="?", choices=("left", "right", "behind"))
    parser.add_argument("--onnx", type=Path, help="upper PPO ONNX; default is the reference controller")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--trace", type=Path, help="re-simulate the actions saved in a training goal JSON")
    args = parser.parse_args()
    if args.trace and (args.side or args.onnx):
        parser.error("--trace uses the recorded start and actions")
    if not args.trace and not args.side:
        parser.error("provide a start side or --trace")
    trace = json.loads(args.trace.read_text()) if args.trace else None
    if trace is not None and not trace.get("steps"):
        parser.error("trace must contain at least one recorded step")
    side = args.side or trace["group"]
    label = args.trace.stem if args.trace else args.onnx.name if args.onnx else None
    policy = NavigationOnnxPolicy(args.onnx, "cpu") if args.onnx else None
    if policy and policy.contract != CURRICULUM_CONTRACT:
        parser.error("soccer replay requires a curriculum ONNX")
    cfg = NavigationCfg(stage="soccer", lap_observations=True, reward_mode="course_v2",
                        max_episode_length=max(220, len(trace["steps"])) if trace else 220, seed=101)
    env = NavigationEnv(cfg)
    try:
        run(env, side, policy, args.headless, label, trace)
    finally:
        env.close()


if __name__ == "__main__":
    main()
