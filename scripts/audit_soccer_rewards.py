"""Compare scripted K1 trajectories through the training environment and the official CP3 transition."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from k1_course.controller import CourseState
from k1_course.follower import CourseFollower, PoseTask
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.navigation_policy import COMMAND_LIMITS

CASES = ("stand", "approach", "align", "off_target", "short_push", "score")


@torch.inference_mode()
def audit(start, seed, steps, wall_detour=False, soccer_commit_reward=False, device="cpu",
          *, soccer_recovery_reward=False):
  cases = ("align", "wall_then_align") if wall_detour else CASES
  full = start == "last_fin"
  env = NavigationEnv(NavigationCfg(stage="full" if full else "soccer", num_envs=len(cases),
                                    max_episode_length=steps+1, reward_mode="course_v2", seed=seed,
                                    soccer_commit_reward=soccer_commit_reward,
                                    soccer_recovery_reward=soccer_recovery_reward), device=device)
  try:
    c = env.course
    bx, by, _ = c.ball_pos
    fin = c.fins()[-1]
    x, y, yaw = (fin.x+.55, fin.gap_y, math.pi) if full else (bx, by-.80, math.pi/2-.25)
    event = env.env.event_manager.get_term_cfg("reset_base")
    event.params["pose_range"] = {k: (v, v) for k, v in zip(("x", "y", "yaw"), (x, y, yaw), strict=True)}
    drivers = []
    for i, case in enumerate(cases):
      ids = env._env_ids[i:i+1]
      env.reset(seed=seed, env_ids=ids)
      if full:
        timer = env.timers[i]
        timer.started, timer.status, timer.cp_times = True, "running", [0., 0., None, None]
        env.checkpoints[i] = 2
        env.section_rewards.reset(ids, env._position())
        env.soccer_rewards.reset(ids)
      driver = CourseFollower(c)
      if full:
        route = driver.tasks[0]
        route.idx = int(np.linalg.norm(route.path - (x, y), axis=1).argmin())
      else:
        driver.k = 1
      if case == "off_target":
        driver.tasks[3].target[0] += 1.15
      drivers.append(driver)
    for state in (env._position(), env._robot.heading_w[:, None], env._robot.joint_pos,
                  env._robot.joint_vel, env._ball_xy(), env.env.sim.data.qvel[:]):
      torch.testing.assert_close(state, state[:1].expand_as(state), atol=1e-5, rtol=0)
    detour = PoseTask(bx, c.top_y0-.20, -math.pi/2, timeout=60.)
    results = [dict(case=case, steps=0, discounted=0., terms={}, first_enabled_step=None,
                    aligned_step=None, max_ball_forward=0., goal_step=None, post_goal_steps=0,
                    return_before_score=None, first_push_step=None, first_commit_step=None, last_commit_step=None,
                    after_goal_soccer=0., entered_hurdle_lane=False, contacts=0, fallen=False,
                    first_foot_ball_step=None)
               for case in cases]
    ended = [False] * len(cases)
    for step in range(steps):
      poses = env._position().tolist()
      headings = env._robot.heading_w.tolist()
      balls = env._ball_xy().tolist()
      enabled = env.soccer_rewards.enabled.tolist()
      ready = env.soccer_rewards.ready_seen.tolist()
      commands = []
      for i, (case, driver, r) in enumerate(zip(cases, drivers, results, strict=True)):
        px, py, z = poses[i]
        if enabled[i] and r["first_enabled_step"] is None:
          r["first_enabled_step"] = step
        if enabled[i] and ready[i] and r["aligned_step"] is None:
          r["aligned_step"] = step
        state = CourseState(i, step*env.step_dt, env.step_dt, px, py, z, headings[i],
                            *balls[i], "running", int(env.checkpoints[i]))
        detouring = case == "wall_then_align" and r["contacts"] == 0
        cmd = (detour.command(state) or (0., 0., 0.)) if detouring else driver.command(state)
        stop = (case == "stand" or (case == "approach" and math.dist((px,py), balls[i]) < .60)
                or (case in ("align", "wall_then_align") and not detouring and r["aligned_step"] is not None)
                or (case == "short_push" and r["max_ball_forward"] > .12))
        if stop or ended[i]:
          cmd = (0., 0., 0.)
        commands.append(cmd)
      obs, reward, done, info = env.step(torch.tensor(commands) / torch.tensor(COMMAND_LIMITS))
      terms = info["reward_terms"]
      torch.testing.assert_close(reward, sum(terms.values()))
      commit = terms.get("soccer_commit")
      for i, r in enumerate(results):
        if ended[i]:
          continue
        r["steps"] += 1
        if (r["first_foot_ball_step"] is None and "foot_ball_contacts" in info
            and info["foot_ball_contacts"][i].any()):
          r["first_foot_ball_step"] = step + 1
        r["contacts"] += int(info["wall_contact_starts"][i])
        r["fallen"] |= bool(info["fallen"][i])
        r["max_ball_forward"] = max(r["max_ball_forward"], float(info["ball_xy"][i, 1])-by)
        if r["goal_step"] is None:
          if commit is not None and commit[i] > 0:
            if r["first_commit_step"] is None:
              r["first_commit_step"] = step+1
            r["last_commit_step"] = step+1
          if terms["soccer_push"][i] > 0 and r["first_push_step"] is None:
            r["first_push_step"] = step+1
          if terms["soccer_score"][i] > 0:
            r["return_before_score"] = r["discounted"]
          for k, v in terms.items():
            r["terms"][k] = r["terms"].get(k, 0.) + float(v[i])
          r["discounted"] += .99**step * float(reward[i])
          if terms["soccer_score"][i] > 0:
            r["goal_step"] = step+1
            assert terms["goal"][i] == 0
            if full:
              assert not done[i] and info["checkpoints"][i] == 3 and terms["checkpoint"][i] == 0
              assert obs["policy"][i,-1] == .75 and obs["policy"][i,24:28].eq(0).all()
              drivers[i].k = 4
        else:
          r["post_goal_steps"] += 1
          r["after_goal_soccer"] += sum(abs(float(v[i])) for k,v in terms.items() if k.startswith("soccer_"))
          px, py = env._position()[i,:2].tolist()
          r["entered_hurdle_lane"] |= abs(px) < c.half_w and py < c.top_y0
          assert r["after_goal_soccer"] == 0.
        ended[i] = bool(done[i]) or r["entered_hurdle_lane"]
    return dict(start=start, pose=(x,y,yaw), seed=seed, soccer_commit_reward=soccer_commit_reward,
                soccer_recovery_reward=soccer_recovery_reward, results=results)
  finally:
    env.close()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--start", choices=("behind_ball", "last_fin"), required=True)
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--seed", type=int, default=101)
  parser.add_argument("--steps", type=int, default=300)
  parser.add_argument("--wall-detour", action="store_true", help="compare a clean alignment with a wall contact detour")
  parser.add_argument("--soccer-commit-reward", action="store_true")
  parser.add_argument("--soccer-recovery-reward", action="store_true")
  parser.add_argument("--device", default="cpu")
  args = parser.parse_args()
  result = audit(args.start, args.seed, args.steps, args.wall_detour, args.soccer_commit_reward, args.device,
                 soccer_recovery_reward=args.soccer_recovery_reward)
  args.output.write_text(json.dumps(result, indent=2)+"\n")
