"""CPU section transitions. Pose injection exercises boundaries independently of actor skill."""

from types import SimpleNamespace

import pytest
import torch

from k1_course.curriculum import CURRICULUM_DIM, STAGES, section
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.navigation_policy import NavigationDriver


def place(env, entity, xy, row=0):
  body = env.env.scene[entity]
  ids = torch.tensor([row])
  pose = body.data.root_link_pose_w[ids].clone()
  origin = env.env.scene.env_origins[row]
  pose[0, :2] = origin[:2] + pose.new_tensor(xy)
  z = env.course.ball_radius if entity == "ball" else (
    env.course.ground_height(*xy) + body.data.default_root_state[row, 2].item() + 0.025)
  pose[0, 2] = origin[2] + z
  body.write_root_link_pose_to_sim(pose, env_ids=ids)
  body.write_root_link_velocity_to_sim(torch.zeros(1, 6), env_ids=ids)
  env.env.sim.forward()
  env.env.sim.sense()
  env._low_obs = env.env.observation_manager.compute()


@pytest.mark.parametrize("stage", STAGES)
def test_section_start_transition_and_reset(stage):
  env = NavigationEnv(NavigationCfg(stage=stage, num_envs=2, max_episode_length=3))
  try:
    c = env.course
    setup = section(c, stage)
    obs = env.reset(seed=101)["policy"]
    start = env._position()[:, :2]
    assert (start - start.new_tensor(setup.start[:2])).abs().max() <= 0.051
    yaw_error = env._robot.heading_w - setup.start[2]
    assert yaw_error.sin().abs().max() < 0.101 and yaw_error.cos().min() > 0.99
    assert obs.shape == (2, CURRICULUM_DIM) and obs.isfinite().all()
    assert torch.all((obs[:, 15:20] >= 0) & (obs[:, 15:20] <= 3))
    phase = {"flat": 0, "full": 0, "corner": 1, "stairs": 1, "zigzag": 2, "soccer": 2, "hurdles": 3}
    assert (obs[:, 28] == phase[stage] / 4).all()
    if stage == "corner":
      assert (obs[:, 17] < 1.6).all() and (obs[:, 17] > 1.2).all()
    if stage == "zigzag":
      fin = c.fins()[0]
      probe = env.env.scene.env_origins[:1] + start.new_tensor([fin.x + 0.5, (fin.y0 + fin.y1) / 2, 0.8])
      toward = env.perception.scan(probe, start.new_tensor([torch.pi]))
      away = env.perception.scan(probe, start.new_zeros(1))
      assert toward[0, 2].item() == pytest.approx(0.5 - c.fin_thickness / 2, abs=1e-4)
      assert away[0, 2] > toward[0, 2] + 0.5
    if stage == "hurdles":
      probe = env.env.scene.env_origins[:1] + start.new_tensor([0, max(c.low_hurdles) + 0.30, 0.8])
      ground = env.perception.scan(probe, start.new_tensor([-torch.pi / 2]))[0, 5:]
      torch.testing.assert_close(ground, start.new_tensor([0, c.low_hurdle_height, 0, 0]), atol=1e-4, rtol=0)
    if stage == "stairs":
      assert (obs[:, 23] >= c.step_height - 1e-4).all()
    if stage == "soccer":
      assert (obs[:, 24] > 0.55).all() and (obs[:, 26] > obs[:, 24]).all()
    else:
      assert (obs[:, 24:28] == 0).all()
    actions = torch.zeros(2, 3)
    if stage == "full":
      seen = []
      def actor(input):
        seen.append(input)
        return actions[:1]
      actor.goal = torch.zeros(2)
      driver = NavigationDriver(env.env, actor, 1, c, env.perception)
      driver.command(SimpleNamespace(checkpoints=0))
      torch.testing.assert_close(seen[0], obs[1:2], rtol=0, atol=0)
      # Feed physical states through the protected timer, including an out-of-order finish.
      env.max_episode_length = 20
      place(env, "robot", (c.start_line_x + 0.15, 0))
      env.step(actions)
      place(env, "robot", (c.cp1_x + 0.2, 0))
      _, _, _, info = env.step(actions)
      assert info["checkpoints"].tolist() == [1, 0]
      assert info["reward_terms"]["checkpoint"].tolist() == [1, 0]
      assert abs(info["reward_terms"]["progress"][0].item()) < 0.1
      place(env, "robot", (0, c.lap_end_y - 0.1))
      _, _, done, info = env.step(actions)
      assert done.tolist() == [1, 0] and info["missed_checkpoint"].tolist() == [True, False]
      assert env.checkpoints.tolist() == [0, 0]
      for xy in ((c.start_line_x + 0.15, 0), (c.cp1_x + 0.2, 0), (c.L, c.cp2_y + 0.2)):
        place(env, "robot", xy)
        env.step(actions)
      place(env, "ball", (c.goal_centre_x, c.top_y1 + c.ball_radius + 0.05))
      env.step(actions)
      place(env, "robot", (0, c.cp4_y - 0.1))
      env.step(actions)
      assert env.checkpoints.tolist() == [4, 0]
      place(env, "robot", (0, c.lap_end_y - 0.1))
    elif stage == "soccer":
      place(env, "ball", (c.goal_centre_x, c.top_y1))
      _, _, done, _ = env.step(actions)
      assert not done.any()
      place(env, "ball", (c.goal_centre_x, c.top_y1 + c.ball_radius + 0.05))
    else:
      place(env, "robot", setup.target)
    new, _, done, info = env.step(actions)
    assert done.tolist() == [1, 0] and info["goal_reached"].tolist() == [True, False]
    assert not info["time_outs"].any()
    assert env.episode_length_buf[0] == 0 and env.episode_length_buf[1] > 0
    assert (env._position()[0, :2] - start.new_tensor(setup.start[:2])).abs().max() <= 0.051
    torch.testing.assert_close(env._ball_xy()[0], start.new_tensor(c.ball_pos[:2]), atol=1e-4, rtol=0)
    assert new["policy"].isfinite().all()
    env.episode_length_buf[1] = env.max_episode_length - 1
    _, _, done, info = env.step(actions)
    assert done.tolist() == [0, 1] and info["time_outs"].tolist() == [False, True]
  finally:
    env.close()
