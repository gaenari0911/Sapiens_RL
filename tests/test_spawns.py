"""Physics reset and task-transition regressions for diverse course starts."""


import pytest
import torch

from k1_course.curriculum import section
from k1_course.navigation_env import NavigationCfg, NavigationEnv


@pytest.fixture(scope="module")
def env():
  env = NavigationEnv(NavigationCfg(stage="full", spawn_mode="diverse", partial_goals=True,
                                    num_envs=2, reward_mode="section_v1"))
  yield env
  env.close()


def case(env, name):
  return next(i for i, (region, _) in enumerate(env.spawns.evaluation) if env.spawns.regions[region].name == name)


def reset_at(env, row, name):
  return env.reset(env_ids=torch.tensor([row]), spawn_case=case(env, name))


def test_held_out_spawn_resets_only_one_row_and_skips_previous_obstacles(env):
  reset_at(env, 0, "fin_2_exit")
  assert env.checkpoints[0] == 2
  assert env.section_rewards.fin_index[0] == 2
  pose = env.env.sim.data.qpos[0].clone()
  target = env.spawns.targets(env._ball_xy())[0][0].clone()
  env.episode_length_buf[0] = 15
  obs = reset_at(env, 1, "hurdle_2_exit")["policy"]
  torch.testing.assert_close(env.env.sim.data.qpos[0], pose, rtol=0, atol=0)
  torch.testing.assert_close(env.spawns.targets(env._ball_xy())[0][0], target, rtol=0, atol=0)
  assert env.episode_length_buf.tolist() == [15, 0]
  assert env.checkpoints.tolist() == [2, 3]
  assert env.section_rewards.hurdle_index.tolist() == [0, 2]
  assert obs.isfinite().all()
  torch.testing.assert_close(env._ball_xy(), torch.tensor([env.course.ball_pos[:2]]).expand(2, -1))
  assert not env.env.sim.data.qvel[1].any()


def test_two_goals_advance_without_reset_or_distance_jump(env):
  reset_at(env, 0, "rough_rocks2")
  reset_at(env, 1, "flat_start")
  robot = env.env.scene["robot"]
  row = torch.tensor([0])
  pose = robot.data.root_link_pose_w[row].clone()
  target = env.spawns.targets(env._ball_xy())[0][0]
  pose[0, :2] = env.env.scene.env_origins[0, :2] + target
  robot.write_root_link_pose_to_sim(pose, env_ids=row)
  env.env.sim.forward()
  env.env.sim.sense()
  env._low_obs = env.env.observation_manager.compute()
  before = env.env.sim.data.qpos[0].clone()
  obs, _, done, info = env.step(torch.zeros(2, 3))
  assert not done.any()
  assert env.spawns.waypoint.tolist() == [1, 0]
  assert env.episode_length_buf.tolist() == [1, 1]
  assert (env.env.sim.data.qpos[0, :2] - before[:2]).norm() < .05
  assert info["reward_terms"]["progress"].abs().max() < .05
  torch.testing.assert_close(env.spawns.targets(env._ball_xy())[0][0],
                             torch.tensor(section(env.course, "corner").target))
  assert obs["policy"][0, 2] > 1.


def test_regional_timeout_resets_just_that_row(env):
  reset_at(env, 0, "fin_2_gap")
  reset_at(env, 1, "stairs_platform")
  env.episode_length_buf[:] = env.spawns.budget[env.spawns.region[0]] - 1
  _, _, done, info = env.step(torch.zeros(2, 3))
  assert done.tolist() == [1, 0]
  assert info["time_outs"].tolist() == [True, False]
  assert env.episode_length_buf.tolist() == [0, 120]


def test_eval_poses_are_disjoint_and_repeatable(env):
  held_out = {(region, *torch.tensor(pose, dtype=torch.float32).tolist()) for region, pose in env.spawns.evaluation}
  train = {(region, *pose) for region, poses in enumerate(env.spawns.poses.tolist()) for pose in poses}
  assert len(held_out) == 100 and not held_out.intersection(train)
  assert {region for region, _ in env.spawns.evaluation} == set(range(len(env.spawns.regions)))
  obs_a = env.reset(seed=793)["policy"]
  pose_a = env.env.sim.data.qpos.clone()
  env.reset()
  obs_b = env.reset(seed=793)["policy"]
  torch.testing.assert_close(env.env.sim.data.qpos.clone(), pose_a, rtol=0, atol=0)
  torch.testing.assert_close(obs_a, obs_b, rtol=0, atol=0)
  assert all(abs(pose[-1] - env.spawns.regions[i].heading) <= .32
             for i, pose in env.spawns.evaluation)


def test_numerical_recovery_preserves_failed_spawn_in_transition(env, monkeypatch):
  reset_at(env, 0, "fin_2_gap")
  reset_at(env, 1, "stairs_platform")
  before = env.spawns.region.clone()
  step = env.env.step
  calls = 0

  def corrupt_first_step(action):
    nonlocal calls
    result = step(action)
    if calls == 0:
      env.env.sim.data.qpos[0, 0] = float("nan")
    calls += 1
    return result

  monkeypatch.setattr(env.env, "step", corrupt_first_step)
  _, rewards, done, info = env.step(torch.zeros(2, 3))
  assert done.tolist() == [1, 0]
  assert info["numerical_failure"].tolist() == [True, False]
  torch.testing.assert_close(info["spawn_region"], before, rtol=0, atol=0)
  assert rewards.isfinite().all() and env.episode_length_buf.tolist() == [0, 1]
