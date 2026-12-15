"""Regression tests for the continuous, course-balanced spawn mode."""

from collections import Counter, defaultdict

import pytest
import torch

from k1_course.coverage_spawns import COURSES, MIN_COMPLETED
from k1_course.navigation_env import NavigationCfg, NavigationEnv


@pytest.fixture(scope="module")
def env():
  env = NavigationEnv(NavigationCfg(stage="full", spawn_mode="coverage", partial_goals=True,
                                    num_envs=4, reward_mode="section_v1"))
  yield env
  env.close()


def test_each_course_and_cell_is_covered_with_fresh_positions(env):
  pool = env.coverage
  pool.reseed(149)
  count = max(map(len, pool.by_course.values()))
  draws = [pool._training_pose() for _ in range(4 * count)]
  assert Counter(pool.cells[i][1].course for i, _, _ in draws) == dict.fromkeys(COURSES, count)
  assert {i for i, _, _ in draws} == set(range(len(pool.cells)))
  assert len({pose for _, _, pose in draws}) >= .98 * len(draws)
  reserved = {pose for _, pose in pool.evaluation}
  assert not reserved.intersection(pose for _, _, pose in draws)
  assert Counter(pool.cells[i][1].course for i in pool.evaluation_cells) == dict.fromkeys(COURSES, 25)


def test_coverage_worlds_are_independent_and_seed_is_repeatable(env):
  before = env.reset(seed=42)["policy"].clone()
  pose = env.env.sim.data.qpos.clone()
  columns = env.spawns.region.clone()
  env.reset(env_ids=torch.tensor([1]), spawn_case=2)
  torch.testing.assert_close(env.env.sim.data.qpos[[0, 2, 3]], pose[[0, 2, 3]], atol=0, rtol=0)
  assert env.coverage.held_out.tolist() == [False, True, False, False]
  after = env.reset(seed=42)["policy"]
  torch.testing.assert_close(env.env.sim.data.qpos.clone(), pose, atol=0, rtol=0)
  torch.testing.assert_close(env.spawns.region, columns, atol=0, rtol=0)
  torch.testing.assert_close(after, before, atol=0, rtol=0)


def test_transition_counts_use_old_cells_and_exclude_held_out_trials(env):
  env.reset(seed=76)
  env.reset(env_ids=torch.tensor([3]), spawn_case=1)
  pool = env.coverage
  cells = pool.cell.clone()
  held_out = pool.held_out.clone()
  env.episode_length_buf[:] = env.spawns.budget[env.spawns.region] - 1
  before = pool.counts.clone()
  _, reward, done, info = env.step(torch.zeros(4, 3))
  assert reward.isfinite().all() and done.tolist() == [1, 1, 1, 1]
  torch.testing.assert_close(cells, info["spawn_cell"])
  expected = torch.bincount(cells[~held_out], minlength=len(pool.cells))
  torch.testing.assert_close(pool.counts[3] - before[3], expected)
  torch.testing.assert_close(pool.counts[1] - before[1], expected)
  assert pool.counts[4].sum() > before[4].sum()


def test_adaptive_sampling_uses_completed_trials_and_preserves_course_weights(env, monkeypatch):
  pool = env.coverage
  monkeypatch.setattr(pool, "adaptive", True)
  monkeypatch.setattr(pool, "counts", torch.zeros_like(pool.counts))
  hard = pool.by_course["rough"][0]
  sparse = pool.by_course["rough"][1]
  mastered = pool.by_course["rough"][2]
  pool.counts[1, [hard, sparse, mastered]] = torch.tensor([MIN_COMPLETED, MIN_COMPLETED-1, MIN_COMPLETED])
  pool.counts[2, mastered] = MIN_COMPLETED
  env.reset(seed=36)
  assert pool.hard_cells["rough"] == [hard]
  selected = [pool._training_pose()[0] for _ in range(80)]
  assert Counter(pool.cells[i][1].course for i in selected) == dict.fromkeys(COURSES, 20)
  assert selected.count(hard) >= 2


def test_mixed_curriculum_frontier_partial_reset_and_lap_input():
  from k1_course.navigation_policy import curriculum_observation

  cfg = NavigationCfg(stage="full", spawn_mode="coverage", partial_goals=True,
                      rollout_mix="zigzag-history", reward_mode="section_v1", num_envs=4)
  env = NavigationEnv(cfg)
  try:
    pool = env.coverage
    obs = env.get_observations()["policy"]
    expected = curriculum_observation(env.env, env.perception, env.course, "full",
                                      env.checkpoints, env.last_command)
    torch.testing.assert_close(obs, expected)
    old = pool.cell.clone()
    targets = pool.targets(env._ball_xy())[0].clone()
    assert Counter(pool.cells[i][1].task.stage == "zigzag" for i in old) == {True: 2, False: 2}
    assert all(pool.band[i.item()] == 0 for i in old)
    remaining = [0, 2, 3]
    env.episode_length_buf[1] = pool.budget[pool.region[1]] - 1
    _, _, done, info = env.step(torch.zeros(4, 3))
    assert done.tolist() == [0, 1, 0, 0]
    torch.testing.assert_close(pool.cell[remaining], old[remaining])
    torch.testing.assert_close(pool.targets(env._ball_xy())[0][remaining], targets[remaining])
    torch.testing.assert_close(info["spawn_cell"], old)
    assert pool.counts[3].sum().item() == 4

    # Exercise the rule with synthetic outcomes independent of real performance.
    case = next(i for i in pool.band if pool.cells[i][1].task.name == "fin_2" and pool.band[i] == 0)
    rows = torch.full((16,), case)
    complete = torch.ones(16, dtype=torch.bool)
    error = torch.zeros_like(complete)
    error[0] = True
    pool.observe_outcomes(rows, complete, ~error, error)
    assert pool.level["fin_2"] == 0
    pool.observe_outcomes(rows, complete, torch.arange(16) < 12, ~complete)
    assert pool.level["fin_2"] == 1
    selected = [pool._training_pose()[0] for _ in range(256)]
    fin_bands = {pool.band[i] for i in selected if pool.cells[i][1].task.name == "fin_2"}
    assert fin_bands == {0, 1}
    state = pool.curriculum_state()
    pool.level["fin_2"] = 0
    pool.restore_curriculum(state)
    assert pool.level["fin_2"] == 1
    assert all(pool.band[i] == 0 for i in selected if pool.cells[i][1].task.name != "fin_2")
  finally:
    env.close()


@pytest.fixture(scope="module")
def six():
  env = NavigationEnv(NavigationCfg(stage="full", spawn_mode="coverage", partial_goals=True,
                                    rollout_mix="six-task-transitions", num_envs=6))
  yield env
  env.close()


def test_six_task_strata_cycle_and_evaluation_exclusion(six):
  import json
  import math
  import numpy as np
  from k1_course.six_task_spawns import MANIFEST, TASKS, YAW_BANDS, spatial_group

  pool = six.six_tasks
  manifest = json.loads(MANIFEST.read_text())
  reserved = np.array([case["xyz_yaw"][:2] for suite in manifest["held_out"].values() for case in suite] +
                      [case["xyz_yaw"][:2] for suite in manifest["development"].values() for case in suite["cases"]])
  pool.reseed(310)
  for task in TASKS:
    groups = pool.strata[task]
    count = Counter()
    selected = defaultdict(set)
    poses = set()
    for _ in range(len(groups) * max(map(len, groups.values()))):
      (i, _, pose), band = pool._sample_task(task)
      cell = pool.cells[i][1]
      group = spatial_group(cell, six.course)
      count[group, band] += 1
      selected[group, band].add(i)
      poses.add(pose)
      x, y, _, yaw = pose
      c = six.course
      heading = {"flat": 0, "rough": 0, "corner": math.pi/2 if y > c.half_w or x > c.L-.35 else 0,
                 "stairs": math.pi/2, "zigzag": math.pi,
                 "soccer": math.atan2(c.ball_pos[1]-y, c.ball_pos[0]-x)}[task]
      lo, hi = tuple(YAW_BANDS.values())[band]
      assert lo <= yaw - heading <= hi
      assert np.linalg.norm(reserved - (x, y), axis=1).min() >= .01
    assert set(count) == set(groups) and len(set(count.values())) == 1
    assert all(selected[key] == set(cells) for key, cells in groups.items())
    assert len(poses) > .9 * sum(count.values())
  for pose in pool.safe_pose.values():
    assert np.linalg.norm(reserved - pose[:2], axis=1).min() >= .01


def test_six_task_partial_reset_outcomes_and_counts(six, monkeypatch):
  env = six
  pool = env.six_tasks
  obs = env.reset(seed=301)
  assert obs["spawn_task"].flatten().tolist() == list(range(6))
  cells, yaw = pool.cell.clone(), pool.start_yaw.clone()
  starts, steps = pool.counts[0].clone(), pool.counts[3].clone()
  real_step = env.env.step
  calls = 0

  def corrupt(joints):
    nonlocal calls
    result = real_step(joints)
    calls += 1
    if calls == 1:
      env.env.sim.data.qpos[4, 0] = float("nan")
    return result

  monkeypatch.setattr(env.env, "step", corrupt)
  # Flat reaches its local target, rough times out, stairs falls, zigzag has a numerical failure.
  flat = pool.region[0].item()
  monkeypatch.setattr(pool, "goals", pool.goals.clone())
  pool.goals[flat, 0] = env._position()[0, :2]
  env.episode_length_buf[1] = pool.budget[pool.region[1]] - 1
  robot = env.env.scene["robot"]
  pose = robot.data.root_link_pose_w[3:4].clone()
  pose[:, 2] -= .45
  robot.write_root_link_pose_to_sim(pose, env_ids=torch.tensor([3]))
  env.env.sim.forward()
  env.env.sim.sense()
  env._low_obs = env.env.observation_manager.compute()
  before = pool.yaw_counts[1].clone()
  obs, rewards, done, info = env.step(torch.zeros(6, 3))
  assert info["goal_reached"][0] and info["time_outs"][1] and info["fallen"][3] and info["numerical_failure"][4]
  assert done.tolist() == [1, 1, 0, 1, 1, 0] and rewards.isfinite().all()
  assert obs["spawn_task"].flatten().tolist() == list(range(6))
  torch.testing.assert_close(info["spawn_cell"], cells)
  torch.testing.assert_close(pool.counts[3] - steps, torch.bincount(cells, minlength=len(pool.cells)))
  assert (pool.counts[0] - starts).sum() == 4
  assert (pool.yaw_counts[1] - before)[cells, yaw].tolist() == [1] * 6
  assert pool.cell[[2, 5]].tolist() == cells[[2, 5]].tolist()


def test_six_task_start_control_balances_new_episodes(six, monkeypatch):
  from k1_course.six_task_spawns import TASKS
  pool = six.six_tasks
  monkeypatch.setattr(pool, "assignment", "six-task-starts")
  pool.reseed(145)
  labels = [pool.cells[pool._training_batch(torch.tensor([0]))[0][0]][1].task.stage for _ in range(36)]
  for offset in range(0, 36, 6):
    assert set(labels[offset:offset + 6]) == set(TASKS)
