"""Boundary replays for the training-only gates, independent of PPO exploration."""

from types import SimpleNamespace

import pytest
import torch

from k1_course.navigation_env import NavigationCfg, NavigationEnv


@pytest.fixture(scope="module")
def course_env():
  env = NavigationEnv(NavigationCfg(stage="full", num_envs=2, reward_mode="section_v1"))
  yield env
  env.close()


def xy(x, y):
  return torch.tensor([[x, y], [x, y]], dtype=torch.float32)


def test_ordered_fin_requires_gap_direction_and_tail_clearance(course_env, monkeypatch):
  env = course_env
  env.reset(seed=101)
  reward = env.section_rewards
  fin = env.course.fins()[1]
  before, after = xy(fin.x + .4, fin.gap_y), xy(fin.x - .4, fin.gap_y)
  on = torch.ones(2, dtype=torch.bool)
  off = ~on
  reward.reset(env._env_ids, before)
  assert reward.fin_index.tolist() == [1, 1]
  east_edge = torch.full((2,), fin.x)
  monkeypatch.setattr(reward, "_max_extent", lambda *_: east_edge)
  # Row 0 crossed in the blocked half. Row 1 touched a wall before crossing in the gap.
  wrong = after.clone()
  wrong[0, 1] = (fin.y0 + fin.y1) / 2
  start = before.clone()
  start[0, 1] = wrong[0, 1]
  assert not reward._fin(start, wrong, on, torch.tensor([False, True]))["fin_pass"].any()
  east_edge.fill_(fin.x - .3)
  terms = reward._fin(wrong, after, on, off)
  assert terms["fin_pass"].tolist() == [0., 5.] and not terms["fin_clean"].any()
  assert not reward._fin(after, before, on, off)["fin_pass"].any()  # eastward
  terms = reward._fin(before, after, on, off)
  assert terms["fin_clean"].tolist() == [1., 0.] and terms["fin_pass"].tolist() == [5., 0.]
  assert not reward._fin(after, after, on, off)["fin_pass"].any()
  reward.reset(torch.tensor([0]), before)
  assert reward.fin_index.tolist() == [1, 2]
  # A down/inactive row crossing the gate receives nothing.
  assert not reward._fin(before, after, torch.tensor([False, True]), off)["fin_pass"].any()
  reward.reset(torch.tensor([0]), after)
  assert reward.fin_index.tolist() == [2, 2]


def test_hurdle_foot_contact_landing_fall_and_reentry(course_env, monkeypatch):
  env = course_env
  env.reset(seed=101)
  reward = env.section_rewards
  y = env.course.low_hurdles[0]
  before = xy(0, y + .4)
  after = xy(0, y - .4)
  on = torch.ones(2, dtype=torch.bool)
  off = ~on
  # Check the compiled references on both feet, including the mapping from
  # generated terrain geometry names to the first low hurdle.
  model = env.env.sim.mj_model
  sensors = [model.sensor(i) for i in range(model.nsensor) if "low_hurdle_0" in model.sensor(i).name]
  assert len(sensors) == 4
  geoms = {s.refid.item() for s in sensors}
  assert len(geoms) == 1
  torch.testing.assert_close(env.env.sim.data.geom_xpos[:, geoms.pop(), 1] - env.env.scene.env_origins[:, 1],
                             torch.full((2,), y), atol=1e-5, rtol=0)
  hits = torch.zeros(2, 2)
  history = torch.zeros(2, 2, 4, 3)
  fake = SimpleNamespace(data=SimpleNamespace(found=hits, force_history=history))
  silent = SimpleNamespace(data=SimpleNamespace(found=hits, force_history=torch.zeros_like(history)))
  monkeypatch.setattr(reward, "hurdle_sensors", [fake, silent, silent])
  monkeypatch.setattr(reward, "feet_ground", SimpleNamespace(data=SimpleNamespace(found=torch.ones(2, 2))))
  edge = torch.full((2,), y)
  monkeypatch.setattr(reward, "_max_extent", lambda *_: edge)
  reward.reset(env._env_ids, before)
  history[1, 0, 1, 0] = 1.  # contact between two 50 Hz samples
  tr = reward._hurdles(before, after, on, off)
  assert tr["hurdle_contact"].tolist() == [0., -1.]
  assert not reward._hurdles(after, after, on, off)["hurdle_contact"].any()
  history.zero_()
  for _ in range(12):
    assert not reward._hurdles(after, after, on, off)["hurdle_pass"].any()  # trailing foot on the bar
  edge.fill_(y - .25)
  for _ in range(12):
    assert not reward._hurdles(after, after, on, off)["hurdle_pass"].any()  # standing still
  moved = after.clone()
  moved[:, 1] -= .02
  # An ineligible (fallen) row cannot finish on the last landing step.
  tr = reward._hurdles(after, moved, on, torch.tensor([False, True]))
  assert tr["hurdle_pass"].tolist() == [1., 0.] and tr["hurdle_clean"].tolist() == [2., 0.]
  assert not reward._hurdles(moved, before, on, off)["hurdle_pass"].any()
  reward._hurdles(before, after, on, off)
  for _ in range(10):
    reward._hurdles(after, after, on, off)
  tr = reward._hurdles(after, moved, on, off)
  assert tr["hurdle_pass"].tolist() == [0., 1.] and not tr["hurdle_clean"].any()
  env.reset(env_ids=torch.tensor([1]))
  assert reward.hurdle_index.tolist() == [1, 0]
  assert not reward.hurdle_hit.any()


def test_rough_only_pays_new_safe_forward_distance(course_env, monkeypatch):
  env = course_env
  env.reset(seed=101)
  reward = env.section_rewards
  c = env.course
  angles = torch.tensor([0., torch.pi / 2])
  gravity = torch.tensor([[0., 0., -1.], [0., 0., -1.]])
  spin = torch.zeros(2, 3)
  monkeypatch.setattr(env, "_robot", SimpleNamespace(heading_w=angles, projected_gravity_b=gravity,
                                                      root_link_ang_vel_b=spin))
  on = torch.ones(2, dtype=torch.bool)
  off = ~on
  start = xy(c.rough_x0, 0)
  reward.reset(env._env_ids, start)
  def advance(delta, offset=0.):
    pos = xy(c.rough_x0 + delta, offset)
    return reward.step(start, pos, on, off, off, off)["rough_recovery"]
  torch.testing.assert_close(advance(.2), torch.tensor([.2, 0.]))
  assert not advance(.05).any() and not advance(.2).any()
  angles.zero_()
  spin[0, 1] = 2.
  gravity[1, 2] = -.8
  assert not advance(.3).any()
  spin.zero_()
  gravity[:, 2] = -1.
  assert not advance(.4, c.half_w - .1).any()
  torch.testing.assert_close(advance(.5), torch.full((2,), .1))
  env.checkpoints.fill_(3)
  assert not advance(.6).any()


def test_fall_ending_landing_resets_only_fallen_row(course_env):
  env = course_env
  env.reset(seed=102)
  reward = env.section_rewards
  env.checkpoints.fill_(3)
  reward.hurdle_crossed[:] = True
  reward.landed_steps[:] = 9
  robot = env.env.scene["robot"]
  row = torch.tensor([0])
  pose = robot.data.root_link_pose_w[row].clone()
  pose[0, 1] = env.env.scene.env_origins[0, 1] + env.course.low_hurdles[0] - .5
  pose[0, 2] = env.env.scene.env_origins[0, 2] + .27
  robot.write_root_link_pose_to_sim(pose, env_ids=row)
  env.env.sim.forward()
  env.env.sim.sense()
  env._low_obs = env.env.observation_manager.compute()
  _, rewards, done, info = env.step(torch.zeros(2, 3))
  assert done.tolist() == [1, 0] and info["fallen"].tolist() == [True, False]
  assert not info["reward_terms"]["hurdle_pass"].any() and rewards.isfinite().all()
  assert env.episode_length_buf.tolist() == [0, 1] and reward.hurdle_index.tolist() == [0, 0]


@pytest.mark.parametrize("stage", ["stairs", "soccer"])
def test_stairs_and_soccer_keep_the_baseline_transition(stage):
  def transition(cfg):
    env = NavigationEnv(cfg)
    try:
      env.reset(seed=103)
      obs, total, done, info = env.step(torch.tensor([[.6, 0., .1]]))
      return obs["policy"].clone(), total.clone(), done.clone(), info["reward_terms"]
    finally:
      env.close()
  base = transition(NavigationCfg(stage=stage))
  shaped = transition(NavigationCfg(stage=stage, reward_mode="section_v1"))
  assert base[3].keys() == shaped[3].keys()
  for a, b in zip((*base[:3], *base[3].values()), (*shaped[:3], *shaped[3].values()), strict=True):
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("stage", ["stairs", "full"])
def test_stairs_heading_rewards_progress_once_and_stops_at_exit(stage, course_env, monkeypatch):
  from dataclasses import replace

  env = course_env
  env.reset(seed=102)
  reward = env.section_rewards
  c = env.course
  monkeypatch.setattr(env, "cfg", replace(env.cfg, stairs_heading_reward=True))
  monkeypatch.setattr(reward, "stage", stage)
  env.checkpoints.fill_(1)
  angles = torch.tensor([torch.pi / 2, 0.])
  monkeypatch.setattr(env, "_robot", SimpleNamespace(
    heading_w=angles, projected_gravity_b=torch.tensor([[0., 0., -1.], [0., 0., -1.]]),
    root_link_ang_vel_b=torch.zeros(2, 3),
  ))
  on = torch.ones(2, dtype=torch.bool)
  off = ~on
  start = xy(c.L, c.stairs_y0 - .15)
  reward.reset(env._env_ids, start)

  def step(old, pos, contact=off):
    return reward.step(old, pos, on, off, contact, off)["stairs_heading"]

  first = start + torch.tensor([0., .10])
  torch.testing.assert_close(step(start, first), torch.tensor([.10, 0.]))
  angles.fill_(torch.pi / 2)
  assert not step(first, first).any()
  assert not step(first, start).any()
  assert not step(start, first).any()
  second = first + torch.tensor([0., .10])
  torch.testing.assert_close(step(first, second, torch.tensor([True, False])),
                             torch.tensor([0., .10]))
  assert not step(second, second).any()

  before_exit = xy(c.L, c.stairs_y1 - .05)
  past_exit = xy(c.L, c.stairs_y1 + .05)
  torch.testing.assert_close(step(before_exit, past_exit), torch.full((2,), .05))
  assert not step(past_exit, past_exit + torch.tensor([0., .10])).any()
  reward.reset(env._env_ids, start)
  env.checkpoints.fill_(2)
  assert bool(step(start, first).any()) == (stage == "stairs")


def test_hurdle_alignment_and_finish_progress(monkeypatch):
  import math

  env = NavigationEnv(NavigationCfg(stage="full", num_envs=2, reward_mode="course_v2",
                                    hurdle_alignment_reward=True))
  try:
    rewards = env.section_rewards
    yaw = torch.full((2,), 0.)
    monkeypatch.setattr(env, "_robot", SimpleNamespace(heading_w=yaw))
    start = xy(.25, env.course.low_hurdles[0] + .7)
    env.checkpoints[:] = torch.tensor([3, 2])
    rewards.reset(env._env_ids, start)
    on = torch.ones(2, dtype=torch.bool)
    off = ~on
    assert all(v.eq(0).all() for v in rewards._hurdle_alignment(start, start, on, off).values())
    yaw.fill_(-math.pi / 2)
    moved = start - torch.tensor([.15, .10])
    result = rewards._hurdle_alignment(start, moved, on, off)
    for name in ("hurdle_center", "hurdle_heading", "hurdle_advance"):
      assert result[name][0] > 0 and result[name][1] == 0
    assert rewards._hurdle_alignment(moved, start, on, off)["hurdle_center"][0] < 0
    assert rewards._hurdle_alignment(start, moved, on, off)["hurdle_advance"].eq(0).all()
    env.checkpoints[0] = 4
    near_finish = xy(0., env.course.lap_end_y + .2)
    rewards.reset(env._env_ids, near_finish)
    result = rewards._hurdle_alignment(near_finish, near_finish - torch.tensor([0., .1]), on, off)
    assert result["finish_advance"].tolist() == pytest.approx([.1, 0.])
    assert result["hurdle_advance"].eq(0).all()
  finally:
    env.close()
