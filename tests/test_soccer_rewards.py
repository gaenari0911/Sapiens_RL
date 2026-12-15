"""Soccer shaping, scoring boundaries, and shared six-task PPO rewards."""

import math
from types import SimpleNamespace

import pytest
import torch

from k1_course.course_cfg import CourseCfg
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.soccer_rewards import SoccerRewards


def test_alignment_order_and_no_repeat_credit():
  c = CourseCfg()
  ball = torch.tensor(c.ball_pos[:2]).repeat(2, 1)
  pos = torch.zeros(2, 3)
  pos[:, :2] = ball + torch.tensor((.8, -.4))
  yaw = torch.full((2,), math.pi)
  ids = torch.arange(2)
  env = SimpleNamespace(course=c, stage="soccer", last_command=pos, _env_ids=ids,
                        num_envs=2, checkpoints=ids*0, _position=lambda: pos,
                        _ball_xy=lambda: ball, _robot=SimpleNamespace(heading_w=yaw))
  r = SoccerRewards(env)
  r.reset(ids)
  yes = torch.ones(2, dtype=torch.bool)
  no = ~yes

  def step(contact=no):
    return r.step(pos, yes, no, contact, no)

  # Both robots face the ball, but only row zero stands on the pushing side.
  pos[:, :2] = ball
  pos[:, 1] += torch.tensor([-.38, .38])
  yaw[:] = torch.tensor([math.pi/2, -math.pi/2])
  assert step()["soccer_ready"].tolist() == [1, 0]
  yaw[0] = -math.pi/2
  step()
  yaw[0] = math.pi/2
  repeated = step()
  assert all(v.eq(0).all() for v in repeated.values())
  r.reset(ids[1:])
  pos[1, 1] -= .76
  yaw[1] = math.pi/2
  assert step(contact=yes)["soccer_ready"].eq(0).all()
  assert all(v.eq(0).all() for v in step().values())

  ball[0, 1] += .1
  ball[1] += torch.tensor((.2, .1))
  assert step()["soccer_push"].tolist() == pytest.approx([.3, 0], abs=2e-5)
  ball[:, 1] -= .05
  step()
  ball[:, 1] += .05
  assert step()["soccer_push"].eq(0).all()


def test_combined_reward_matches_control_outside_soccer_and_pays_one_goal():
  # Exercise both existing reward layers with identical seeds and real batched physics.
  cfg = dict(stage="full", num_envs=6, spawn_mode="coverage", rollout_mix="six-task-transitions",
             partial_goals=True, seed=85)
  actions = torch.full((6, 3), .35)
  samples = []
  for option in (False, True):
    env = NavigationEnv(NavigationCfg(**cfg, reward_mode=None if option else "section_v1",
                                      soccer_commit_reward=option))
    try:
      obs, reward, done, info = env.step(actions)
      torch.testing.assert_close(reward, sum(info["reward_terms"].values()))
      samples.append((obs["policy"].clone(), reward.clone(), done.clone(), info["reward_terms"]))
      if option:
        assert env.cfg.reward_mode == "course_v2"
        r = env.soccer_rewards
        assert r.enabled.tolist() == [False]*5 + [True]
        ball = env.env.scene["ball"]
        ids = env._env_ids[5:]
        pose = ball.data.root_link_pose_w[ids].clone()
        pose[:, :2] = env.env.scene.env_origins[ids, :2] + pose.new_tensor(
          [env.course.goal_centre_x, env.course.top_y1 + env.course.ball_radius + .03])
        ball.write_root_link_pose_to_sim(pose, env_ids=ids)
        env.env.sim.forward()
        _, score, done, info = env.step(actions)
        terms = info["reward_terms"]
        assert done.tolist() == [0]*5 + [1]
        assert info["goal_reached"][5] and info["checkpoints"][5] == 3
        assert terms["soccer_score"].tolist() == [0]*5 + [8]
        assert terms["goal"][5] == terms["checkpoint"][5] == terms["progress"][5] == 0
        torch.testing.assert_close(score, sum(terms.values()))
        assert env.step(actions)[3]["reward_terms"]["soccer_score"].eq(0).all()
    finally:
      env.close()
  (old_obs, old_reward, old_done, old_terms), (obs, reward, done, terms) = samples
  torch.testing.assert_close(old_obs, obs)
  torch.testing.assert_close(old_done, done)
  torch.testing.assert_close(old_reward[:5], reward[:5])
  for k, old in old_terms.items():
    torch.testing.assert_close(old[:5], terms[k][:5])
  assert all(v[:5].eq(0).all() for k, v in terms.items() if k.startswith("soccer_"))


@pytest.fixture
def commit_scene():
  course = CourseCfg()
  ids = torch.arange(2)
  ball = torch.tensor(course.ball_pos[:2]).repeat(2, 1)
  pos = torch.zeros(2, 3)
  pos[:, :2] = ball + torch.tensor([0., -.38])
  yaw = torch.full((2,), math.pi/2)
  env = SimpleNamespace(course=course, stage="soccer", last_command=pos, _env_ids=ids,
                        num_envs=2, checkpoints=ids*0, _position=lambda: pos,
                        _ball_xy=lambda: ball, _robot=SimpleNamespace(heading_w=yaw))
  reward = SoccerRewards(env, commit_reward=True)
  control = SoccerRewards(env)
  on = torch.ones(2, dtype=torch.bool)
  off = ~on

  def reset(rows):
    reward.reset(rows)
    control.reset(rows)

  def step(contact=off, goal=off):
    terms = reward.step(pos, on, off, contact, goal)
    base = control.step(pos, on, off, contact, goal)
    assert terms.keys() == base.keys() | {"soccer_commit"}
    for name, value in base.items():
      torch.testing.assert_close(terms[name], value, rtol=0, atol=0)
    return terms

  reset(ids)
  return reset, pos, ball, yaw, step


def test_commit_pays_actual_aligned_forward_distance_once(commit_scene):
  _, pos, _, yaw, step = commit_scene
  assert step()["soccer_commit"].eq(0).all()
  pos[:, 1] += .08
  terms = step(contact=torch.tensor([False, True]))
  assert terms["soccer_commit"].tolist() == pytest.approx([.24, 0.], abs=1e-5)
  assert terms["soccer_ready"].eq(0).all()  # Starts aligned, no new-ready bonus.
  assert step()["soccer_commit"].eq(0).all()
  yaw.fill_(0.)
  pos[:, 1] += .04
  assert step()["soccer_commit"].eq(0).all()
  yaw.fill_(math.pi/2)
  assert step()["soccer_commit"].eq(0).all()
  pos[:, 1] -= .05
  assert step()["soccer_commit"].eq(0).all()
  pos[:, 1] += .05
  assert step()["soccer_commit"].eq(0).all()
  pos[:, 1] += .07  # Still pays below the 0.20 m initial ready distance.
  assert step()["soccer_commit"].tolist() == pytest.approx([.21, .21], abs=1e-5)
  pos[:, 1] += .10
  assert step()["soccer_commit"].tolist() == pytest.approx([.12, .12], abs=1e-5)
  assert step()["soccer_commit"].eq(0).all()


def test_commit_hands_off_to_ball_motion_and_resets_only_selected_row(commit_scene):
  reset, pos, ball, yaw, step = commit_scene
  pos[1, 1] -= .25  # Row 1 begins outside the initial alignment window.
  reset(torch.tensor([1]))
  pos[:, 1] += .05
  assert step()["soccer_commit"].tolist() == pytest.approx([.15, 0.], abs=1e-5)
  ball[0, 1] += .03
  pos[0, 1] += .05
  pos[1, 1] += .20  # Row 1 reaches the ready window during the episode.
  terms = step()
  assert terms["soccer_commit"].eq(0).all()
  assert terms["soccer_push"].tolist() == pytest.approx([.09, 0.], abs=1e-5)
  ball[0, 1] -= .03
  pos[:, 1] += .06
  assert step()["soccer_commit"].tolist() == pytest.approx([0., .18], abs=1e-5)
  pos[1, 1] += .04
  assert step(goal=torch.tensor([False, True]))["soccer_commit"].eq(0).all()
  pos[0, :2] = ball[0] + torch.tensor([0., -.38])
  yaw[0] = math.pi/2
  reset(torch.tensor([0]))
  pos[:, 1] += .05
  assert step()["soccer_commit"].tolist() == pytest.approx([.15, 0.], abs=1e-5)


def test_wall_aware_alignment_and_recovery(monkeypatch):
  env = NavigationEnv(NavigationCfg(stage="soccer", num_envs=2, reward_mode="course_v2",
                                    soccer_recovery_reward=True))
  try:
    reward = env.soccer_rewards
    ball = env._ball_xy()
    pos = env._position()
    yaw = torch.full((2,), math.pi / 2)
    monkeypatch.setattr(env, "_robot", SimpleNamespace(heading_w=yaw))
    monkeypatch.setattr(env, "_ball_xy", lambda: ball)
    monkeypatch.setattr(env, "_position", lambda: pos)
    hits = torch.zeros(2, 2)
    sensor = SimpleNamespace(data=SimpleNamespace(found=hits, force_history=torch.zeros(2, 2, 4, 3)))
    monkeypatch.setattr(reward, "sensor", sensor)

    target, axis, valid = reward.setup(ball)
    assert valid.all()
    assert ((ball - target) * axis).sum(1).ge(.50).all()
    squeezed = ball.clone()
    squeezed[:, 1] = env.course.top_y0 + .4
    assert not reward.setup(squeezed)[2].any()

    pos[:, :2] = target
    reward.reset(env._env_ids)
    env.last_command[:, 0] = .25
    on = torch.ones(2, dtype=torch.bool)
    off = ~on

    def step(goal=off):
      return reward.step(pos, on, off, off, goal)

    assert step()["soccer_commit"].eq(0).all()
    pos[:, 1] += .05
    hits[1, 0] = 1
    assert step()["soccer_commit"].tolist() == pytest.approx([.05, 0.], abs=1e-5)
    hits.zero_()
    ball[0, 0] += .3  # Ball escapes laterally.
    terms = step()
    assert terms["soccer_push"][0] == terms["soccer_commit"][0] == 0
    assert not reward.pushing[0]
    assert step()["soccer_approach"].eq(0).all()  # A moved target alone earns nothing.

    target, axis, valid = reward.setup(ball)
    assert valid[0]
    pos[0, :2] = target[0]
    yaw[0] = torch.atan2(axis[0, 1], axis[0, 0])
    assert step()["soccer_approach"][0] > 0.
    assert reward.pushing[0]
    pos[0, :2] += .06 * axis[0]
    assert step()["soccer_commit"][0].item() == pytest.approx(.06, abs=1e-5)
    ball[0] += .05 * axis[0]
    terms = step()
    assert terms["soccer_push"][0] > 0 and terms["soccer_commit"][0] == 0
    assert step(goal=torch.tensor([True, False]))["soccer_score"].tolist() == [8., 0.]
    assert step()["soccer_score"].eq(0).all()
  finally:
    env.close()
