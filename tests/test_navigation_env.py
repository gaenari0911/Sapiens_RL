"""CPU transition checks with the shipped-format frozen K1 locomotion actor."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from k1_course.controller import CourseController
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.navigation_policy import NavigationDriver
from k1_course.policy import DEFAULT_ONNX
from k1_course.referee import Referee


@pytest.fixture(scope="module")
def navigation():
  if not DEFAULT_ONNX.is_file():
    pytest.skip(f"locomotion policy required: {DEFAULT_ONNX}")
  env = NavigationEnv()
  yield env
  env.close()


def _reset_pose(env, **pose):
  term = env.env.event_manager.get_term_cfg("reset_base")
  term.params["pose_range"] = {key: (value, value) for key, value in pose.items()}
  return env.reset(seed=0)


def test_approach_goal_and_stop(navigation, monkeypatch):
  env = navigation
  actor_inputs = []
  policy = env._policy

  def record(obs):
    actor_inputs.append(obs["actor"][:, 6:11].clone())
    return policy(obs)

  monkeypatch.setattr(env, "_policy", record)
  reset_obs = _reset_pose(env, x=0.0, y=0.0)
  assert env.step_dt == pytest.approx(0.1)
  assert reset_obs["policy"].shape == (1, 15)
  torch.testing.assert_close(reset_obs["policy"][0, :3], torch.tensor([1.5, 0.0, 1.5]))

  _, _, done, info = env.step(torch.tensor([[2.0, 0.0, 0.0]]))
  assert not done.item() and info["locomotion_steps"].item() == 5
  assert len(actor_inputs) == 5
  torch.testing.assert_close(actor_inputs[0][0], torch.tensor([0.65, 0, 0, 0, 1.0]))
  for obs in actor_inputs:
    torch.testing.assert_close(obs[0, :3], torch.tensor([0.65, 0.0, 0.0]))

  actor_inputs.clear()
  _, _, done, _ = env.step(torch.zeros(1, 3))
  assert not done.item()
  torch.testing.assert_close(actor_inputs[0], torch.zeros(1, 5))
  torch.testing.assert_close(reset_obs["policy"][0, :3], torch.tensor([1.5, 0.0, 1.5]))

  _reset_pose(env)
  _, _, done, info = env.step(torch.zeros(1, 3))
  assert not done.item() and info["reward_terms"]["time"].item() < 0
  assert abs(info["reward_terms"]["progress"].item()) < 0.05

  progress = 0.0
  for _ in range(35):
    obs, reward, done, info = env.step(torch.tensor([[1.0, 0.0, 0.0]]))
    progress += info["reward_terms"]["progress"].item()
    if done.item():
      break
  terminal = info["terminal_observation"]["policy"][0]
  assert done.item() and info["goal_reached"].item() and not info["time_outs"].item()
  assert reward.item() > 1.0 and progress > 1.25
  assert terminal[2] <= env.cfg.goal_radius
  assert obs["policy"][0, 2] == pytest.approx(1.5)


def test_training_and_evaluation_can_use_the_same_actor_input(navigation, monkeypatch):
  env = navigation
  _reset_pose(env)
  actor_inputs = []
  policy = env._policy

  def record(obs):
    actor_inputs.append(obs["actor"].clone())
    return policy(obs)

  monkeypatch.setattr(env, "_policy", record)
  driver = SimpleNamespace(command=lambda state: (0.65, 0.0, 0.0))
  referee = Referee(env.env, env.course, verbose=False)
  controller = CourseController(env.env, record, referee, [driver], sync_gait_phase=True)
  controller({"actor": env._low_obs["actor"].clone()})
  env.step(torch.tensor([[1.0, 0.0, 0.0]]))
  torch.testing.assert_close(actor_inputs[0], actor_inputs[1], rtol=0, atol=0)


def test_wall_contact_and_fall(navigation):
  env = navigation
  _reset_pose(env, x=1.1, y=0.50, yaw=math.pi / 2)
  _, _, _, info = env.step(torch.tensor([[1.0, 0.0, 0.0]]))
  assert info["wall_contact_starts"].item() >= 1
  assert info["reward_terms"]["wall_contact"].item() == -0.5 * info["wall_contact_starts"].item()

  _reset_pose(env, x=0.4, z=-0.47)
  obs, reward, done, info = env.step(torch.zeros(1, 3))
  assert done.item() and info["fallen"].item() and not info["time_outs"].item()
  assert info["locomotion_steps"].item() == 1
  assert info["reward_terms"]["fall"].item() == -1.0 and reward.item() < 0
  assert obs["policy"][0, 2] == pytest.approx(1.1)


def test_timeout_and_early_fall_reset_only_the_finished_environment(monkeypatch):
  if not DEFAULT_ONNX.is_file():
    pytest.skip(f"locomotion policy required: {DEFAULT_ONNX}")
  env = NavigationEnv(NavigationCfg(num_envs=2, max_episode_length=3))
  try:
    actions = torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.0, 0.0]])
    env.step(actions)
    env.episode_length_buf[0] = 2
    original_reset = env.env.reset
    before_reset = {}

    def record_reset(**kwargs):
      before_reset["ids"] = kwargs["env_ids"].tolist()
      before_reset["pose"] = env.env.scene["robot"].data.root_link_pose_w[1].clone()
      before_reset["command"] = env.last_command[1].clone()
      before_reset["observation"] = env.get_observations()["policy"][1].clone()
      return original_reset(**kwargs)

    monkeypatch.setattr(env.env, "reset", record_reset)
    obs, _, done, info = env.step(actions)
    assert done.tolist() == [1, 0] and info["time_outs"].tolist() == [True, False]
    assert info["locomotion_steps"].tolist() == [5, 5]
    assert not info["goal_reached"].any() and not info["fallen"].any()
    assert env.episode_length_buf.tolist() == [0, 2]
    assert env.env.episode_length_buf.tolist() == [0, 10]
    assert before_reset["ids"] == [0]
    torch.testing.assert_close(env.env.scene["robot"].data.root_link_pose_w[1], before_reset["pose"])
    torch.testing.assert_close(env.last_command[1], before_reset["command"])
    torch.testing.assert_close(obs["policy"][1], before_reset["observation"])
    torch.testing.assert_close(env.last_command[0], torch.zeros(3))
    torch.testing.assert_close(env.env.action_manager.action[0], torch.zeros(23))
    terminal = info["terminal_observation"]["policy"][0]
    assert terminal[2] < obs["policy"][0, 2]
    assert terminal[-3].item() == pytest.approx(0.65)

    robot = env.env.scene["robot"]
    pose = robot.data.root_link_pose_w[:1].clone()
    pose[:, 2] = env.env.scene.env_origins[:1, 2] + 0.28
    robot.write_root_link_pose_to_sim(pose, env_ids=torch.tensor([0]))
    env.env.sim.forward()
    env.env.sim.sense()
    env._low_obs = env.env.observation_manager.compute()
    env.episode_length_buf[1] = 0
    _, _, done, info = env.step(actions)
    assert done.tolist() == [1, 0] and info["fallen"].tolist() == [True, False]
    assert info["locomotion_steps"].tolist() == [1, 5]
    assert not info["time_outs"].any() and before_reset["ids"] == [0]
    assert env.env.episode_length_buf.tolist() == [0, 15]
    torch.testing.assert_close(info["reward_terms"]["time"], torch.tensor([-0.0002, -0.001]))
  finally:
    env.close()


def test_rsl_rl_timeout_bootstraps_from_pre_action_value():
  obs_after_reset = TensorDict({"policy": torch.tensor([[20.0], [30.0]])}, batch_size=[2])
  stored_rewards = []
  storage = SimpleNamespace(add_transition=lambda transition: stored_rewards.append(transition.rewards.clone()))
  ppo = SimpleNamespace(
    actor=Mock(), critic=Mock(), rnd=None, storage=storage, gamma=0.9, device="cpu",
    transition=SimpleNamespace(values=torch.tensor([[2.0], [3.0]]), clear=Mock()),
  )
  rewards = torch.tensor([1.0, 1.0])
  PPO.process_env_step(ppo, obs_after_reset, rewards, torch.tensor([1, 1]),
                       {"time_outs": torch.tensor([True, False])})
  torch.testing.assert_close(stored_rewards[0], torch.tensor([2.8, 1.0]))
  torch.testing.assert_close(rewards, torch.ones(2))
  ppo.critic.assert_not_called()


def test_navigation_driver_holds_command_and_clears_history_on_respawn():
  robot = SimpleNamespace(root_link_pos_w=torch.tensor([[0.0, 0.0, 0.8]]),
                          heading_w=torch.zeros(1), root_link_lin_vel_b=torch.zeros(1, 3),
                          root_link_ang_vel_b=torch.zeros(1, 3), projected_gravity_b=torch.tensor([[0., 0., -1.]]))
  scene = MagicMock(env_origins=torch.zeros(1, 3))
  scene.__getitem__.return_value = SimpleNamespace(data=robot)
  env = SimpleNamespace(unwrapped=SimpleNamespace(scene=scene))
  policy = Mock(goal=torch.tensor([1.5, 0.0]), return_value=torch.tensor([[0.5, 0.25, 0.0]]))
  driver = NavigationDriver(env, policy, env_id=0)
  for _ in range(5):
    assert driver.command(None) == (0.5, 0.25, 0.0)
  assert policy.call_count == 1
  torch.testing.assert_close(policy.call_args.args[0][0, -3:], torch.zeros(3))
  driver.command(None)
  assert policy.call_count == 2
  torch.testing.assert_close(policy.call_args.args[0][0, -3:], torch.tensor([0.5, 0.25, 0.0]))
  driver.on_respawn()
  driver.command(None)
  assert policy.call_count == 3
  torch.testing.assert_close(policy.call_args.args[0][0, -3:], torch.zeros(3))


def test_nonfinite_physics_resets_only_affected_world(monkeypatch):
  env = NavigationEnv(NavigationCfg(num_envs=2, max_episode_length=20))
  try:
    actions = torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.0, 0.0]])
    original_step = env.env.step
    calls = 0

    def corrupt_one_world(joints):
      nonlocal calls
      assert torch.isfinite(joints).all()
      result = original_step(joints)
      calls += 1
      if calls == 2:
        env.env.sim.data.qpos[0, 0] = float("nan")
      return result

    monkeypatch.setattr(env.env, "step", corrupt_one_world)
    before = env.get_observations()["policy"].clone()
    obs, rewards, done, info = env.step(actions)
    assert done.tolist() == [1, 0]
    assert info["numerical_failure"].tolist() == [True, False]
    assert info["locomotion_steps"].tolist() == [2, 5]
    assert not info["time_outs"].any() and not info["fallen"].any()
    assert env.episode_length_buf.tolist() == [0, 1]
    assert env.env.episode_length_buf.tolist() == [0, 5]
    assert info["reward_terms"]["numerical_failure"].tolist() == [-1.0, 0.0]
    assert obs["policy"].isfinite().all() and rewards.isfinite().all()
    torch.testing.assert_close(info["terminal_observation"]["policy"][0], before[0])
    _, _, done, info = env.step(actions)
    assert not done.any() and not info["numerical_failure"].any()
  finally:
    env.close()
