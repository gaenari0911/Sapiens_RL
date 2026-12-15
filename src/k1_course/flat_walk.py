"""Collect reference walking or evaluate a lower policy on an obstacle-free corridor."""

from __future__ import annotations

from dataclasses import replace
import math

import torch
from mjlab.envs import ManagerBasedRlEnv
from tensordict import TensorDict

from .controller import LocomotionCommand
from .course_cfg import CourseCfg
from .env_cfg import make_course_env_cfg


class FlatWalkEnv:
  SPEED = .5
  DURATION = 5.

  def __init__(self, num_envs, seed, device):
    self.course = CourseCfg()
    course = replace(self.course, low_hurdle_height=0., high_hurdle_height=0.)
    cfg = make_course_env_cfg(course, num_envs=num_envs)
    cfg.seed = seed
    cfg.rewards.clear()
    cfg.terminations.clear()
    cfg.observations.pop("critic", None)
    reset = cfg.events["reset_base"].params
    reset["pose_range"] = {
      "x": (-.10, .10), "y": (4.7, 5.3),
      "yaw": (-math.pi / 2 - .12, -math.pi / 2 + .12),
    }
    reset["velocity_range"] = {}
    self.env = ManagerBasedRlEnv(cfg=cfg, device=device)
    self.robot = self.env.scene["robot"].data
    self.origins = self.env.scene.env_origins
    self.command = self.origins.new_tensor((self.SPEED, 0., 0.)).expand(num_envs, -1)
    self.set_command = LocomotionCommand(self.env, sync_gait_phase=True)
    self.start_y = self.command.new_zeros(num_envs)
    self.steps = math.ceil(self.DURATION / self.env.step_dt)
    self.num_envs = num_envs
    self.reset(seed=seed)

  def reset(self, *, seed=None, ids=None):
    self.low_obs, _ = self.env.reset(seed=seed, env_ids=ids)
    self.set_command.apply(self.low_obs, self.command)
    rows = slice(None) if ids is None else ids
    self.start_y[rows] = self.robot.root_link_pos_w[rows, 1]
    return self.observations()

  def observations(self):
    low = self.low_obs["actor"]
    root = self.robot.root_link_pos_w - self.origins
    heading = self.robot.heading_w + math.pi / 2
    # Same six channels as the hurdle Actor. Zero height and edge distances
    # denote the absence of a hurdle. Lane and heading retain their meaning.
    zero = torch.zeros_like(heading)
    context = torch.stack((zero, zero, zero, root[:, 0], heading.sin(), heading.cos()), dim=1)
    return TensorDict({"policy": torch.cat((low, context), dim=1)}, batch_size=[self.num_envs])

  def step(self, actions):
    self.low_obs, _, _, _, _ = self.env.step(actions)
    self.set_command.apply(self.low_obs, self.command)
    root = self.robot.root_link_pos_w - self.origins
    speed = -self.robot.root_link_lin_vel_w[:, 1]
    distance = self.start_y - self.robot.root_link_pos_w[:, 1]
    bad = ~(torch.isfinite(self.observations()["policy"]).all(1)
            & torch.isfinite(speed) & torch.isfinite(distance))
    fallen = (root[:, 2] < self.course.fall_height) | (-self.robot.projected_gravity_b[:, 2] < .65)
    outside = (root[:, 0].abs() >= self.course.half_w - .07) | (root[:, 1] < -3.5) | (root[:, 1] > 7.5)
    timeout = self.env.episode_length_buf >= self.steps
    done = fallen | outside | bad | timeout
    metrics = {
      "fallen": fallen & ~bad, "outside": outside & ~bad, "bad": bad,
      "finished": timeout & ~fallen & ~outside & ~bad, "speed": speed, "distance": distance,
    }
    ids = done.nonzero(as_tuple=True)[0]
    if ids.numel():
      self.reset(ids=ids)
    return self.observations(), done, metrics

  def close(self):
    self.env.close()
