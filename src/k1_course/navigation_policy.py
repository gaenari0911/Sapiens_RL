"""Shared point-goal and course observations and upper-policy command scaling."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from .controller import CourseState
from .curriculum import CURRICULUM_CONTRACT, CURRICULUM_DIM, SECTION_PHASE, local_xy, task_target
from .policy import OnnxPolicy

OBSERVATION_DIM = 15
LOCOMOTION_STEPS = 5
COMMAND_LIMITS = (0.65, 0.25, 0.6)
ONNX_CONTRACT = "k1.point_goal.v1"


def point_goal_observation(robot, origins, goal, previous_command, rows=slice(None)) -> torch.Tensor:
  position = robot.root_link_pos_w[rows] - origins[rows]
  delta = goal - position[:, :2]
  dx, dy = delta.unbind(dim=1)
  yaw = robot.heading_w[rows]
  cos, sin = yaw.cos(), yaw.sin()
  local_goal = torch.stack((cos * dx + sin * dy, cos * dy - sin * dx), dim=1)
  return torch.cat((local_goal, delta.norm(dim=1, keepdim=True),
                    robot.root_link_lin_vel_b[rows], robot.root_link_ang_vel_b[rows],
                    robot.projected_gravity_b[rows], previous_command), dim=1)


def curriculum_observation(env, perception, course, stage, cp, previous, rows=slice(None), targets=None):
  origins = env.scene.env_origins
  robot = env.scene["robot"].data
  ball = (env.scene["ball"].data.root_link_pos_w[rows] - origins[rows])[:, :2]
  pos = robot.root_link_pos_w[rows]
  yaw = robot.heading_w[rows]
  xy = (pos - origins[rows])[:, :2]
  goal, soccer = task_target(course, stage, cp, ball) if targets is None else targets
  base = point_goal_observation(robot, origins, goal, previous, rows)
  mouth = ball.new_tensor((course.goal_centre_x, course.top_y1))
  soccer_xy = torch.cat((local_xy(ball - xy, yaw), local_xy(mouth - xy, yaw)), dim=1)
  # Isolated sections expose the same phase value they have during an official lap.
  phase = cp if stage == "full" else torch.full_like(cp, SECTION_PHASE[stage])
  return torch.cat((base, perception.scan(pos, yaw), soccer_xy * soccer[:, None],
                    phase[:, None] / 4), dim=1)


def velocity_command(actions: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
  bounded = actions.detach().clamp(-1.0, 1.0)
  bounded[:, 0].clamp_(min=0.0)
  return bounded * limits


class NavigationOnnxPolicy:
  def __init__(self, path: str | Path, device: str):
    self.actor = OnnxPolicy(path, device)
    session = self.actor.sess
    metadata = session.get_modelmeta().custom_metadata_map
    self.lap_observations = metadata.get("actor_goal") == "lap"
    self.contract = metadata.get("navigation_contract")
    dim = CURRICULUM_DIM if self.contract == CURRICULUM_CONTRACT else OBSERVATION_DIM
    if (self.contract not in (CURRICULUM_CONTRACT, ONNX_CONTRACT)
        or session.get_inputs()[0].shape[1:] != [dim]
        or session.get_outputs()[0].shape[1:] != [len(COMMAND_LIMITS)]):
      raise ValueError(f"{path} is not a compatible navigation ONNX")
    goal = json.loads(metadata["goal_xy"])
    if len(goal) != 2 or not all(math.isfinite(v) for v in goal):
      raise ValueError(f"{path} must contain a finite point goal")
    self.goal = torch.tensor(goal, dtype=torch.float32, device=device)
    max_forward = float(metadata.get("max_forward_speed", COMMAND_LIMITS[0]))
    if not 0. < max_forward <= 1.5:
      raise ValueError(f"{path} has an invalid max_forward_speed")
    self.limits = self.goal.new_tensor((max_forward, *COMMAND_LIMITS[1:]))

  def __call__(self, observation: torch.Tensor) -> torch.Tensor:
    return velocity_command(self.actor({"actor": observation}), self.limits)


class NavigationDriver:
  """Run the upper actor every five calls and hold its command between calls."""

  def __init__(self, env, policy: NavigationOnnxPolicy, env_id: int, course=None, perception=None):
    self.env = env.unwrapped
    self.policy = policy
    self.rows = slice(env_id, env_id + 1)
    self.robot = self.env.scene["robot"].data
    self.course, self.perception = course, perception
    self.previous_command = policy.goal.new_zeros((1, len(COMMAND_LIMITS)))
    self.reset()

  def reset(self) -> None:
    self.previous_command.zero_()
    self.held = (0.0, 0.0, 0.0)
    self.remaining = 0

  def on_respawn(self) -> None:
    self.reset()

  def command(self, state: CourseState) -> tuple[float, float, float]:
    if self.remaining == 0:
      if self.perception is None:
        obs = point_goal_observation(self.robot, self.env.scene.env_origins,
                                     self.policy.goal, self.previous_command, self.rows)
      else:
        cp = torch.tensor([state.checkpoints], device=self.previous_command.device)
        obs = curriculum_observation(self.env, self.perception, self.course, "full",
                                     cp, self.previous_command, self.rows)
      self.previous_command.copy_(self.policy(obs))
      vx, vy, wz = self.previous_command[0].tolist()
      self.held = (vx, vy, wz)
      self.remaining = LOCOMOTION_STEPS
    self.remaining -= 1
    return self.held
