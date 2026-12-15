"""Stage starts, task targets and body-relative perception shared with deployment."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from .course_cfg import CourseCfg
from .terrain import WALL_BODY

STAGES = ("flat", "corner", "zigzag", "stairs", "hurdles", "soccer", "full")
SECTION_PHASE = {"flat": 0, "corner": 1, "stairs": 1, "zigzag": 2, "soccer": 2, "hurdles": 3}
CURRICULUM_CONTRACT = "k1.curriculum.v1"
# 15 point-goal values, 5 ranges, 4 ground samples, ball xy, goal xy, CP count / 4.
CURRICULUM_DIM = 29


@dataclass(frozen=True)
class Section:
  start: tuple[float, float, float]  # x, y, yaw
  target: tuple[float, float]
  steps: int


def section(c: CourseCfg, stage: str) -> Section:
  bx, by, _ = c.ball_pos
  return {
    "flat": Section((0, 0, 0), (1.15, 0), 70),
    "corner": Section((c.L - 0.85, 0, 0), (c.L, c.stairs_y0 - 0.3), 150),
    "zigzag": Section((c.L, c.L, math.pi), (bx + 0.55, by), 600),
    "stairs": Section((c.L, c.stairs_y0 - 0.65, math.pi / 2), (c.L, c.cp2_y + 0.2), 400),
    "hurdles": Section((0, max(c.low_hurdles or c.low_hurdle_positions) + 0.7, -math.pi / 2),
                       (0, c.cp4_y - 0.2), 400),
    "soccer": Section((bx, by - 0.65, math.pi / 2), (c.goal_centre_x, c.top_y1), 300),
    "full": Section((0, 0, 0), (c.cp1_x + 0.2, 0), 6000),
  }[stage]


def collision_groups(model):
  static = model.body_weldid[model.geom_bodyid] == 0
  solid = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
  walls = np.array([WALL_BODY in (model.geom(i).name or "") for i in range(model.ngeom)])
  # Group 1 includes the walkable surfaces and hurdles. Group 2 is walls.
  return np.where(static & solid, np.where(walls, 2, 1), 0).astype(np.int32)


class CoursePerception:
  """CPU raycasts against an isolated copy of the compiled static collision scene."""

  angles = np.deg2rad([-90, -45, 0, 45, 90])
  offsets = np.array([0.15, 0.30, 0.50, 0.75])
  down = np.array([0., 0., -1.])

  def __init__(self, env):
    self.model = copy.copy(env.sim.mj_model)
    m = self.model
    m.geom_group[:] = collision_groups(m)
    self.obstacles = np.array([0, 1, 1, 0, 0, 0], dtype=np.uint8)
    self.ground = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    self.data = mujoco.MjData(m)
    mujoco.mj_forward(m, self.data)

  def ray(self, start, direction, groups):
    return mujoco.mj_ray(self.model, self.data, start, direction, groups, True, -1, None)

  def scan(self, world_pos, heading):
    readings = []
    for p, yaw in zip(world_pos.detach().cpu().numpy(), heading.detach().cpu().numpy(), strict=True):
      angles = yaw + self.angles
      directions = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))
      row = []
      for direction in directions:
        d = self.ray(p, direction, self.obstacles)
        row.append(min(d, 3.) if d >= 0 else 3.)
      # Cast above the maximum tread and report heights relative to the surface under the base.
      start = p.astype(float)
      start[2] += 1.5
      under = self.ray(start, self.down, self.ground)
      for offset in self.offsets:
        d = self.ray(start + offset * directions[2], self.down, self.ground)
        row.append(float(np.clip(under - d, -1, 1)) if under >= 0 and d >= 0 else -1.)
      readings.append(row)
    return world_pos.new_tensor(readings)


def task_target(c, stage, cp, ball):
  """Return current target and mask for soccer features, in course coordinates."""
  target = ball.new_tensor(section(c, stage).target).expand_as(ball)
  soccer = torch.full_like(cp, stage == "soccer", dtype=torch.bool)
  if stage == "full":
    targets = ball.new_tensor([(c.cp1_x + 0.2, 0), (c.L, c.cp2_y + 0.2),
                               (0, 0), (0, c.cp4_y - 0.2), (0, c.lap_end_y - 0.2)])
    target = targets[cp]
    soccer = cp == 2
  return torch.where(soccer[:, None], ball, target), soccer


def local_xy(delta, yaw):
  dx, dy = delta.unbind(1)
  return torch.stack((yaw.cos() * dx + yaw.sin() * dy, yaw.cos() * dy - yaw.sin() * dx), dim=1)
