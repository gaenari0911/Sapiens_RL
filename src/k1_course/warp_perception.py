"""Batched MuJoCo Warp implementation of the stage-four static course rays."""

import copy
from contextlib import nullcontext

import mujoco_warp as mjw
import torch
import warp as wp
from mujoco_warp._src.types import vec6

from .curriculum import CoursePerception, collision_groups


class WarpCoursePerception:
  def __init__(self, env):
    self.model = copy.copy(env.sim.wp_model)
    self.data = env.sim.wp_data
    device = self.data.geom_xpos.device
    self.model.geom_group = wp.array(collision_groups(env.sim.mj_model), dtype=int, device=device)
    self.bodyexclude = wp.full(5, -1, dtype=int, device=device)
    self.angles = torch.tensor(CoursePerception.angles, device=env.device, dtype=torch.float32)
    self.offsets = torch.tensor([0., *CoursePerception.offsets], device=env.device, dtype=torch.float32)
    self.obstacles = vec6(0, 1, 1, 0, 0, 0)
    self.ground = vec6(0, 1, 0, 0, 0, 0)

  def _rays(self, origins, directions, mask):
    shape = origins.shape[:2]
    device = origins.device
    distances = torch.empty(shape, device=device)
    ids = torch.empty(shape, dtype=torch.int32, device=device)
    normals = torch.empty((*shape, 3), device=device)
    origins = origins.contiguous()
    directions = directions.contiguous()
    mjw.rays(self.model, self.data, wp.from_torch(origins, dtype=wp.vec3),
             wp.from_torch(directions, dtype=wp.vec3), mask, True, self.bodyexclude,
             wp.from_torch(distances), wp.from_torch(ids), wp.from_torch(normals, dtype=wp.vec3))
    return distances

  def scan(self, world_pos, heading):
    if len(heading) != self.data.nworld:
      raise ValueError("Warp rays require one pose per simulated world")
    stream = nullcontext()
    if world_pos.is_cuda:
      torch_stream = wp.stream_from_torch(torch.cuda.current_stream(world_pos.device))
      stream = wp.ScopedStream(torch_stream, sync_enter=True, sync_exit=True)
    with wp.ScopedDevice(self.data.geom_xpos.device), stream:
      angle = heading[:, None] + self.angles
      directions = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), dim=-1)
      origins = world_pos[:, None, :].expand_as(directions)
      horizontal = self._rays(origins, directions, self.obstacles)
      horizontal = torch.where(horizontal >= 0, horizontal.clamp(max=3), 3.)
      starts = origins + directions[:, 2:3] * self.offsets[None, :, None]
      starts[:, :, 2] += 1.5
      down = torch.zeros_like(directions)
      down[:, :, 2] = -1
      hits = self._rays(starts, down, self.ground)
      heights = torch.where((hits[:, :1] >= 0) & (hits[:, 1:] >= 0),
                            (hits[:, :1] - hits[:, 1:]).clamp(-1, 1), -1.)
      return torch.cat((horizontal, heights), dim=1)
