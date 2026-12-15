"""Training-only section rewards evaluated at the 50 Hz locomotion rate."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .course_cfg import K1_SHOULDER_WIDTH

REWARD_MODES = ("baseline", "section_v1", "course_v2", "soccer_align55")


def add_hurdle_sensors(cfg, course):
  """Bind foot contact sensors to the generated low-hurdle geoms before compilation."""
  names = [f"low_hurdle_{i}" for i in range(len(course.low_hurdles))]
  foot = ContactMatch(mode="subtree", pattern="(left|right)_ankle_roll_link", entity="robot")
  cfg.scene.sensors += tuple(
    ContactSensorCfg(name=name, primary=foot, secondary=ContactMatch(mode="geom", pattern=name),
                     reduce="netforce", fields=("found", "force"), history_length=cfg.decimation)
    for name in names)
  original = cfg.scene.spec_fn

  def bind_references(spec):
    if original is not None:
      original(spec)
    size = (course.half_w, course.hurdle_thickness / 2, course.low_hurdle_height / 2)
    hurdles = sorted((g for g in spec.body("terrain").geoms
                      if g.type == mujoco.mjtGeom.mjGEOM_BOX and np.allclose(g.size, size)),
                     key=lambda g: -g.pos[1])
    bindings = dict(zip(names, (g.name for g in hurdles), strict=True))
    for sensor in spec.sensors:
      if sensor.refname in bindings:
        sensor.refname = bindings[sensor.refname]

  cfg.scene.spec_fn = bind_references


class SectionRewards:
  def __init__(self, env):
    self.env = env
    self.stage = env.stage
    self.course = c = env.course
    fins = c.fins()
    def array(values):
      return torch.tensor(values, device=env.device, dtype=torch.float32)
    self.fin_x = array([f.x for f in fins])
    self.gap_min = array([c.top_y0 if f.side == "north" else f.y1 for f in fins])
    self.gap_max = array([f.y0 if f.side == "north" else c.top_y1 for f in fins])
    self.hurdle_y = array(c.low_hurdles)
    self.hurdle_ids = torch.arange(len(c.low_hurdles), device=env.device)
    self.fin_index = torch.zeros_like(env.episode_length_buf)
    self.hurdle_index = torch.zeros_like(self.fin_index)
    self.landed_steps = torch.zeros_like(self.fin_index)
    self.crossed = torch.zeros_like(self.fin_index, dtype=torch.bool)
    self.hurdle_crossed = torch.zeros_like(self.crossed)
    self.fin_hit = torch.zeros_like(self.crossed)
    self.hurdle_hit = torch.zeros((env.num_envs, len(c.low_hurdles)), device=env.device, dtype=torch.bool)
    self.corner_hit = torch.zeros_like(self.crossed)
    self.corner_done = torch.zeros_like(self.crossed)
    self.furthest_x = torch.zeros_like(self.fin_index, dtype=torch.float32)
    self.stairs_furthest_y = torch.zeros_like(self.furthest_x)
    self.landing_y = torch.zeros_like(self.furthest_x)
    if env.cfg.hurdle_alignment_reward:
      self.hurdle_heading = torch.zeros_like(self.furthest_x)
      self.hurdle_furthest_y = torch.zeros_like(self.furthest_x)

    model = env.env.sim.mj_model
    ids = env.env.scene["robot"].indexing.geom_ids.cpu().numpy()
    ids = ids[(model.geom_contype[ids] != 0) | (model.geom_conaffinity[ids] != 0)]
    foot_ids = [i for i in ids if "ankle_roll_link" in model.body(model.geom_bodyid[i]).name]
    self.robot_bounds = (torch.as_tensor(ids, device=env.device).long(), array(model.geom_aabb[ids]))
    self.foot_bounds = (torch.tensor(foot_ids, device=env.device).long(), array(model.geom_aabb[foot_ids]))
    self.hurdle_sensors = []
    if self.stage in ("full", "hurdles"):
      self.hurdle_sensors = [env.env.scene.sensors[f"low_hurdle_{i}"] for i in range(len(c.low_hurdles))]
      self.feet_ground = env.env.scene.sensors["feet_ground_contact"]

  def reset(self, ids, pos):
    x, y = pos[ids, 0], pos[ids, 1]
    c = self.course
    self.fin_index[ids] = (x[:, None] < self.fin_x).sum(1) * (y >= c.top_y0)
    skipped_hurdles = (y[:, None] < self.hurdle_y).sum(1)
    self.hurdle_index[ids] = skipped_hurdles * ((self.stage == "hurdles") | (self.env.checkpoints[ids] >= 3))
    self.furthest_x[ids] = x
    self.stairs_furthest_y[ids] = y
    self.corner_done[ids] = False
    self.corner_hit[ids] = False
    self.crossed[ids] = False
    self.hurdle_crossed[ids] = False
    self.fin_hit[ids] = False
    self.hurdle_hit[ids] = False
    self.landed_steps[ids] = 0
    self.landing_y[ids] = y
    if self.env.cfg.hurdle_alignment_reward:
      self.hurdle_heading[ids] = -self.env._robot.heading_w[ids].sin()
      self.hurdle_furthest_y[ids] = y

  def _max_extent(self, bounds, axis):
    ids, boxes = bounds
    data = self.env.env.sim.data
    rotations = data.geom_xmat[:, ids].reshape(self.env.num_envs, -1, 3, 3)[:, :, axis]
    far_edge = (rotations * boxes[:, :3] + rotations.abs() * boxes[:, 3:]).sum(-1)
    return (data.geom_xpos[:, ids, axis] + far_edge).amax(1) - self.env.env.scene.env_origins[:, axis]

  def _fin(self, old, pos, enabled, contact):
    c = self.course
    valid = enabled & (self.fin_index < len(self.fin_x))
    i = self.fin_index.clamp(max=len(self.fin_x)-1)
    plane = self.fin_x[i]
    westward = (old[:, 0] >= plane) & (pos[:, 0] < plane)
    fraction = ((old[:, 0] - plane) / (old[:, 0] - pos[:, 0]).clamp_min(1e-8)).clamp(0, 1)
    crossing_y = torch.lerp(old[:, 1], pos[:, 1], fraction)
    self.crossed &= pos[:, 0] < plane
    self.crossed |= valid & westward & (crossing_y > self.gap_min[i]) & (crossing_y < self.gap_max[i])
    self.fin_hit |= valid & contact
    passed = (valid & self.crossed & (pos[:, 0] <= plane - 0.30)
              & (self._max_extent(self.robot_bounds, 0) < plane - c.fin_thickness/2))
    clean = passed & ~self.fin_hit
    self.fin_index += passed
    self.crossed &= ~passed
    self.fin_hit &= ~passed
    return {"fin_pass": 5.0 * passed, "fin_clean": clean.float()}

  def _hurdles(self, old, pos, enabled, down):
    c = self.course
    valid = enabled & (self.hurdle_index < len(self.hurdle_y)) & (pos[:, 0].abs() < c.half_w)
    i = self.hurdle_index.clamp(max=len(self.hurdle_y)-1)
    plane = self.hurdle_y[i]
    south = pos[:, 1] < plane
    self.hurdle_crossed &= valid & south
    self.hurdle_crossed |= valid & (old[:, 0].abs() < c.half_w) & (old[:, 1] >= plane) & south
    touches = []
    for sensor in self.hurdle_sensors:
      data = sensor.data
      touches.append((data.found > 0).flatten(1).any(1) |
                     (data.force_history.abs() > 1e-6).flatten(1).any(1))
    contacts = torch.stack(touches, dim=1) & valid[:, None] & (self.hurdle_ids >= self.hurdle_index[:, None])
    first_contact = (contacts & ~self.hurdle_hit).sum(dim=1)
    self.hurdle_hit |= contacts
    touching = contacts.gather(1, i[:, None]).squeeze(1)
    behind = ((pos[:, 1] <= self.hurdle_y[i] - 0.30)
              & (self._max_extent(self.foot_bounds, 1) < self.hurdle_y[i] - c.hurdle_thickness/2))
    support = (self.feet_ground.data.found > 0).flatten(1).any(1)
    upright = -self.env._robot.projected_gravity_b[:, 2] > math.cos(math.radians(25))
    stable = self.hurdle_crossed & behind & upright & support & ~touching & ~down
    self.landing_y = torch.where(stable & (self.landed_steps == 0), pos[:, 1], self.landing_y)
    self.landed_steps = torch.where(stable, self.landed_steps + 1, 0)
    passed = (stable & (self.landed_steps >= math.ceil(.20 / self.env.env.step_dt))
              & (self.landing_y - pos[:, 1] >= .01))
    clean = passed & ~self.hurdle_hit.gather(1, i[:, None]).squeeze(1)
    self.hurdle_index += passed
    self.hurdle_crossed &= ~passed
    self.landed_steps.masked_fill_(passed, 0)
    return {"hurdle_contact": -first_contact.float(), "hurdle_pass": passed.float(),
            "hurdle_clean": 2.0 * clean}

  def _hurdle_alignment(self, old, pos, eligible, contact, passed=None):
    c = self.course
    cp = self.env.checkpoints
    x, y = pos[:, :2].unbind(1)
    in_lane = (x.abs() < c.half_w) & (y <= c.top_y1) & (y >= c.lap_end_y)
    hurdle = in_lane & ((self.stage == "hurdles") | (cp == 3))
    finish = in_lane & (self.stage == "full") & (cp == 4)
    heading = -self.env._robot.heading_w.sin()
    heading_gain = heading - self.hurdle_heading
    self.hurdle_heading.copy_(heading)
    previous = torch.minimum(self.hurdle_furthest_y, old[:, 1])
    advance = (previous - y).clamp_min(0)
    self.hurdle_furthest_y = torch.where(eligible & (hurdle | finish),
                                        torch.minimum(previous, y), self.hurdle_furthest_y)
    clear = eligible & ~contact
    aligned = (x.abs() <= .20) & (heading >= math.cos(math.radians(20)))
    terms = {
      "hurdle_center": .5 * (old[:, 0].abs() - x.abs()) * (hurdle & clear),
      "hurdle_heading": .25 * heading_gain * (hurdle & clear),
      "hurdle_advance": advance * (hurdle & clear & aligned),
      "finish_advance": advance * (finish & clear),
    }
    if self.env.cfg.hurdle_preparation:
      terms.update(self.env.preparation.step(pos, advance, passed, eligible, contact))
    return terms

  def step(self, old, pos, active, down, contact, goal):
    eligible = active & ~down
    c, stage = self.course, self.stage
    x, y = pos[:, 0], pos[:, 1]
    cp = self.env.checkpoints
    terms = {}
    if stage in ("zigzag", "full"):
      zone = (y >= c.top_y0) & (y <= c.top_y1)
      terms.update(self._fin(old, pos, eligible & zone & ((stage == "zigzag") | (cp == 2)), contact))
    if stage in ("hurdles", "full"):
      terms.update(self._hurdles(old, pos, active & ((stage == "hurdles") | (cp == 3)), down))
      if self.env.cfg.hurdle_alignment_reward:
        terms.update(self._hurdle_alignment(old, pos, eligible, contact, terms["hurdle_pass"] > 0))
    if stage == "full":
      # Reward each metre only once, including the 0.20 m run-out after CP1.
      limit = c.rough_x1 + .20
      advance = (x.clamp(c.rough_x0, limit) - self.furthest_x.clamp(c.rough_x0, limit)).clamp_min(0)
      self.furthest_x = torch.maximum(self.furthest_x, x)
      clear = c.half_w - y.abs() - K1_SHOULDER_WIDTH/2 >= .12
      robot = self.env._robot
      aligned = robot.heading_w.cos() >= math.cos(math.radians(20))
      balanced = ((-robot.projected_gravity_b[:, 2] >= math.cos(math.radians(15)))
                  & (robot.root_link_ang_vel_b[:, :2].norm(dim=1) <= 1.5))
      terms["rough_recovery"] = advance * (eligible & (cp <= 1) & clear & aligned & balanced & ~contact)
    if self.env.cfg.stairs_heading_reward and stage in ("stairs", "full"):
      # Begin at the corner exit and stop before the turn after CP2.
      start, end = c.stairs_y0 - .30, c.stairs_y1
      in_lane = (x - c.L).abs() < c.half_w
      stairs = eligible & in_lane & (y >= start) & (old[:, 1] < end)
      if stage == "full":
        stairs &= cp == 1
      previous = torch.maximum(self.stairs_furthest_y, old[:, 1]).clamp(start, end)
      advance = (y.clamp(start, end) - previous).clamp_min(0)
      self.stairs_furthest_y = torch.where(stairs, torch.maximum(self.stairs_furthest_y, y),
                                            self.stairs_furthest_y)
      aligned = self.env._robot.heading_w.sin() >= math.cos(math.radians(20))
      terms["stairs_heading"] = advance * (stairs & aligned & ~contact)
    if stage in ("flat", "corner", "full"):
      approach = (stage != "full") | ((cp <= 1) & (x >= c.rough_x1) & (y < c.stairs_y0))
      self.corner_hit |= eligible & approach & contact
      exit_y = c.stairs_y0 - .30
      at_exit = goal if stage in ("flat", "corner") else (
        (cp == 1) & ((x-c.L).abs() <= .20) & (y >= exit_y))
      finished = eligible & approach & ~self.corner_done & at_exit
      terms["clean_exit"] = (finished & ~self.corner_hit).float()
      terms["approach_time"] = -0.04 * self.env.env.step_dt * (eligible & approach & ~self.corner_done)
      self.corner_done |= finished
    return terms
