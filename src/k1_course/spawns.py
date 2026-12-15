"""Validated reset poses for single-section training and the course as a whole."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from .curriculum import section
from .terrain import WALL_BODY

SPAWN_MODES = ("fixed", "diverse", "coverage")
POOL_SIZE = 128
EVALUATION_POSES = 100


@dataclass(frozen=True)
class SpawnRegion:
  name: str
  stage: str
  center: tuple[float, float]
  spread: tuple[float, float]
  heading: float
  checkpoints: int
  goals: tuple[tuple[float, float] | None, ...]  # None means score with the ball.
  steps: int


def spawn_regions(c):
  """Each region samples along the route and across its free corridor."""
  l = c.L
  bx, by, _ = c.ball_pos
  corner = section(c, "corner").target
  stairs = section(c, "stairs").target
  fins = c.fins()
  gates = [(f.x - .54, f.gap_y) for f in fins]
  zigzag = section(c, "zigzag").target
  hurdle_exit = section(c, "hurdles").target
  hurdles = [(0., y - .60) for y in c.low_hurdles]
  up = math.pi / 2
  down = -up
  yield SpawnRegion("flat_start", "flat", (.20, 0), (.28, .23), 0, 0, ((1.15, 0),), 70)
  yield SpawnRegion("flat_approach", "flat", (.67, 0), (.16, .21), 0, 0, ((1.15, 0),), 70)
  yield SpawnRegion("rough_entry", "rough", (1.20, 0), (.32, .22), 0, 0,
                    ((c.rough_zones()["rocks1"][1], 0),), 160)
  for name, (start, end) in c.rough_zones().items():
    goals = ((end, 0),) if name != "rocks2" else ((end + .20, 0), corner)
    yield SpawnRegion(f"rough_{name}", "rough", ((start + end) / 2, 0),
                      ((end - start) / 2 - .28, .29), 0, 0, goals, 230)
  yield SpawnRegion("rough_exit", "rough", (c.rough_x1 + .48, 0), (.10, .23), 0, 1, (corner,), 140)
  yield SpawnRegion("corner_entry", "corner", (l - .66, 0), (.28, .21), 0, 1, (corner,), 150)
  yield SpawnRegion("corner_turn", "corner", (l - .08, .28), (.16, .18), .9, 1, (corner,), 150)
  yield SpawnRegion("corner_exit", "corner", (l, .77), (.21, .16), up, 1, (corner,), 120)
  top0, top1 = c.stairs_top_y
  for name, center_y, delta, goal_y in (
      ("entry", c.stairs_y0 - .42, .22, top0 + .36),
      ("ascent", c.stairs_y0 + .80, .63, top0 + .38),
      ("platform", (top0 + top1) / 2, .68, stairs[1]),
      ("descent", (top1 + c.stairs_y1) / 2, .64, stairs[1]),
      ("exit", c.stairs_y1 + .14, .16, stairs[1])):
    yield SpawnRegion(f"stairs_{name}", "stairs", (l, center_y), (.25, delta), up, 1, ((l, goal_y),), 200)
  yield SpawnRegion("stairs_runout", "connector", (l, c.cp2_y + .68), (.23, .45), up, 2,
                    ((l, c.L), gates[0]), 270)
  yield SpawnRegion("zigzag_entry", "zigzag", (l, c.L), (.22, .34), math.pi, 2, (gates[0],), 200)
  for i, fin in enumerate(fins):
    goal = gates[i]
    # Starts near the blocking tip as well as near the middle of the free gap.
    tip = fin.y0 if fin.side == "north" else fin.y1
    yield SpawnRegion(f"fin_{i+1}_approach", "zigzag", (fin.x + .81, tip), (.36, .47),
                      math.pi, 2, (goal,), 210)
    yield SpawnRegion(f"fin_{i+1}_gap", "zigzag", (fin.x + .32, fin.gap_y), (.16, .23),
                      math.pi, 2, (goal,), 120)
    next_goals = (gates[i+1],) if i + 1 < len(fins) else (zigzag,)
    yield SpawnRegion(f"fin_{i+1}_exit", "zigzag", (fin.x - .40, fin.gap_y), (.14, .23),
                      math.pi, 2, next_goals, 220)
  yield SpawnRegion("soccer_exit_approach", "soccer", (bx + .95, by - .27), (.30, .45),
                    math.pi, 2, (None,), 300)
  yield SpawnRegion("soccer_align", "soccer", (bx, by - .74), (.43, .24), up, 2, (None,), 300)
  yield SpawnRegion("hurdles_turn", "hurdles", (0, c.L - .38), (.22, .27), down, 3,
                    (hurdles[0],), 210)
  for i, y in enumerate(c.low_hurdles):
    yield SpawnRegion(f"hurdle_{i+1}_approach", "hurdles", (0, y + .80), (.24, .44),
                      down, 3, (hurdles[i],), 130)
    yield SpawnRegion(f"hurdle_{i+1}_exit", "hurdles", (0, y - .47), (.22, .15),
                      down, 3, (hurdles[i+1] if i+1 < len(hurdles) else hurdle_exit,), 170)
  yield SpawnRegion("finish_approach", "finish", (0, .33), (.20, .31), down, 4,
                    ((0, c.lap_end_y - .24),), 100)


class SpawnClearance:
  """Use the compiled course and the low-level reset pose to check candidates."""

  def __init__(self, env, course):
    self.model = env.sim.mj_model
    self.data = mujoco.MjData(self.model)
    self.data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
    self.origin = env.scene.env_origins[0].cpu().numpy()
    robot = env.scene["robot"]
    self.root = robot.indexing.free_joint_q_adr.cpu().numpy()
    self.height = robot.data.default_root_state[0, 2].item()
    self.robot = set(robot.indexing.geom_ids.cpu().tolist())
    self.feet = {}
    self.obstacles = set()
    for i in range(self.model.ngeom):
      geom = self.model.geom(i)
      body = self.model.body(self.model.geom_bodyid[i]).name
      if i in self.robot and body.endswith("_ankle_roll_link"):
        self.feet[i] = body
      if (WALL_BODY in geom.name or "ball_geom" in geom.name or
          (body == "terrain" and np.allclose(geom.size, (course.half_w, course.hurdle_thickness/2,
                                                         course.low_hurdle_height/2)))):
        self.obstacles.add(i)
    self.foot_bodies = set(self.feet.values())
    if len(self.foot_bodies) != 2:
      raise ValueError("spawn validation requires both K1 foot collision bodies")

  def contacts(self, pose):
    self.data.qpos[self.root] = pose
    mujoco.mj_fwdPosition(self.model, self.data)
    for contact in self.data.contact:
      g1, g2 = contact.geom
      if (g1 in self.robot) != (g2 in self.robot):
        yield (g1, g2, contact.dist) if g1 in self.robot else (g2, g1, contact.dist)

  def find_height(self, x, y, floor, yaw):
    pose = np.r_[self.origin + (x, y, self.height + floor),
                 math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
    for lift in (0., .015, .03, .045, .06, .075, .09):
      pose[2] = self.origin[2] + floor + self.height + lift
      if any(other in self.obstacles or depth < -.001 for _, other, depth in self.contacts(pose)):
        continue
      # Both feet must have ground within the initial 7 cm drop.
      supported_pose = pose.copy()
      supported_pose[2] -= .07
      contacts = list(self.contacts(supported_pose))
      if any(other in self.obstacles for _, other, _ in contacts):
        continue
      supports = {self.feet[g] for g, _, depth in contacts if g in self.feet and depth <= 0}
      if supports == self.foot_bodies:
        return floor + self.height + lift
    return None


class SpawnPool:
  """Precompute safe poses once, then sample reset rows on the simulation device."""

  def __init__(self, env, course, stage, radius, seed, *, preparation=False):
    regions = list(spawn_regions(course))
    self.preparation_rows = None
    if preparation:
      # Start far enough upstream to walk and decelerate before the .85 m handoff.
      from dataclasses import replace
      regions = [replace(r, center=(0., r.center[1] + .47), spread=(.20, .16))
                 if r.stage == "hurdles" and r.name.endswith("_approach") else r for r in regions]
      regions = [r for r in regions if r.stage != "hurdles" or not r.name.endswith("_exit")
                 or r.name == "hurdle_3_exit"]
      # Rows keep their origin across resets so short episodes don't skew the rollout.
      self.preparation_rows = torch.tensor([0,0,0,1,1,2,2,3,3,4], device=env.device)
    self.regions = [r for r in regions if stage == "full" or stage == r.stage]
    clearance = SpawnClearance(env, course)
    train, evaluation = [], []
    held_out = math.ceil(EVALUATION_POSES / len(self.regions))
    for region in self.regions:
      rng = np.random.default_rng(38247 + regions.index(region))
      poses = []
      for _ in range(POOL_SIZE * 30):
        x, y = rng.uniform(np.subtract(region.center, region.spread), np.add(region.center, region.spread))
        yaw = region.heading + rng.uniform(-.32, .32)
        if region.stage not in ("rough", "connector", "finish", "soccer"):
          if math.dist((x, y), section(course, region.stage).target) <= radius + .02:
            continue
        if region.goals[0] is not None and math.dist((x, y), region.goals[0]) <= radius + .02:
          continue
        z = clearance.find_height(x, y, course.ground_height(x, y), yaw)
        if z is not None:
          poses.append((x, y, z, yaw))
        if len(poses) == POOL_SIZE + held_out:
          break
      else:
        raise RuntimeError(f"Could not validate enough spawn poses for {region.name}: {len(poses)}")
      train.append(poses[:POOL_SIZE])
      evaluation.append(poses[POOL_SIZE:POOL_SIZE + held_out])
    # Interleave regions for balanced fixed prefixes of the held-out suite.
    self.evaluation = [(i, pose) for row in zip(*evaluation, strict=True)
                       for i, pose in enumerate(row)][:EVALUATION_POSES]
    self.poses = torch.tensor(train, dtype=torch.float32, device=env.device)
    self.generator = torch.Generator(device=env.device)
    self.reseed(seed)
    self._init_tasks(env)

  def reseed(self, seed):
    self.generator.manual_seed(seed)

  def _init_tasks(self, env):
    self.region = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.waypoint = torch.zeros_like(self.region)
    self.override = None
    self.cp = self.region.new_tensor([r.checkpoints for r in self.regions])
    self.budget = self.region.new_tensor([r.steps for r in self.regions])
    self.goal_counts = self.region.new_tensor([len(r.goals) for r in self.regions])
    self.goals = torch.tensor([
      [goal if goal is not None else (float("nan"), float("nan"))
       for goal in (r.goals + (r.goals[-1],) * (2-len(r.goals)))] for r in self.regions],
      dtype=torch.float32, device=env.device)

  def reset_base(self, env, ids):
    region = torch.randint(len(self.regions), (len(ids),), generator=self.generator, device=env.device)
    if self.preparation_rows is not None:
      region = self.preparation_rows[ids % 10]
    sample = torch.randint(POOL_SIZE, (len(ids),), generator=self.generator, device=env.device)
    values = self.poses[region, sample]
    if self.override is not None:
      selected, pose = self.evaluation[self.override]
      region.fill_(selected)
      values = values.new_tensor(pose).expand_as(values)
    self._write_reset(env, ids, region, values)

  def _write_reset(self, env, ids, region, values):
    self.region[ids] = region
    self.waypoint[ids] = 0
    heading = values[:, 3] / 2
    zero = torch.zeros_like(heading)
    quat = torch.stack((heading.cos(), zero, zero, heading.sin()), dim=1)
    robot = env.scene["robot"]
    robot.write_root_link_pose_to_sim(torch.cat((env.scene.env_origins[ids] + values[:, :3], quat), dim=1), env_ids=ids)
    robot.write_root_link_velocity_to_sim(values.new_zeros((len(ids), 6)), env_ids=ids)

  def targets(self, ball):
    goal = self.goals[self.region, self.waypoint]
    soccer = torch.isnan(goal[:, 0])
    return torch.where(soccer[:, None], ball, goal), soccer

  def advance(self, reached):
    finished = self.waypoint + 1 == self.goal_counts[self.region]
    self.waypoint += reached & ~finished
    return reached & finished
