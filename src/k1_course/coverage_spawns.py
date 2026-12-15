"""Course-balanced sampling of fresh, collision-checked K1 reset poses."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .curriculum import section
from .spawns import EVALUATION_POSES, SpawnClearance, SpawnPool

COURSES = ("rough", "stairs", "zigzag_soccer", "hurdles")
CELL_SIZE = .45
RECOVERY_SHARE = .20
MIN_COMPLETED = 32
LOW_SUCCESS_RATE = .25
ADAPTIVE_SHARE = .20
SIX_TASK_MIXES = ("six-task-transitions", "six-task-starts")
WEIGHTED_TASK_MIX = "seven-task-transitions"
SPLIT_SOCCER_MIX = "soccer-split-transitions"
TRACKED_TASK_MIXES = (*SIX_TASK_MIXES, WEIGHTED_TASK_MIX, SPLIT_SOCCER_MIX)
ROLLOUT_MIXES = ("balanced", "zigzag-history", "zigzag-only", *TRACKED_TASK_MIXES)
PROMOTION_TRIALS = 16


@dataclass(frozen=True)
class Task:
  name: str
  stage: str
  checkpoints: int
  goals: tuple[tuple[float, float] | None, ...]
  steps: int


@dataclass(frozen=True)
class Cell:
  course: str
  task: Task
  low: tuple[float, float]
  high: tuple[float, float]


def course_patches(c, stage):
  """Partition the official lanes by the task ahead in each part of the course."""
  w, l = c.half_w, c.L
  right = (l-w, l+w)
  left = (-w, w)
  top = (c.top_y0, c.top_y1)
  corner = section(c, "corner").target
  stairs = section(c, "stairs").target
  zigzag = section(c, "zigzag").target
  hurdle_end = section(c, "hurdles").target
  gates = [(f.x-.55, f.gap_y) for f in c.fins()]
  northeast = (l, l)

  def patch(group, name, task_stage, cp, goals, steps, x, y):
    return Cell(group, Task(name, task_stage, cp, goals, steps), (x[0], y[0]), (x[1], y[1]))

  if stage == "flat":
    yield patch("rough", "flat", "flat", 0, ((1.15, 0),), 70, (-w, 1.15), (-w, w))
    return
  if stage == "full":
    yield patch("rough", "flat", "flat", 0, ((1.15, 0),), 70, (-w, .88), (-w, w))
    start = .88
    for name, (_, end) in c.rough_zones().items():
      last = name == "rocks2"
      goal = (end + .20 * last, 0.)
      boundary = c.cp1_x if last else end - .27
      goals = (goal, corner) if last else (goal,)
      yield patch("rough", name, "rough", 0, goals, 230, (start, boundary), (-w, w))
      start = boundary
  if stage in ("full", "corner"):
    yield patch("stairs", "corner_entry", "corner", 1, (corner,), 150,
                (c.cp1_x, l+w), (-w, w))
    yield patch("stairs", "corner_turn", "corner", 1, (corner,), 150, right,
                (w, .98 if stage == "full" else corner[1]))
  if stage in ("full", "stairs"):
    start = .98 if stage == "full" else w
    top_start, _ = c.stairs_top_y
    for name, end, goals, cp in (
        ("stairs_ascent", top_start+.12, ((l, top_start+.40),), 1),
          ("stairs_platform_descent", stairs[1]-.27 if stage == "full" else stairs[1], (stairs,), 1),
        ("stairs_exit", c.cp2_y, (northeast, gates[0]), 1),
        ("stairs_runout", top[0], (northeast, gates[0]), 2)):
      if stage == "stairs":
        if name in ("stairs_exit", "stairs_runout"):
          break
      yield patch("stairs", name, "stairs", cp, goals, 240, right, (start, end))
      start = end
  if stage in ("full", "zigzag"):
    east = l+w
    for i, fin in enumerate(c.fins()):
      yield patch("zigzag_soccer", f"fin_{i+1}", "zigzag", 2, (gates[i],), 220, (fin.x, east), top)
      east = fin.x
    if stage == "zigzag":
      yield patch("zigzag_soccer", "zigzag_exit", "zigzag", 2, (zigzag,), 160, (zigzag[0], east), top)
  if stage in ("full", "soccer"):
    west = .40 if stage == "full" else -w
    yield patch("zigzag_soccer", "soccer", "soccer", 2, (None,), 300, (west, c.fins()[-1].x), top)
  if stage in ("full", "hurdles"):
    west_turn = (-w, .40 if stage == "full" else w)
    yield patch("hurdles", "hurdles_turn", "hurdles", 3, ((0., c.low_hurdles[0]-.60),), 230, west_turn, top)
    north = top[0]
    for i, y in enumerate(c.low_hurdles):
      yield patch("hurdles", f"hurdle_{i+1}", "hurdles", 3, ((0., y-.60),), 170, left, (y, north))
      north = y
    goal = hurdle_end if stage == "hurdles" else (0., c.cp4_y-.42)
    floor = hurdle_end[1] if stage == "hurdles" else c.cp4_y
    yield patch("hurdles", "hurdles_exit", "hurdles", 3, (goal,), 150, left, (floor, north))
  if stage == "full":
    goal = ((0., c.lap_end_y-.24),)
    yield patch("hurdles", "finish_approach", "finish", 4, goal, 160, left, (w, c.cp4_y))
    yield patch("hurdles", "finish_stem", "finish", 4, goal, 100, left, (c.lap_end_y, -w))


class CoverageSpawnPool(SpawnPool):
  """Shuffle complete passes of courses and cells and sample continuous poses within each cell."""

  def __init__(self, env, course, stage, radius, seed, adaptive=False, mix=None):
    self.course, self.stage, self.radius = course, stage, radius
    self.adaptive = adaptive
    self.mix = mix
    self.clearance = SpawnClearance(env, course)
    self.regions = []
    self.cells = []
    self.anchors = []
    self.rejected = []
    self.reserved = {}
    self._init_cells()
    self._init_tasks(env)
    self.fin_task = self.region.new_tensor([int(r.name[4:])-1 if r.name.startswith("fin_") else -1
                                           for r in self.regions])
    self.cell = torch.zeros_like(self.region)
    self.held_out = torch.zeros_like(self.region, dtype=torch.bool)
    self.low = self.goals.new_tensor([cell.low for _, cell in self.cells])
    self.high = self.goals.new_tensor([cell.high for _, cell in self.cells])
    size = len(self.cells)
    self.counts = torch.zeros(9, size, dtype=torch.long, device=env.device)
    self.fallbacks = 0
    self.sampling_seconds = 0.
    self.sampled_poses = 0
    self.evaluation = self._evaluation_poses()
    self.level = dict.fromkeys((r.name for r in self.regions), 0)
    self.window = {name: [0, 0, 0] for name in self.level}
    if self.mix:
      self._init_curriculum()
    self.reseed(seed)

  def _init_cells(self):
    rng = np.random.default_rng(74231)
    self.by_course = {}
    for patch in course_patches(self.course, self.stage):
      nx, ny = np.ceil((np.subtract(patch.high, patch.low))/CELL_SIZE).astype(int)
      xs = np.linspace(patch.low[0], patch.high[0], nx+1)
      ys = np.linspace(patch.low[1], patch.high[1], ny+1)
      task_id = len(self.regions)
      self.regions.append(patch.task)
      for x0, x1 in zip(xs[:-1], xs[1:], strict=True):
        for y0, y1 in zip(ys[:-1], ys[1:], strict=True):
          cell = Cell(patch.course, patch.task, (x0, y0), (x1, y1))
          pose = self._draw(cell, rng, 32)
          if pose is None:
            self.rejected.append(cell)
            continue
          self.by_course.setdefault(cell.course, []).append(len(self.cells))
          self.cells.append((task_id, cell))
          self.anchors.append(pose)
    if not self.cells or (self.stage == "full" and set(self.by_course) != set(COURSES)):
      raise RuntimeError(f"Could not validate spawn cells for {self.stage}")

  def _draw(self, cell, rng, attempts, reserved=(), nominal=False, yaw_range=None):
    c, task = self.course, cell.task
    goal = task.goals[0]
    course_goal = section(c, self.stage).target if self.stage not in ("full", "soccer") else None
    for _ in range(attempts):
      x, y = rng.uniform(cell.low, cell.high)
      if any(math.dist((x, y), target) <= self.radius+.02 for target in (goal, course_goal) if target is not None):
        continue
      if any(math.dist((x, y), xy) < .01 for xy in reserved):
        continue
      if task.stage == "soccer":
        bx, by, _ = c.ball_pos
        heading = math.atan2(by - y, bx - x)
      elif task.stage == "corner" and (y > c.half_w or x > c.L-.35):
        heading = math.pi / 2
      else:
        heading = {"rough": 0., "stairs": math.pi/2, "zigzag_soccer": math.pi, "hurdles": -math.pi/2}[cell.course]
        if task.stage == "corner":
          heading = 0.
      if yaw_range is None:
        spread = math.pi if not nominal and rng.random() < RECOVERY_SHARE else .32
        yaw = heading + rng.uniform(-spread, spread)
      else:
        yaw = heading + rng.uniform(*yaw_range)
      if task.stage in ("hurdles", "finish") and x >= c.half_w:
        continue
      z = self.clearance.find_height(x, y, c.ground_height(x, y), yaw)
      if z is not None:
        return float(x), float(y), z, yaw
    return None

  def _evaluation_poses(self):
    rng = np.random.default_rng(620312)
    order = {name: iter(rng.permutation(cells).tolist()) for name, cells in self.by_course.items()}
    self.evaluation_cells = []
    result = []
    for i in range(EVALUATION_POSES):
      group = tuple(self.by_course)[i % len(order)]
      for _ in range(2*len(self.by_course[group])):
        cell_id = next(order[group], None)
        if cell_id is None:
          order[group] = iter(rng.permutation(self.by_course[group]).tolist())
          cell_id = next(order[group])
        task, cell = self.cells[cell_id]
        anchor = self.anchors[cell_id]
        xy = self.reserved.setdefault(cell_id, [])
        pose = self._draw(cell, rng, 128, (*xy, anchor[:2]))
        if pose is not None:
          break
      else:
        raise RuntimeError(f"Could not generate held-out pose {i} for {group}")
      xy.append(pose[:2])
      self.evaluation_cells.append(cell_id)
      result.append((task, pose))
    return result

  def _init_curriculum(self):
    # Keep the original 100 evaluation poses identical across experiments.
    rng = np.random.default_rng(41014)
    self.nominal_anchors = {}
    tasks = defaultdict(list)
    for i, (_, cell) in enumerate(self.cells):
      pose = self._draw(cell, rng, 64, self.reserved.get(i, ()), nominal=True)
      if pose is None:
        continue
      self.nominal_anchors[i] = pose
      goal = cell.task.goals[0] or self.course.ball_pos[:2]
      center = tuple((a+b)/2 for a, b in zip(cell.low, cell.high, strict=True))
      tasks[cell.task.name].append((math.dist(center, goal), i))
    self.band = {}
    for name, entries in tasks.items():
      for rank, (_, i) in enumerate(sorted(entries)):
        self.band[i] = 0 if name == "soccer" else 3 * rank // len(entries)
    self.last_band = {name: max(self.band[i] for _, i in entries) for name, entries in tasks.items()}
    if set(tasks) != set(self.level):
      raise ValueError("A course task has no valid forward-facing start")
    self.groups = {k: [i for i in ids if i in self.band] for k, ids in self.by_course.items()}
    if self.mix in ("zigzag-history", "zigzag-only"):
      self.groups["zigzag"] = [i for i in self.band if self.cells[i][1].task.stage == "zigzag"]
      self.schedule = ("zigzag", "zigzag", "rough", "stairs") if self.mix == "zigzag-history" else ("zigzag",)
    else:
      self.schedule = COURSES

  def observe_outcomes(self, cells, done, success, numerical):
    ids = done.nonzero(as_tuple=True)[0]
    if not ids.numel():
      return
    outcomes = torch.stack((cells[ids], success[ids], numerical[ids]), dim=1).tolist()
    for i, won, error in outcomes:
      name = self.cells[i][1].task.name
      level = self.level[name]
      if self.band[i] != level or level == self.last_band[name]:
        continue
      window = self.window[name]
      window[0] += 1
      window[1] += won
      window[2] += error
      if window[0] == PROMOTION_TRIALS:
        if window[1] >= 12 and window[2] == 0:
          self.level[name] += 1
          self.cell_order.clear()
        self.window[name] = [0, 0, 0]

  def curriculum_state(self):
    return {"mix": self.mix, "level": self.level.copy(), "window": {k: v.copy() for k,v in self.window.items()}}

  def restore_curriculum(self, state):
    if self.mix == state["mix"] and set(self.level) == set(state["level"]):
      self.level.update(state["level"])
      self.window.update(state["window"])
      self.cell_order.clear()

  def reseed(self, seed):
    self.rng = np.random.default_rng(seed % (1 << 64))
    self.course_order = []
    self.cell_order = {name: [] for name in self.by_course}
    self.hard_cells = {name: [] for name in self.by_course}
    self.until_update = 0

  def _training_pose(self):
    if not self.course_order:
      self.course_order = self.rng.permutation(self.schedule if self.mix else tuple(self.by_course)).tolist()
    course = self.course_order.pop()
    remaining = self.cell_order.setdefault(course, [])
    if self.adaptive and self.hard_cells[course] and self.rng.random() < ADAPTIVE_SHARE:
      cell_id = int(self.rng.choice(self.hard_cells[course]))
    else:
      if not remaining:
        cells = ([i for i in self.groups[course] if self.band[i] <= self.level[self.cells[i][1].task.name]]
                 if self.mix else self.by_course[course])
        remaining.extend(self.rng.permutation(cells).tolist())
      cell_id = remaining.pop()
    task, cell = self.cells[cell_id]
    pose = self._draw(cell, self.rng, 24, self.reserved.get(cell_id, ()), nominal=bool(self.mix))
    if pose is None:
      self.fallbacks += 1
      pose = self.nominal_anchors[cell_id] if self.mix else self.anchors[cell_id]
    return cell_id, task, pose

  def _training_batch(self, ids):
    return [self._training_pose() for _ in range(ids.numel())]

  def reset_base(self, env, ids):
    if not ids.numel():
      return
    evaluation = self.override is not None
    if evaluation:
      task, pose = self.evaluation[self.override]
      samples = [(self.evaluation_cells[self.override], task, pose)] * ids.numel()
    else:
      if self.adaptive and self.until_update <= 0:
        _, completed, succeeded, _, _, numerical = self.counts[:6].cpu().numpy()
        completed = completed - numerical
        hard = (completed >= MIN_COMPLETED) & (succeeded < LOW_SUCCESS_RATE*completed)
        self.hard_cells = {name: [i for i in cells if hard[i]] for name, cells in self.by_course.items()}
        self.until_update = 256
      self.until_update -= ids.numel()
      started = perf_counter()
      samples = self._training_batch(ids)
      self.sampling_seconds += perf_counter() - started
      self.sampled_poses += len(samples)
    cell, task, pose = zip(*samples, strict=True)
    self.cell[ids] = ids.new_tensor(cell)
    self.held_out[ids] = evaluation
    self._write_reset(env, ids, ids.new_tensor(task), self.goals.new_tensor(pose))

  def record_start(self, ids):
    self.counts[0].index_add_(0, self.cell[ids], (~self.held_out[ids]).long())

  def record_step(self, cells, held_out, xy, done, success, numerical, wall_starts, fallen, second_fin, *, curriculum_success=None):
    train = ~held_out
    for counts, values in zip(self.counts[1:4], (done & train, success & train, train), strict=True):
      counts.index_add_(0, cells, values.long())
    inside = (xy[:, None] >= self.low).all(-1) & (xy[:, None] < self.high).all(-1)
    self.counts[4] += (inside & train[:, None]).sum(0)
    self.counts[5].index_add_(0, cells, (numerical & train).long())

    for counts, values in zip(self.counts[6:], (wall_starts, fallen, second_fin), strict=True):
      counts.index_add_(0, cells, values.long() * train)
    if self.mix:
      self.observe_outcomes(cells, done & train, success if curriculum_success is None else curriculum_success, numerical)

  def stats(self):
    starts, completed, successes, transitions, visits, numerical, contacts, falls, second = self.counts.cpu().tolist()
    rows = [dict(cell=i, course=cell.course, task=cell.task.name, lower_xy=cell.low, upper_xy=cell.high,
                 band=self.band.get(i) if self.mix else None, wall_contact_starts=contacts[i], falls=falls[i],
                 second_fin_passes=second[i], success_rate=successes[i]/completed[i] if completed[i] else None,
                 starts=starts[i], completed=completed[i], successes=successes[i],
                 transitions=transitions[i], visits=visits[i], numerical_resets=numerical[i])
            for i, (_, cell) in enumerate(self.cells)]
    by_course = {course: {key: sum(row[key] for row in rows if row["course"] == course)
                          for key in ("starts", "completed", "successes", "transitions", "visits", "numerical_resets",
                                      "wall_contact_starts", "falls", "second_fin_passes")}
                 for course in self.by_course}
    for totals in by_course.values():
      totals["success_rate"] = totals["successes"]/totals["completed"] if totals["completed"] else None
    return {"curriculum": self.curriculum_state() if self.mix else None,
            "courses": by_course, "cells": rows, "fallbacks": self.fallbacks,
            "sampled_poses": self.sampled_poses, "sampling_seconds": self.sampling_seconds,
            "cells_without_valid_pose": [
              dict(course=cell.course, lower_xy=cell.low, upper_xy=cell.high) for cell in self.rejected]}
