"""Stratified continuous training starts and accounting for the six-task study."""

from collections import defaultdict
import math
import json
from pathlib import Path

import numpy as np
import torch

from .coverage_spawns import CoverageSpawnPool, SPLIT_SOCCER_MIX, WEIGHTED_TASK_MIX
from .curriculum import section

TASKS = ("flat", "rough", "corner", "stairs", "zigzag", "soccer")
SEVEN_TASKS = (*TASKS, "hurdles")
SPLIT_SOCCER_TASKS = (*TASKS[:-1], "soccer_align", "soccer_push")


def task_names(assignment):
  return {WEIGHTED_TASK_MIX: SEVEN_TASKS, SPLIT_SOCCER_MIX: SPLIT_SOCCER_TASKS}.get(assignment, TASKS)


def fixed_task_ids(assignment, num_envs):
  if assignment == SPLIT_SOCCER_MIX:
    weights = (54, 54, 54, 54, 54, 115, 115)
    quotas = [divmod(num_envs * w, sum(weights)) for w in weights]
    counts = [q[0] for q in quotas]
    for i in sorted(range(len(weights)), key=lambda i: -quotas[i][1])[:num_envs-sum(counts)]:
      counts[i] += 1
    if min(counts) == 0:
      raise ValueError("split soccer transitions need at least one row per task")
    return tuple(i for i, count in enumerate(counts) for _ in range(count))
  if assignment == WEIGHTED_TASK_MIX:
    if num_envs % 20:
      raise ValueError("seven-task transition quotas require a multiple of 20 environments")
    return tuple(i for i, weight in enumerate((2, 2, 2, 2, 2, 5, 5))
                 for _ in range(num_envs // 20 * weight))
  if assignment == "six-task-transitions":
    if num_envs % len(TASKS):
      raise ValueError("equal six-task transition quotas require a multiple of six environments")
    return tuple(range(len(TASKS))) * (num_envs // len(TASKS))
  return None


YAW_BANDS = {"left": (.11, .32), "aligned": (-.11, .11), "right": (-.32, -.11)}
MANIFEST = Path(__file__).resolve().parents[2] / "docs/six_task_evaluation_poses.json"


def spatial_group(cell, course):
  if cell.task.stage != "soccer":
    return cell.task.name
  x, y = (np.asarray(cell.low) + cell.high) / 2
  bx, by = course.ball_pos[:2]
  if y < by - .25 and abs(x - bx) <= .40:
    return "behind_ball"
  return "left_of_ball" if x < bx else "right_of_ball"


class SixTaskSpawnPool(CoverageSpawnPool):
  def __init__(self, env, course, stage, radius, seed, assignment, zigzag_exit_waypoint=False):
    super().__init__(env, course, stage, radius, seed)
    if zigzag_exit_waypoint:
      last_fin = next(i for i, region in enumerate(self.regions)
                      if region.name == f"fin_{len(course.fins())}")
      self.goals[last_fin, 1] = self.goals.new_tensor(section(course, "zigzag").target)
      self.goal_counts[last_fin] = 2
    self.assignment = assignment
    self.weighted = assignment == WEIGHTED_TASK_MIX
    self.split_soccer = assignment == SPLIT_SOCCER_MIX
    self.tasks = task_names(assignment)
    self.sampling_tasks = TASKS if self.split_soccer else self.tasks
    self.fixed_ids = fixed_task_ids(assignment, env.num_envs)
    self.region_tasks = ["hurdles" if self.weighted and r.stage == "finish" else r.stage
                         for r in self.regions]
    if self.split_soccer:
      self.assigned_ids = self.region.new_tensor(self.fixed_ids)
    if self.weighted or self.split_soccer:
      self.ball_start_xy = self.goals.new_zeros((env.num_envs, 2))
      self.ball_start_counts = np.zeros(3, dtype=np.int64)
    if self.weighted:
      self.budget[self.region.new_tensor([r == "hurdles" for r in self.region_tasks], dtype=torch.bool)] = 450
    manifest = json.loads(MANIFEST.read_text())
    reserved_xy = [case["xyz_yaw"][:2] for name in TASKS for case in manifest["held_out"][name]]
    reserved_xy.extend(case["xyz_yaw"][:2] for suite in manifest["development"].values() for case in suite["cases"])
    reserved_xy.extend(pose[:2] for _, pose in self.evaluation)
    self.strata = {task: defaultdict(list) for task in self.sampling_tasks}
    self.safe_pose = {}
    self.cell_groups = {}
    self.stage_id = self.region.new_tensor([self.sampling_tasks.index(name) if name in self.sampling_tasks else -1
                                            for name in self.region_tasks])
    self.start_yaw = torch.zeros_like(self.region)
    self.yaw_counts = self.counts.new_zeros((2, len(self.cells), len(YAW_BANDS)))
    self.end_counts = self.counts.new_zeros((2, len(self.cells)))
    rng = np.random.default_rng(18324)
    for i, (region, cell) in enumerate(self.cells):
      task = self.region_tasks[region]
      if task not in self.strata:
        continue
      group = spatial_group(cell, course)
      if (self.weighted or self.split_soccer) and task == "soccer" and (cell.low[0]+cell.high[0])/2 > course.fins()[-1].x - .95:
        group = "zigzag_exit"
      self.cell_groups[i] = group
      self.reserved[i] = [(x, y) for x, y in reserved_xy
                          if cell.low[0] - .01 <= x <= cell.high[0] + .01
                          and cell.low[1] - .01 <= y <= cell.high[1] + .01]
      for band, bounds in enumerate(YAW_BANDS.values()):
        pose = self._draw(cell, rng, 96, self.reserved[i], yaw_range=bounds)
        if pose is not None:
          self.safe_pose[i, band] = pose
          self.strata[task][group, band].append(i)
    for task, groups in self.strata.items():
      spatial = {self.cell_groups[i] for i, (_, cell) in enumerate(self.cells) if i in self.cell_groups and self.region_tasks[self.cells[i][0]] == task}
      if not spatial or any(not groups.get((group, b)) for group in spatial for b in range(len(YAW_BANDS))):
        raise ValueError(f"Missing validated start group or heading for {task}")

  def reseed(self, seed):
    super().reseed(seed)
    self.stratum_order = defaultdict(list)
    self.cell_decks = defaultdict(list)

  def _sample_task(self, task):
    order = self.stratum_order[task]
    if not order:
      groups = self.rng.permutation(list(dict.fromkeys(g for g, _ in self.strata[task]))).tolist()
      bands = self.rng.permutation(len(YAW_BANDS)).tolist()
      # Each group appears every round and gets each heading once per complete cycle.
      order.extend(reversed([(g, bands[(j+r) % len(bands)]) for r in range(len(bands))
                             for j, g in enumerate(groups)]))
    group, band = order.pop()
    deck = self.cell_decks[task, group, band]
    if not deck:
      deck.extend(self.rng.permutation(self.strata[task][group, band]).tolist())
    i = deck.pop()
    region, cell = self.cells[i]
    pose = self._draw(cell, self.rng, 32, self.reserved[i], yaw_range=tuple(YAW_BANDS.values())[band])
    if pose is None:
      self.fallbacks += 1
      pose = self.safe_pose[i, band]
    return (i, region, pose), band

  def _training_batch(self, ids):
    samples, bands = [], []
    for row in ids.tolist():
      if self.fixed_ids is not None:
        task = self.tasks[self.fixed_ids[row]]
        if self.split_soccer and task in ("soccer_align", "soccer_push"):
          task = "soccer"
      else:
        if not self.course_order:
          self.course_order = self.rng.permutation(TASKS).tolist()
        task = self.course_order.pop()
      sample, band = self._sample_task(task)
      samples.append(sample)
      bands.append(band)
    self.start_yaw[ids] = ids.new_tensor(bands)
    return samples

  def _write_reset(self, env, ids, region, values):
    super()._write_reset(env, ids, region, values)
    if self.weighted or self.split_soccer:
      self.ball_start_xy[ids] = values[:, :2]

  def labels(self):
    actual = self.stage_id[self.region]
    if self.split_soccer:
      actual = torch.where(actual == self.sampling_tasks.index("soccer"), self.assigned_ids, actual)
    return actual.masked_fill(self.held_out, -1)

  def reset_ball(self, env, ids, original, params, reward=None):
    original(env, ids, **params)
    rows = self.stage_id[self.region[ids]].eq(self.sampling_tasks.index("soccer")) & ~self.held_out[ids]
    soccer_ids = ids[rows]
    if not soccer_ids.numel():
      return
    robot = self.ball_start_xy[soccer_ids].cpu().numpy()
    nominal = np.array(self.course.ball_pos[:2])
    ball_xy = np.broadcast_to(nominal, robot.shape).copy()
    if self.split_soccer:
      push = self.assigned_ids[soccer_ids].eq(self.tasks.index("soccer_push")).cpu().numpy()
      variants = self.rng.choice(3, size=len(robot), p=(.75, .15, .10))
    else:
      push = np.zeros(len(robot), dtype=bool)
      variants = self.rng.integers(0, 3, len(robot))
    for i, variant in enumerate(variants):
      if variant == 0:
        continue
      for _ in range(12):
        lateral = self.rng.choice((-1., 1.)) * self.rng.uniform(.14, .29)
        offset = (lateral, self.rng.uniform(-.02, .14)) if variant == 1 else (
            lateral * .45, -self.rng.uniform(.10, .19))
        candidate = nominal + offset
        if push[i] or np.linalg.norm(candidate - robot[i]) >= .52:
          ball_xy[i] = candidate
          break
      else:
        variants[i] = 0
    if self.split_soccer and push.any():
      self._place_aligned(env, soccer_ids, push, ball_xy, variants, reward)
    self.ball_start_counts += np.bincount(variants, minlength=3)
    asset = env.scene["ball"]
    pose = self.goals.new_zeros((len(robot), 7))
    pose[:, :2] = self.goals.new_tensor(ball_xy)
    pose[:, 2] = self.course.ball_radius
    pose[:, :3] += env.scene.env_origins[soccer_ids]
    pose[:, 3] = 1.
    asset.write_root_link_pose_to_sim(pose, env_ids=soccer_ids)
    asset.write_root_link_velocity_to_sim(pose.new_zeros((len(robot), 6)), env_ids=soccer_ids)

  def _place_aligned(self, env, soccer_ids, push, ball_xy, variants, reward):
    indices = np.flatnonzero(push)
    nominal = np.asarray(self.course.ball_pos[:2])
    candidates = np.vstack((ball_xy[indices], nominal[None]))
    targets, axes, valid = reward.setup(self.goals.new_tensor(candidates))
    targets, axes, valid = targets.cpu().numpy(), axes.cpu().numpy(), valid.cpu().numpy()
    positions = []
    for j, i in enumerate(indices):
      if not valid[j]:
        ball_xy[i], variants[i] = nominal, 0
        j = len(targets)-1
      if not valid[j]:
        raise RuntimeError("No valid nominal soccer push start")
      x, y = targets[j]
      yaw = math.atan2(axes[j, 1], axes[j, 0])
      z = self.clearance.find_height(x, y, self.course.ground_height(x, y), yaw)
      if z is None:
        raise RuntimeError("Soccer push start failed robot clearance")
      if self.rng.random() < .25:
        dx = self.rng.uniform(-.035, .035)
        yaw_offset = self.rng.uniform(-.10, .10)
        adjusted_z = self.clearance.find_height(x+dx, y, self.course.ground_height(x+dx, y), yaw+yaw_offset)
        if adjusted_z is not None:
          x, z, yaw = x+dx, adjusted_z, yaw+yaw_offset
      positions.append((x, y, z, yaw))
    selected = soccer_ids[self.region.new_tensor(indices)]
    super()._write_reset(env, selected, self.region[selected], self.goals.new_tensor(positions))

  def _record_yaw(self, counter, cells, yaw, train):
    counter.view(-1).index_add_(0, cells * len(YAW_BANDS) + yaw, train.long())

  def record_start(self, ids):
    super().record_start(ids)
    self._record_yaw(self.yaw_counts[0], self.cell[ids], self.start_yaw[ids], ~self.held_out[ids])

  def record_step_details(self, cells, yaw, held_out, timeout, missed):
    self._record_yaw(self.yaw_counts[1], cells, yaw, ~held_out)
    for counts, end in zip(self.end_counts, (timeout, missed), strict=True):
      counts.index_add_(0, cells, (end & ~held_out).long())

  def stats(self):
    report = super().stats()
    starts, transitions = self.yaw_counts.cpu().tolist()
    timeouts, missed = self.end_counts.cpu().tolist()
    tasks = {}
    for name in self.sampling_tasks:
      tasks[name] = dict(groups={}, yaw={})
    for row in report["cells"]:
      i = row["cell"]
      if i not in self.cell_groups:
        continue
      name = self.region_tasks[self.cells[i][0]]
      group = self.cell_groups[i]
      row.update(stage=name, spatial_group=group, timeouts=timeouts[i], missed_checkpoints=missed[i])
      row["yaw"] = {yaw: dict(starts=starts[i][b], transitions=transitions[i][b],
                              eligible=(i, b) in self.safe_pose) for b, yaw in enumerate(YAW_BANDS)}
      task = tasks[name]
      subgroup = task["groups"].setdefault(group, {})
      for totals in (task, subgroup):
        for k in ("starts", "completed", "successes", "transitions", "numerical_resets", "wall_contact_starts",
                  "falls", "timeouts", "missed_checkpoints"):
          totals[k] = totals.get(k, 0) + row[k]
        for k, value in (("eligible_cells", any(v["eligible"] for v in row["yaw"].values())),
                         ("sampled_cells", row["starts"] > 0), ("visited_cells", row["visits"] > 0)):
          totals[k] = totals.get(k, 0) + int(value)
      for yaw, values in row["yaw"].items():
        totals = task["yaw"].setdefault(yaw, dict(starts=0, transitions=0))
        for k in totals:
          totals[k] += values[k]
    report.update(assignment=self.assignment, tasks=tasks)
    if self.weighted or self.split_soccer:
      report["soccer_ball_starts"] = dict(zip(("nominal", "lateral", "backward"),
                                               self.ball_start_counts.tolist(), strict=True))
    return report
