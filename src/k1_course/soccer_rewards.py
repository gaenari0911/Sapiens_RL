"""Training-only credit for getting behind the ball, aiming and pushing."""

import math

import torch


class SoccerRewards:
  def __init__(self, env, commit_reward: bool = False):
    self.env = env
    self.commit_reward = commit_reward
    c = env.course
    self.mouth = env.last_command.new_tensor([c.goal_centre_x, c.top_y1 + c.ball_radius])
    self.last_fin = c.fins()[-1]
    self.exit_x = self.last_fin.x - .30
    self.exit_goal = self.mouth.new_tensor([self.exit_x, self.last_fin.gap_y])
    self.enabled = torch.zeros_like(env.checkpoints, dtype=torch.bool)
    self.ready_seen = self.enabled.clone()
    self.best = env.last_command.new_zeros((env.num_envs, 3))
    self.last_ball = self.best[:, :2].clone()
    if commit_reward:
      self.commit_started = self.enabled.clone()
      self.commit_finished = self.enabled.clone()
      self.commit_origin = self.last_ball.clone()
      self.commit_ball = self.last_ball.clone()
      self.commit_axis = self.last_ball.clone()
      self.commit_limit = self.best[:, 0].clone()
      self.commit_best = self.commit_limit.clone()

  def in_phase(self, ids, pos):
    env = self.env
    if env.stage == "soccer":
      return torch.ones_like(ids, dtype=torch.bool)
    if env.cfg.partial_goals:
      return env.spawns.targets(env._ball_xy())[1][ids] & (env.checkpoints[ids] == 2)
    c = env.course
    sections = env.section_rewards
    rear = sections._max_extent(sections.robot_bounds, 0)[ids]
    clear = ((sections.fin_index[ids] == len(sections.fin_x)) & (pos[:, 0] <= self.exit_x)
             & (rear < self.last_fin.x - c.fin_thickness/2)
             & (pos[:, 1] >= c.top_y0) & (pos[:, 1] <= c.top_y1))
    return (env.checkpoints[ids] == 2) & (self.enabled[ids] | clear)

  def features(self, pos, yaw, ball):
    to_goal = self.mouth - ball
    axis = torch.nn.functional.normalize(to_goal, dim=1)
    to_ball = ball - pos[:, :2]
    distance = to_ball.norm(dim=1)
    bearing = torch.nn.functional.normalize(to_ball, dim=1)
    forward = torch.stack((yaw.cos(), yaw.sin()), dim=1)
    behind = (bearing * axis).sum(1)
    facing = (forward * bearing).sum(1)
    goal_heading = (forward * axis).sum(1)
    lateral = (to_ball[:, 0] * axis[:, 1] - to_ball[:, 1] * axis[:, 0]).abs()
    setup_distance = (to_ball - .38 * axis).norm(dim=1)
    proximity = (1 - setup_distance / .85).clamp(0, 1)
    alignment = proximity * behind.clamp(0, 1) * facing.clamp(0, 1)
    threshold = math.cos(math.radians(20))
    aimed = ((behind >= threshold) & (facing >= threshold) & (goal_heading >= threshold) & (lateral <= .12))
    ready = aimed & (distance >= .20) & (distance <= .50)
    # Higher is better on every axis. Cap approach credit even after an unusual spawn.
    values = torch.stack((-setup_distance.clamp(max=3), alignment, ball[:, 1].clamp(max=self.mouth[1])), dim=1)
    return values, ready, aimed, axis

  def reset(self, ids):
    env = self.env
    pos, ball = env._position()[ids], env._ball_xy()[ids]
    self.enabled[ids] = False
    self.enabled[ids] = self.in_phase(ids, pos)
    values, ready, _, axis = self.features(pos, env._robot.heading_w[ids], ball)
    self.best[ids], self.ready_seen[ids] = values, ready
    self.last_ball[ids] = ball
    if self.commit_reward:
      self.commit_started[ids] = self.enabled[ids] & ready
      self.commit_finished[ids] = False
      self.commit_origin[ids] = pos[:, :2]
      self.commit_ball[ids] = ball
      self.commit_axis[ids] = axis
      self.commit_limit[ids] = ((ball - pos[:, :2]) * axis).sum(1).sub(.15).clamp(0, .25)
      self.commit_best[ids] = 0

  def _commit(self, pos, ball, axis, ready, aimed, eligible, contact, goal_event):
    # Use one fixed origin per episode, including when the robot realigns.
    xy = pos[:, :2]
    start = eligible & ready & ~contact & ~self.commit_started
    self.commit_started |= start
    self.commit_origin = torch.where(start[:, None], xy, self.commit_origin)
    self.commit_ball = torch.where(start[:, None], ball, self.commit_ball)
    self.commit_axis = torch.where(start[:, None], axis, self.commit_axis)
    limit = ((ball - xy) * axis).sum(1).sub(.15).clamp(0, .25)
    self.commit_limit = torch.where(start, limit, self.commit_limit)

    ball_moved = (ball - self.commit_ball).norm(dim=1) >= .02
    self.commit_finished |= self.commit_started & (ball_moved | goal_event)
    progress = ((xy - self.commit_origin) * self.commit_axis).sum(1).clamp_min(0)
    progress = torch.minimum(progress, self.commit_limit)
    advance = (progress - self.commit_best).clamp_min(0)
    advancing = self.commit_started & ~self.commit_finished & eligible
    # Advancing while misaligned or in contact still consumes that distance.
    self.commit_best = torch.where(advancing, torch.maximum(self.commit_best, progress), self.commit_best)
    return 3.0 * advance * (advancing & aimed & ~contact)

  def step(self, pos, active, down, contact, goal_event):
    env = self.env
    ball = env._ball_xy()
    values, ready, aimed, axis = self.features(pos, env._robot.heading_w, ball)
    eligible = self.enabled & active & ~down
    delta = (values - self.best).clamp_min(0)
    move = ball - self.last_ball
    dy = move[:, 1]
    remaining = (self.mouth[1] - ball[:, 1]).clamp_min(0)
    impact_x = ball[:, 0] + remaining * move[:, 0] / dy.clamp_min(1e-8)
    on_target = (dy > 1e-7) & ((impact_x - self.mouth[0]).abs() < env.course.goal_width / 2)
    aligned = eligible & ~contact
    terms = {
      "soccer_approach": .4 * delta[:, 0] * aligned,
      "soccer_alignment": 1.5 * delta[:, 1] * aligned,
      "soccer_ready": 1.0 * (aligned & ready & ~self.ready_seen),
      "soccer_push": 3.0 * delta[:, 2] * (eligible & on_target),
      "soccer_score": 8.0 * (eligible & goal_event),
    }
    if self.commit_reward:
      terms["soccer_commit"] = self._commit(pos, ball, axis, ready, aimed, eligible, contact, goal_event)
    # Before entering the soccer area, keep the baseline at the current state.
    self.best = torch.where(self.enabled[:, None], torch.maximum(self.best, values), values)
    self.ready_seen = torch.where(self.enabled, self.ready_seen | ready, ready)
    self.last_ball.copy_(ball)
    self.enabled = self.in_phase(env._env_ids, pos) & ~goal_event & active & ~down
    return terms


def ball_contact_sensor_cfg(decimation):
  from mjlab.sensor import ContactMatch, ContactSensorCfg

  return ContactSensorCfg(
    name="foot_ball",
    primary=ContactMatch(mode="subtree", pattern="(left|right)_ankle_roll_link", entity="robot"),
    secondary=ContactMatch(mode="geom", pattern="ball_geom", entity="ball"),
    fields=("found", "force"), reduce="netforce", history_length=decimation,
  )


def directional_ball_rewards(previous, ball, mouth):
  """Signed change in goal distance and cost of crossing the ball-to-goal line."""
  to_goal = mouth - previous
  old_distance = to_goal.norm(dim=1)
  new_distance = (mouth - ball).norm(dim=1)
  axis = torch.nn.functional.normalize(to_goal, dim=1)
  dx, dy = (ball - previous).unbind(dim=1)
  lateral = (dx * axis[:, 1] - dy * axis[:, 0]).abs()
  return 3. * (old_distance - new_distance), -lateral


class SoccerRecoveryRewards(SoccerRewards):
  """Wall-aware placement and a new approach after the ball leaves the push line."""

  def __init__(self, env):
    super().__init__(env)
    self.sensor = env.env.scene.sensors["foot_ball"]
    self.directional_push_reward = env.cfg.soccer_directional_push_reward
    self.wall_low, self.wall_high = self._wall_bounds()
    self.last_xy = self.last_ball.clone()
    self.last_yaw = self.best[:, 0].clone()
    self.pushing = self.enabled.clone()
    self.attempted = self.enabled.clone()
    self.touched = self.enabled.clone()
    self.attempt_ball = self.last_ball.clone()
    self.attempt_origin = self.last_ball.clone()
    self.attempt_axis = self.last_ball.clone()
    self.forward_best = self.last_yaw.clone()
    self.forward_paid = self.last_yaw.clone()
    self.foot_contacts = torch.zeros_like(self.last_ball, dtype=torch.bool)

  def _wall_bounds(self):
    import mujoco
    import numpy as np

    from .terrain import WALL_BODY

    model = self.env.env.sim.mj_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    indices = [i for i in range(model.ngeom) if WALL_BODY in model.geom(i).name]
    rotation = data.geom_xmat[indices].reshape(-1, 3, 3)
    boxes = model.geom_aabb[indices]
    origin = self.env.env.scene.env_origins[0].cpu().numpy()
    mid = data.geom_xpos[indices] - origin + (rotation @ boxes[:, :3, None]).squeeze(-1)
    extent = (np.abs(rotation) @ boxes[:, 3:, None]).squeeze(-1)
    # Ignore overhead goal geoms. Expand walls laterally to reserve space for the feet.
    low, high = mid - extent, mid + extent
    blocking = (low[:, 2] < .45) & (high[:, 2] > 0)
    return (self.last_ball.new_tensor(low[blocking, :2] - .17),
            self.last_ball.new_tensor(high[blocking, :2] + .17))

  def setup(self, ball):
    axis = torch.nn.functional.normalize(self.mouth - ball, dim=1)
    direction = -axis[:, None]
    origin = ball[:, None]
    parallel = direction.abs() < 1e-6
    safe = torch.where(parallel, 1., direction)
    a, b = (self.wall_low - origin) / safe, (self.wall_high - origin) / safe
    near = torch.where(parallel, -torch.inf, torch.minimum(a, b)).amax(2)
    far = torch.where(parallel, torch.inf, torch.maximum(a, b)).amin(2)
    outside = (parallel & ((origin < self.wall_low) | (origin > self.wall_high))).any(2)
    hit = ~outside & (far >= near.clamp_min(0)) & (far >= 0)
    wall = torch.where(hit, near.clamp_min(0), torch.inf).amin(1)
    # Require 50 cm from ball centre, plus the wall expansion and 10 cm of rear space.
    gap = wall - .10
    valid = torch.isfinite(gap) & (gap >= .50) & (axis[:, 1] > 0)
    distance = torch.where(valid, (.50 + gap) / 2, .50)
    return ball - distance[:, None] * axis, axis, valid

  def _alignment(self, xy, yaw, ball, target, axis):
    to_ball = ball - xy
    heading = (torch.stack((yaw.cos(), yaw.sin()), dim=1) * axis).sum(1)
    ahead = (to_ball * axis).sum(1)
    lateral = (to_ball[:, 0] * axis[:, 1] - to_ball[:, 1] * axis[:, 0]).abs()
    error = (xy - target).norm(dim=1)
    ready = ((error <= .12) & (ahead >= .50) & (lateral <= .10)
             & (heading >= math.cos(math.radians(20))))
    aimed = (ahead > .06) & (lateral <= .18) & (heading >= math.cos(math.radians(30)))
    return error, heading, ready, aimed

  def reset(self, ids):
    env = self.env
    xy, ball = env._position()[ids, :2], env._ball_xy()[ids]
    yaw = env._robot.heading_w[ids]
    self.enabled[ids] = False
    self.enabled[ids] = self.in_phase(ids, env._position()[ids])
    target, axis, valid = self.setup(ball)
    _, _, ready, _ = self._alignment(xy, yaw, ball, target, axis)
    self.last_xy[ids], self.last_yaw[ids], self.last_ball[ids] = xy, yaw, ball
    self.best[ids, 2] = ball[:, 1].clamp(max=self.mouth[1])
    self.pushing[ids] = self.enabled[ids] & valid & ready
    self.ready_seen[ids] = self.pushing[ids]
    self.attempted[ids] = self.pushing[ids]
    self.touched[ids] = False
    self.attempt_origin[ids], self.attempt_ball[ids], self.attempt_axis[ids] = xy, ball, axis
    self.forward_best[ids], self.forward_paid[ids] = 0., 0.
    self.foot_contacts[ids] = False

  def step(self, pos, active, down, contact, goal_event, *, alignment_only=None):
    env = self.env
    xy, yaw, ball = pos[:, :2], env._robot.heading_w, env._ball_xy()
    target, axis, valid = self.setup(ball)
    error, heading, ready, aimed = self._alignment(xy, yaw, ball, target, axis)
    old_error, old_heading, _, _ = self._alignment(self.last_xy, self.last_yaw, ball, target, axis)
    eligible = self.enabled & active & ~down
    clear = eligible & ~contact & ~goal_event
    data = self.sensor.data
    self.foot_contacts = ((data.found > 0) | (data.force_history.abs() > 1e-6).any(dim=(-1, -2)))

    move = ball - self.last_ball
    dy = move[:, 1]
    impact_x = ball[:, 0] + (self.mouth[1] - ball[:, 1]).clamp_min(0) * move[:, 0] / dy.clamp_min(1e-8)
    on_target = (dy > 1e-7) & ((impact_x - self.mouth[0]).abs() < env.course.goal_width / 2)
    ball_changed = (ball - self.attempt_ball).norm(dim=1) >= .02
    misplaced = ball_changed & ((move.norm(dim=1) > .001) & ~on_target)
    if alignment_only is None:
      alignment_only = torch.zeros_like(clear)
    else:
      gap = ((ball - xy) * axis).sum(1)
      self.alignment_ready = (clear & valid & (error <= .17) & (gap >= .50)
                              & (heading >= math.cos(math.radians(20))) & ~self.foot_contacts.any(1))
    self.pushing &= clear & aimed & ~misplaced & ~alignment_only
    aligning = clear & valid & ~self.pushing
    start = aligning & ready & ~alignment_only
    new_attempt = start & (~self.attempted | ball_changed)
    self.attempted |= start
    self.pushing |= start
    self.ready_seen |= start
    self.attempt_origin = torch.where(new_attempt[:, None], xy, self.attempt_origin)
    self.attempt_ball = torch.where(new_attempt[:, None], ball, self.attempt_ball)
    self.attempt_axis = torch.where(new_attempt[:, None], axis, self.attempt_axis)
    self.forward_best.masked_fill_(new_attempt, 0.)
    self.touched = (self.touched & ~new_attempt) | (self.pushing & (self.foot_contacts.any(1) | (ball_changed & ~new_attempt)))

    forward = ((xy - self.attempt_origin) * self.attempt_axis).sum(1).clamp_min(0)
    distance_to_ball = ((self.attempt_ball - self.attempt_origin) * self.attempt_axis).sum(1).clamp_min(0)
    forward = torch.minimum(forward, distance_to_ball)
    advance = (forward - self.forward_best).clamp_min(0)
    self.forward_best = torch.where(self.pushing, torch.maximum(self.forward_best, forward), self.forward_best)
    # A finite per-episode budget lets recovery take another approach without farming it.
    # The low-level gait can creep under a zero command. Credit deliberate forward motion.
    intends_forward = env.last_command[:, 0] >= .05
    commit = torch.minimum(advance, (.75 - self.forward_paid).clamp_min(0))
    commit *= self.pushing & ~self.touched & intends_forward
    self.forward_paid += commit

    ball_y = ball[:, 1].clamp(max=self.mouth[1])
    advance_ball = torch.minimum(dy.clamp_min(0), (ball_y - self.best[:, 2]).clamp_min(0))
    self.best[:, 2] = torch.where(self.enabled, torch.maximum(self.best[:, 2], ball_y), ball_y)
    position_scale = torch.where(alignment_only, env.cfg.soccer_align_position_scale, .4)
    push_eligible = eligible & ~alignment_only
    push_terms = {"soccer_push": 3. * advance_ball * (push_eligible & on_target)}
    if self.directional_push_reward:
      towards, lateral = directional_ball_rewards(self.last_ball, ball, self.mouth)
      push_terms = {"soccer_push": towards * push_eligible, "soccer_push_lateral": lateral * push_eligible}
    old_angle_cost = (1. - old_heading) * (1. - old_error / .85).clamp(0., 1.)
    angle_cost = (1. - heading) * (1. - error / .85).clamp(0., 1.)
    self.last_xy.copy_(xy)
    self.last_yaw.copy_(yaw)
    self.last_ball.copy_(ball)
    self.enabled = self.in_phase(env._env_ids, pos) & ~goal_event & active & ~down
    return {
      "soccer_approach": (position_scale * (old_error - error) * aligning
                          - 2. * move.norm(dim=1) * (eligible & alignment_only & self.foot_contacts.any(1))),
      "soccer_alignment": .5 * (old_angle_cost - angle_cost) * aligning,
      "soccer_commit": commit,
      **push_terms,
      "soccer_score": 8. * (eligible & goal_event),
    }
