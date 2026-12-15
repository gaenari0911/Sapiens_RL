"""Apply a low-hurdle actor either continuously or with a geometric handoff."""

import math

import torch

from .policy import OnnxPolicy


class LandingTracker:
  """Advance the controller after clearance and supported landing, independently of scoring."""

  def __init__(self, env):
    self.env = env
    self.index = torch.zeros_like(env.checkpoints)
    self.support_steps = torch.zeros_like(self.index)
    self.hold_steps = math.ceil(.06 / env.env.step_dt)

  def reset(self, ids):
    env = self.env
    y = env._position()[ids, 1, None]
    rear = env.section_rewards.hurdle_y - env.course.hurdle_thickness / 2
    in_section = (env.stage == "hurdles") | (env.checkpoints[ids] >= 3)
    self.index[ids] = (y < rear).sum(1) * in_section
    self.support_steps[ids] = 0

  def advance(self, running, pos):
    env = self.env
    sections = env.section_rewards
    bars = sections.hurdle_y
    target = self.index.clamp(max=len(bars) - 1)
    rear = bars[target] - env.course.hurdle_thickness / 2
    # Along -Y the largest world Y of any part of either foot is the trailing edge.
    trailing = sections._max_extent(sections.foot_bounds, 1)
    grounded = (sections.feet_ground.data.found > 0).flatten(1).any(1)
    robot = env._robot
    landed = (running & (self.index < len(bars)) & (pos[:, 0].abs() < env.course.half_w)
              & (pos[:, 1] < rear) & (trailing < rear) & grounded
              & (-robot.projected_gravity_b[:, 2] > math.cos(math.radians(25)))
              & (robot.root_link_lin_vel_w[:, 2].abs() < .45))
    self.support_steps = torch.where(landed, self.support_steps + 1, 0)
    advanced = self.support_steps >= self.hold_steps
    self.index += advanced
    self.support_steps.masked_fill_(advanced, 0)
    return advanced


class HurdlePolicySwitch:
  def __init__(self, env, path, switch_distance, *, fixed=False):
    self.env = env
    self.sections = env.section_rewards
    self.policy = OnnxPolicy(path, env.device, cpu_threads=1)
    if self.policy.sess.get_inputs()[0].shape[1:] != [86] or self.policy.out_width != 23:
      raise ValueError("the low-hurdle actor must map 86 observations to 23 joint actions")
    self.switch_distance = switch_distance
    self.mode_request = None
    self.mode_rows = None
    self.fixed = fixed
    self.continuous = getattr(env.cfg, "continuous_hurdles", False)
    self.landing = LandingTracker(env) if self.continuous or env.cfg.hurdle_landing_switch else None
    if self.continuous:
      self.first = torch.zeros_like(env.checkpoints)
      self.steering = torch.zeros_like(env.last_command[:, 0])
    self.timeout_steps = math.ceil(4. / env.env.step_dt)
    self.selected = torch.full_like(env.checkpoints, -1)
    self.elapsed = torch.zeros_like(env.checkpoints)
    self.starts = torch.zeros_like(env.checkpoints)
    self.attempted = torch.zeros_like(self.sections.hurdle_hit)
    self.active = torch.zeros_like(env.checkpoints, dtype=torch.bool)
    self._command = env.last_command.new_tensor((.50, 0., 0.))

  def reset(self, ids):
    if self.landing is not None:
      self.landing.reset(ids)
      if self.continuous:
        self.first[ids] = self.landing.index[ids]
        self.steering[ids] = 0.
    if self.mode_request is not None:
      self.mode_request[ids] = False
    self.selected[ids] = -1
    self.elapsed[ids] = 0
    self.starts[ids] = 0
    self.attempted[ids] = False
    self.active[ids] = False

  def _corridor_commands(self, pos, walk):
    # Southbound, positive yaw steers toward world +X. The +11 cm reference
    # compensates for the observed negative X drift of D+400 on this course.
    robot = self.env._robot
    x = pos[:, 0]
    side_speed = robot.root_link_lin_vel_w[:, 0]
    heading = (robot.heading_w + math.pi / 2).sin()
    error = x + .10 * side_speed - .11 + .60 * heading
    target = -.08 * torch.tanh(error / .18)
    self.steering.lerp_(target, 1. - math.exp(-self.env.env.step_dt / .10))
    self.steering.masked_fill_(~self.active, 0.)
    hurdle = self._command.expand_as(walk).clone()
    # Reduce turning when gravity in the body frame indicates a lateral lean.
    if self.env.cfg.hurdle_lean_guard:
      side = robot.projected_gravity_b[:, 1].abs()
      hurdle[:, 2] = self.steering * (1. - ((side - .035) / .09).clamp(0., 1.))
    else:
      hurdle[:, 2] = self.steering

    # On the run-out use ROBOTIS again. Restore the upper actor's steering
    # gradually toward the finish. Do not change its forward speed.
    after = (self.starts > 0) & (self.landing.index == len(self.sections.hurdle_y))
    blend = after * ((pos[:, 1] + .70) / 1.20).clamp(0., 1.)
    lateral = x + .16 * side_speed
    exit_command = walk.clone()
    exit_command[:, 1] = -.20 * torch.tanh((lateral + .24 * heading) / .17)
    exit_command[:, 2] = -.55 * torch.tanh((lateral + .72 * heading) / .22)
    return torch.where(self.active[:, None], hurdle, torch.lerp(walk, exit_command, blend[:, None]))

  def apply(self, command, running):
    if self.fixed:
      # Follow physical clearance independently of the reward's landing event.
      feet_rear = self.sections._max_extent(self.sections.foot_bounds, 1)
      half = self.env.course.hurdle_thickness / 2
      past = (feet_rear[:, None] < self.sections.hurdle_y - half).sum(1)
      self.selected = torch.maximum(self.selected, past)
      self.active.copy_(running)
      return command
    rows = self.env._env_ids
    pos = self.env._position()
    phase = ((self.env.checkpoints == 3) if self.env.stage == "full"
             else torch.ones_like(running))
    if self.landing is None:
      index = self.sections.hurdle_index
      returning = False
    else:
      # A continuous run keeps tracking even when the lap advances to CP4.
      tracking = (phase | self.active) if self.continuous else phase
      returning = self.landing.advance(running & tracking, pos) & self.active
      index = self.landing.index
    last = len(self.sections.hurdle_y)
    target = index.clamp(max=last - 1)
    eligible = running & phase & (index < last) & (pos[:, 0].abs() < self.env.course.half_w)
    if self.continuous:
      # Change only the observation target between bars. Release after the last landing.
      self.active &= running & (index < last)
    else:
      self.active &= eligible & (self.selected == index) & (self.elapsed < self.timeout_steps)
    self.distance = pos[:, 1] - self.sections.hurdle_y[target]
    to_front = self.distance - self.env.course.hurdle_thickness / 2
    robot = self.env._robot
    heading = (robot.heading_w + math.pi / 2).cos()
    ready = (eligible & ~self.active & ~self.attempted[rows, target]
             & (to_front >= .30) & (to_front <= self.switch_distance)
             & (pos[:, 0].abs() <= .22) & (heading >= math.cos(math.radians(20)))
             & (-robot.root_link_lin_vel_w[:, 1] >= .12))
    if self.continuous:
      ready &= (index == self.first) & (self.starts == 0)
      if self.mode_request is not None:
        # One 10 Hz decision. Consume it on the first 50 Hz substep only.
        choice = (self.mode_request & eligible & ~self.active & (index == 0)
                  & (self.starts == 0) & (to_front > 0.) & (to_front <= 1.30))
        ready = torch.where(self.mode_rows, choice, ready)
        self.mode_request.zero_()
    elif self.landing is not None:
      ready &= ~returning
    if self.env.cfg.hurdle_preparation:
      self.env.preparation.before(pos, ready, to_front, eligible)
    self.attempted[rows, target] |= ready
    self.selected = torch.where(ready, index, self.selected)
    self.elapsed = torch.where(ready, 0, self.elapsed)
    self.starts += ready
    self.active |= ready
    self.elapsed += self.active
    if self.continuous:
      self.selected = torch.where(self.active, index, self.selected)
      return self._corridor_commands(pos, command)
    return torch.where(self.active[:, None], self._command, command)

  def actions(self, low_observations, walking_policy):
    ids = self.env._env_ids if self.fixed else self.active.nonzero(as_tuple=True)[0]
    if not ids.numel():
      return walking_policy(low_observations)
    actor = low_observations["actor"]
    pos = self.env._position()[ids]
    half = self.env.course.hurdle_thickness / 2
    if self.fixed:
      index = self.selected[ids]
      hurdles = self.sections.hurdle_y
      exists = index < len(hurdles)
      distance = pos[:, 1] - hurdles[index.clamp(0, len(hurdles) - 1)]
    else:
      distance = self.distance[ids]
      exists = torch.ones_like(distance, dtype=torch.bool)
    heading = self.env._robot.heading_w[ids] + math.pi / 2
    features = torch.stack((torch.where(exists, distance - half, 0.),
                            torch.where(exists, distance + half, 0.),
                            exists * self.env.course.low_hurdle_height,
                            pos[:, 0], heading.sin(), heading.cos()), dim=-1)
    hurdle_actions = self.policy({"actor": torch.cat((actor[ids], features), dim=-1)})
    if len(ids) == self.env.num_envs:
      return hurdle_actions
    actions = walking_policy(low_observations)
    actions[ids] = hurdle_actions
    return actions
