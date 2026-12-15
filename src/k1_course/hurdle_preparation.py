"""Approach and recovery shaping for the frozen walking / D+400 pair."""
import math

import torch


def quality(offset, yaw, speed):
  """Continuous scores at the observed approach bands. Speed is world south."""
  center = torch.exp(-.5 * (offset / .10).square())
  heading = torch.exp(-.5 * (yaw / math.radians(10)).square())
  speed_error = (speed - speed.clamp(.35, .50)) / .16
  return center, heading, torch.exp(-.5 * speed_error.square())


class HurdlePreparation:
  def __init__(self, env):
    self.env = env
    self.remaining = torch.zeros_like(env.checkpoints)
    self.recovery_steps = round(1. / env.env.step_dt)
    self.entry = torch.zeros_like(self.remaining, dtype=torch.bool)

  def reset(self, ids):
    self.remaining[ids] = 0
    self.entry[ids] = False

  def before(self, pos, ready, to_front, eligible):
    # Called immediately before handing control to the lower actor.
    robot = self.env._robot
    yaw = robot.heading_w + math.pi / 2
    self.yaw = torch.atan2(yaw.sin(), yaw.cos())
    self.speed = -robot.root_link_lin_vel_w[:, 1]
    self.offset = pos[:, 0]
    self.center, self.heading, self.velocity = quality(self.offset, self.yaw, self.speed)
    self.entry.copy_(ready)
    self.approach = eligible & (to_front > 0.) & (to_front < 1.85)
    self.weight = ((1.85 - to_front) / (1.85 - self.env.cfg.hurdle_switch_distance)).clamp(0., 1.)

  def step(self, pos, advance, passed, eligible, contact):
    # New progress alone earns dense credit. Standing or oscillating cannot farm it.
    walking = eligible & ~self.env.hurdle_switch.active
    approach = walking & self.approach
    recovery = walking & (self.remaining > 0)
    clean = eligible & ~contact
    move = advance * clean
    alignment = .5 * (self.center + self.heading)
    entry = self.entry & clean
    terms = {
      "approach_pose": move * approach * self.weight * alignment,
      "approach_speed": move * approach * self.weight * self.velocity,
      "handoff_pose": .40 * entry * alignment,
      "handoff_speed": .40 * entry * self.velocity,
      "recovery_pose": move * recovery * 1.5 * alignment,
    }
    self.remaining.sub_(1).clamp_min_(0)
    self.remaining[passed] = self.recovery_steps
    return terms
