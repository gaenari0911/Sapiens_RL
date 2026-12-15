"""Continue a soccer alignment episode with a fixed forward walk."""

import math

import torch

from .navigation_policy import velocity_command
from .soccer_alignment import alignment_geometry


BALL_PROGRESS_PER_METRE = 3.0
ROBOT_APPROACH_PER_METRE = 2.0
ALIGNMENT_PROGRESS_PER_METRE = 1.0
ALIGNMENT_BALL_RANGE = .80


class SoccerStraightPush:
  def __init__(self, env, speed, seconds):
    self.course = env.course
    self.speed = speed
    self.budget = math.ceil(seconds / env.unwrapped.step_dt)
    self.steps = torch.zeros_like(env.episode_length_buf)
    self.started = torch.zeros_like(self.steps, dtype=torch.bool)
    self.command = env.last_command.new_tensor((speed, 0., 0.)) if speed is not None else None
    self.wall_seen = torch.zeros_like(self.started)
    self.ball_engaged = torch.zeros_like(self.started)
    self.mouth = env.last_command.new_tensor(
      (self.course.goal_centre_x, self.course.top_y1 + self.course.ball_radius))

  def reset(self, ids):
    self.started[ids] = False
    self.steps[ids] = 0
    self.wall_seen[ids] = False
    self.ball_engaged[ids] = False

  def apply(self, command, active):
    pushing = self.started & active
    self.steps += pushing
    return command if self.command is None else torch.where(pushing[:, None], self.command, command)

  def progress_reward(self, old_ball, ball, old_xy, xy, yaw, foot_contact, eligible):
    old_goal_gap = (self.mouth - old_ball).norm(dim=1)
    goal_gap = (self.mouth - ball).norm(dim=1)
    ball_progress = old_goal_gap - goal_gap

    # Compare the robot before and after the step against the same ball
    # position, so a rolling ball cannot earn robot approach credit.
    old_robot_gap = (old_ball - old_xy).norm(dim=1)
    robot_gap = (old_ball - xy).norm(dim=1)
    approach = torch.where(eligible & ~self.ball_engaged, old_robot_gap - robot_gap, 0.)
    _, cosine, heading, behind = alignment_geometry(xy, yaw, ball, self.mouth)
    close = (ball - xy).norm(dim=1) <= ALIGNMENT_BALL_RANGE
    alignment = .5 * (cosine.clamp_min(0.) + heading.clamp_min(0.))
    # Pay once per metre of positive progress, with no bonus for standing still.
    forward_progress = torch.maximum(approach, ball_progress).clamp_min(0.)
    alignment_reward = torch.where(
      eligible & behind & close, ALIGNMENT_PROGRESS_PER_METRE * alignment * forward_progress, 0.)
    ball_moved = (ball - old_ball).norm(dim=1) >= .001
    self.ball_engaged |= eligible & (foot_contact | ball_moved)
    return (torch.where(eligible, BALL_PROGRESS_PER_METRE * ball_progress, 0.),
            ROBOT_APPROACH_PER_METRE * approach, alignment_reward)

  def advance(self, aligned, ball, active, fallen):
    bx, by = ball.unbind(1)
    scored = (self.started & active & ~fallen
              & (by > self.course.top_y1 + self.course.ball_radius)
              & ((bx - self.course.goal_centre_x).abs() < self.course.goal_width / 2))
    self.started |= aligned
    return scored


class LearnedSoccerPush(SoccerStraightPush):
  """Evaluate a learned push starting on the same physics substep as fixed push."""

  def __init__(self, env, actor, seconds):
    super().__init__(env, None, seconds)
    self.env = env
    self.actor = actor
    self.commands = torch.zeros_like(env.last_command)

  def apply(self, command, active):
    pushing = self.started & active
    update = pushing & (self.steps % self.env.locomotion_steps == 0)
    if update.any():
      # Last command is an input of the upper actor. Use the last applied push
      # command after the first push action, where the alignment command is used.
      continuing = pushing & (self.steps > 0)
      self.env.last_command[continuing] = self.commands[continuing]
      actions = self.actor(self.env.get_observations())
      self.commands[update] = velocity_command(actions, self.env._command_limits)[update]
    self.steps += pushing
    return torch.where(pushing[:, None], self.commands, command)
