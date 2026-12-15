"""Soccer-only alignment at a fixed distance behind the ball."""

import math

import numpy as np
import torch
from torch.nn.functional import normalize

from .spawns import SpawnClearance


TARGET_DISTANCE = .55
POSITION_TOLERANCE = .12
HOLD_SECONDS = .20
GROUPS = ("right", "front", "left", "behind", "zigzag_exit")


def alignment_geometry(robot, yaw, ball, mouth):
  axis = normalize(mouth - ball, dim=-1)
  target = ball - TARGET_DISTANCE * axis
  robot_to_ball = ball - robot
  cosine = (normalize(robot_to_ball, dim=-1) * normalize(mouth - robot, dim=-1)).sum(-1).clamp(-1., 1.)
  forward = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
  heading = (forward * axis).sum(-1).clamp(-1., 1.)
  behind = (robot_to_ball * axis).sum(-1) > 0
  error = (robot - target).norm(dim=-1)
  return error, cosine, heading, behind


class SoccerAlignmentStarts:
  """Draw collision-checked ball and robot poses with balanced relative headings."""

  def __init__(self, env, course, seed):
    clearance = SpawnClearance(env, course)
    ball_qpos = env.scene["ball"].indexing.free_joint_q_adr.cpu().numpy()
    rng = np.random.default_rng(seed)
    self.rng = rng
    self.deck = []
    poses, groups = [], []
    fin = course.fins()[-1]
    for group in range(len(GROUPS)):
      for heading_band in range(4):
        count = 0
        for _ in range(400):
          ball = np.asarray(course.ball_pos) + np.r_[rng.uniform(-.19, .19, 2), 0.]
          if group == 4:
            x = fin.x - rng.uniform(.56, .92)
            y = fin.gap_y + rng.uniform(-.24, .24)
          else:
            bearing = group * math.pi / 2 + rng.uniform(-math.pi / 4, math.pi / 4)
            radius = rng.uniform(.48, 1.65)
            x, y = ball[:2] + radius * np.array([math.cos(bearing), math.sin(bearing)])
          if not (-course.half_w + .12 < x < fin.x - .10 and course.top_y0 + .10 < y < course.top_y1 - .10):
            continue
          relative_heading = -math.pi + (heading_band + rng.random()) * math.pi / 2
          yaw = math.atan2(ball[1] - y, ball[0] - x) + relative_heading
          clearance.data.qpos[ball_qpos[:3]] = ball + clearance.origin
          z = clearance.find_height(x, y, course.ground_height(x, y), yaw)
          if z is None:
            continue
          poses.append((x, y, z, yaw, *ball))
          groups.append(group)
          count += 1
          if count == 16:
            break
        if count != 16:
          raise RuntimeError(f"Insufficient safe soccer starts for {GROUPS[group]} heading {heading_band}")
    origins = env.scene.env_origins
    self.poses = origins.new_tensor(poses)
    self.groups = torch.tensor(groups, device=origins.device, dtype=torch.long)
    count = len(origins)
    self.indices = torch.zeros(count, dtype=torch.long, device=origins.device)

  def reseed(self, seed):
    self.rng = np.random.default_rng(seed)
    self.deck.clear()

  def reset_base(self, env, ids):
    while len(self.deck) < len(ids):
      self.deck.extend(self.rng.permutation(len(self.poses)).tolist())
    self.indices[ids] = self.indices.new_tensor(self.deck[:len(ids)])
    del self.deck[:len(ids)]
    values = self.poses[self.indices[ids]]
    xyz = env.scene.env_origins[ids] + values[:, :3]
    angle = values[:, 3] / 2
    zero = torch.zeros_like(angle)
    quat = torch.stack((angle.cos(), zero, zero, angle.sin()), dim=1)
    robot = env.scene["robot"]
    robot.write_root_link_pose_to_sim(torch.cat((xyz, quat), dim=1), env_ids=ids)
    robot.write_root_link_velocity_to_sim(values.new_zeros((len(ids), 6)), env_ids=ids)

  def reset_ball(self, env, ids):
    xyz = env.scene.env_origins[ids] + self.poses[self.indices[ids], 4:]
    quat = xyz.new_zeros((len(ids), 4))
    quat[:, 0] = 1.
    ball = env.scene["ball"]
    ball.write_root_link_pose_to_sim(torch.cat((xyz, quat), dim=1), env_ids=ids)
    ball.write_root_link_velocity_to_sim(xyz.new_zeros((len(ids), 6)), env_ids=ids)


class SoccerAlignment:
  def __init__(self, env):
    self.env = env
    self.mouth = env.last_command.new_tensor((env.course.goal_centre_x, env.course.top_y1))
    self.origin_ball = env.last_command.new_zeros((env.num_envs, 2))
    self.held = torch.zeros_like(env.episode_length_buf)
    self.cosine_threshold = env.cfg.soccer_align_cosine
    heading_degrees = env.cfg.soccer_align_heading_deg
    if not 0 <= self.cosine_threshold <= 1 or not 0 < heading_degrees <= 180:
      raise ValueError("invalid soccer alignment cosine or heading tolerance")
    self.heading_threshold = math.cos(math.radians(heading_degrees))
    self.hold_steps = math.ceil(HOLD_SECONDS / env.unwrapped.step_dt)
    self.sensor = env.unwrapped.scene.sensors["foot_ball"]

  def geometry(self, position):
    return alignment_geometry(position[:, :2], self.env._robot.heading_w,
                              self.env._ball_xy(), self.mouth)

  def reset(self, ids):
    self.origin_ball[ids] = self.env._ball_xy()[ids]
    self.held[ids] = 0

  def foot_ball_contact(self):
    data = self.sensor.data
    contact = (data.found > 0).flatten(1).any(1)
    if data.force_history is not None:
      contact |= data.force_history.norm(dim=-1).flatten(1).amax(1) > 1e-6
    return contact

  def step(self, previous, position, active, down, wall_contact):
    error, cosine, heading, behind = self.geometry(position)
    old_error, old_cosine, old_heading, _ = previous
    # Fade in angular progress over the final 0.8 m of approach.
    def potential(distance, collinear, facing):
      weight = (1 - distance / .8).clamp(0, 1)
      return weight * (.5 * (collinear + 1) + .5 * (facing + 1))
    eligible = active & ~down
    contact = self.foot_ball_contact()
    moved = (self.env._ball_xy() - self.origin_ball).norm(dim=1) >= .02
    disturbed = eligible & (contact | moved)
    ready = (eligible & behind & (error <= POSITION_TOLERANCE) & (cosine >= self.cosine_threshold)
             & (heading >= self.heading_threshold) & ~wall_contact & ~disturbed)
    self.held = torch.where(ready, self.held + 1, 0)
    success = self.held >= self.hold_steps
    terms = {
      "align_approach": 1.0 * (old_error - error) * eligible,
      "align_geometry": (potential(error, cosine, heading) - potential(old_error, old_cosine, old_heading)) * eligible,
      "align_success": 3.0 * success,
      "align_ball_disturbed": -2.0 * disturbed,
    }
    stats = torch.stack((cosine, heading, error, behind.float()), dim=1)
    return success, disturbed, terms, stats
