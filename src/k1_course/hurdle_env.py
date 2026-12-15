"""Train one joint-space policy on a selected hurdle in the existing course."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.envs.mdp import reset_root_state_uniform
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import ContactMatch, ContactSensor, ContactSensorCfg
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from .controller import LocomotionCommand
from .course_cfg import CourseCfg
from .env_cfg import make_course_env_cfg
from .referee import WALL_SENSOR


SIDES = ("left", "right")
HURDLE_BODY = "training_hurdle"
HALF_BOX_Z = .25
CLEARANCE_MARGIN = .025
CLEARANCE_LEAD = .08
LANDING_HOLD = .20
FIRST_LANDING_REAR_MARGIN = .03
MAX_APPROACH = 1.30  # keeps the low-hurdle spawn clear of the preceding bar


@dataclass(frozen=True)
class HurdleCfg:
  num_envs: int = 16
  seed: int = 41
  heights: tuple[float, ...] = (.143,)
  site: str = "low"
  clearance: bool = True
  seconds: float = 5.
  approach: tuple[float, float] = (.35, .65)
  reward_mode: str = "clearance"
  first_front_penalty: float = 0.
  first_top_penalty: float = 0.
  first_clean_landing_bonus: float = 0.
  contact_landing_reward: float = 6.
  start_mode: str = "near"
  post_landing_seconds: float = 0.
  track_approach_speed: bool = False
  second_top_penalty: float = 0.
  second_front_penalty: float = .5


class HurdleFaceSensor(ContactSensor):
  """Accumulate the two relevant foot contacts across physics substeps."""

  def begin_step(self):
    self.top = None
    self.top_touch = None
    self.hit = None
    self.front = None

  def update(self, dt: float) -> None:
    super().update(dt)
    data = self._extract_sensor_data()
    normal_force = data.force[..., 0]
    loaded = (data.found > 0) & (normal_force > 1e-6)
    hit = (data.found > 0).any(1)
    self.hit = hit if self.hit is None else self.hit | hit
    # The contact normal points from the foot into the bar. The robot
    # approaches along -y. MuJoCo stores the normal force first.
    on_top = loaded & (data.normal[..., 2] < -.85)
    top = (on_top & (normal_force >= 10.)).any(1)
    top_touch = on_top.any(1)
    front = (loaded & (data.normal[..., 1] < -.65)).any(1)
    self.top = top if self.top is None else self.top | top
    self.top_touch = top_touch if self.top_touch is None else self.top_touch | top_touch
    self.front = front if self.front is None else self.front | front


@dataclass
class HurdleFaceSensorCfg(ContactSensorCfg):
  def build(self):
    sensor = HurdleFaceSensor(self)
    sensor.begin_step()
    return sensor


def _heights_for_rows(rows, heights, dtype=torch.float32):
  values = torch.as_tensor(heights, dtype=dtype, device=rows.device)
  return values[rows % len(heights)]


def _set_hurdle_pose(env, env_ids, heights, y):
  origins = env.scene.env_origins[env_ids]
  pose = origins.new_zeros((len(env_ids), 7))
  pose[:, :3] = origins
  pose[:, 1] += y
  pose[:, 2] += _heights_for_rows(env_ids, heights, origins.dtype) - HALF_BOX_Z
  pose[:, 3] = 1.
  env.scene[HURDLE_BODY].write_mocap_pose_to_sim(pose, env_ids)


def _reset_corridor_entry(env, env_ids, pose_range, corner_range, start_mode):
  corner = env_ids.remainder(2).bool() if start_mode == "mixed" else torch.ones_like(env_ids, dtype=torch.bool)
  for rows, ranges in ((env_ids[~corner], pose_range), (env_ids[corner], corner_range)):
    if rows.numel():
      reset_root_state_uniform(env, rows, ranges, velocity_range={})


def _course_config(cfg: HurdleCfg, course: CourseCfg):
  if cfg.site == "first":
    y = course.low_hurdles[0]
    scene_course = replace(course, low_hurdle_y=course.low_hurdle_y[1:])
  elif cfg.site == "low":
    # Use the middle low hurdle, within the straight west corridor.
    y = course.low_hurdles[1]
    scene_course = replace(course, low_hurdle_y=(course.low_hurdle_y[0], course.low_hurdle_y[2]))
  elif cfg.site == "bonus":
    y = course.high_hurdle_y
    scene_course = replace(course, high_hurdle_height=0.)
  else:
    raise ValueError("site must be first, low or bonus")
  base = make_course_env_cfg(scene_course, num_envs=cfg.num_envs)
  base.seed = cfg.seed
  base.rewards.clear()
  base.terminations.clear()
  base.observations.pop("critic", None)
  half = course.hurdle_thickness / 2
  base.events["reset_base"].params["pose_range"] = {
    "x": (-.10, .10),
    "y": (y + half + cfg.approach[0], y + half + cfg.approach[1]),
    "yaw": (-math.pi / 2 - .12, -math.pi / 2 + .12),
  }
  base.events["reset_base"].params["velocity_range"] = {}
  if cfg.start_mode != "near":
    base.events["reset_base"] = EventTermCfg(
      func=_reset_corridor_entry, mode="reset",
      params={
        "pose_range": base.events["reset_base"].params["pose_range"],
        "corner_range": {"x": (-.14, .14), "y": (course.L - .60, course.L - .27),
                         "yaw": (-math.pi / 2 - .18, -math.pi / 2 + .18)},
        "start_mode": cfg.start_mode,
      },
    )

  def hurdle_spec():
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="bar", mocap=True)
    # The bottom stays below the floor as the top is moved per environment.
    body.add_geom(name="obstacle", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=(course.half_w, half, HALF_BOX_Z), rgba=(.88, .22, .12, 1.))
    return spec

  base.scene.entities[HURDLE_BODY] = EntityCfg(spec_fn=hurdle_spec)
  base.events["reset_hurdle"] = EventTermCfg(
    func=_set_hurdle_pose, mode="reset", params={"heights": cfg.heights, "y": y})
  secondary = ContactMatch("geom", "obstacle", entity=HURDLE_BODY)
  contacts = {"hurdle_body": "pelvis"}
  contacts.update({f"hurdle_{side}_{part}": f"{side}_{body}"
                   for side in SIDES
                   for part, body in (("foot", "ankle_roll_link"), ("shin", "knee_link"))})
  base.scene.sensors += tuple(
    ContactSensorCfg(name=name, primary=ContactMatch(
      "subtree" if name == "hurdle_body" else "body", body, entity="robot"),
      secondary=secondary, fields=("found", "force"), reduce="netforce",
      history_length=base.decimation)
    for name, body in contacts.items())
  if cfg.reward_mode in ("second_step", "second_landing"):
    base.scene.sensors += tuple(
      HurdleFaceSensorCfg(
        name=f"hurdle_{side}_faces",
        primary=ContactMatch("body", f"{side}_ankle_roll_link", entity="robot"),
        secondary=secondary, fields=("found", "force", "normal"), num_slots=8,
      ) for side in SIDES
    )
  return base, y


class HurdleEnv(VecEnv):
  """Use the stock K1 control loop with hurdle-specific observations and rewards."""

  def __init__(self, cfg: HurdleCfg, device: str = "cpu"):
    if (not cfg.heights or len(set(cfg.heights)) != len(cfg.heights)
        or not all(0. < h <= 2 * HALF_BOX_Z for h in cfg.heights)
        or cfg.num_envs < len(cfg.heights) or not math.isfinite(cfg.seconds) or cfg.seconds <= 0.
        or not .20 <= cfg.approach[0] <= cfg.approach[1] <= MAX_APPROACH):
      raise ValueError("invalid environments, hurdle heights, approach distances or duration")
    if cfg.reward_mode not in ("clearance", "second_step", "second_landing", "clean_aligned"):
      raise ValueError("unknown hurdle reward mode")
    if not all(math.isfinite(value) and value >= 0.
               for value in (cfg.first_front_penalty, cfg.first_top_penalty, cfg.second_top_penalty, cfg.second_front_penalty)):
      raise ValueError("contact penalty magnitudes must be finite and nonnegative")
    if cfg.reward_mode != "second_landing" and (cfg.first_front_penalty or cfg.first_top_penalty or cfg.second_top_penalty):
      raise ValueError("contact penalty options require second_landing mode")
    if not math.isfinite(cfg.first_clean_landing_bonus) or cfg.first_clean_landing_bonus < 0.:
      raise ValueError("first clean landing bonus must be finite and nonnegative")
    if cfg.first_clean_landing_bonus and cfg.reward_mode != "second_landing":
      raise ValueError("first clean landing bonus requires second_landing mode")
    if not math.isfinite(cfg.contact_landing_reward) or not 0. <= cfg.contact_landing_reward <= 6.:
      raise ValueError("contact landing reward must be between 0 and the clean landing reward of 6")
    if cfg.contact_landing_reward != 6. and cfg.reward_mode != "second_landing":
      raise ValueError("contact landing reward requires second_landing mode")
    if cfg.start_mode not in ("near", "mixed", "corner"):
      raise ValueError("unknown hurdle start mode")
    if cfg.start_mode != "near" and cfg.site != "first":
      raise ValueError("corridor starts require the first low hurdle")
    if cfg.start_mode == "mixed" and cfg.num_envs % 2:
      raise ValueError("equal near and corner starts require an even environment count")
    if not math.isfinite(cfg.post_landing_seconds) or not 0. <= cfg.post_landing_seconds < cfg.seconds:
      raise ValueError("invalid post-landing duration")
    self.cfg = cfg
    self.course = CourseCfg()
    base, self.hurdle_y = _course_config(cfg, self.course)
    self.env = ManagerBasedRlEnv(cfg=base, device=device)
    self._initialize(cfg)

  def _initialize(self, cfg):
    self.device = self.env.device
    self.num_envs = cfg.num_envs
    self.num_actions = self.env.action_manager.total_action_dim
    self.step_dt = self.env.step_dt
    self.max_episode_length = math.ceil(cfg.seconds / self.step_dt)
    self.ids = torch.arange(self.num_envs, device=self.device)
    self.episode_length_buf = self.env.episode_length_buf
    self.origin = self.env.scene.env_origins
    self.height = _heights_for_rows(self.ids, cfg.heights)
    self.half = self.course.hurdle_thickness / 2
    self.robot = self.env.scene["robot"].data
    self.command = self.origin.new_tensor((.50, 0., 0.)).expand(self.num_envs, -1)
    self.set_command = LocomotionCommand(self.env, sync_gait_phase=True)
    self.ground = self.env.scene.sensors["feet_ground_contact"]
    self.foot_ids = self._geometry_ids("ankle_roll_link", mujoco.mjtGeom.mjGEOM_SPHERE)
    self.shin_ids = self._geometry_ids("knee_link", mujoco.mjtGeom.mjGEOM_CYLINDER)
    model = self.env.sim.mj_model
    self.foot_radius = self.origin.new_tensor(model.geom_size[self.foot_ids.cpu().numpy(), 0])
    shin_size = self.origin.new_tensor(model.geom_size[self.shin_ids.cpu().numpy(), :2])
    self.shin_radius = shin_size[..., 0, None]
    self.shin_offsets = (shin_size[..., 1] - shin_size[..., 0]).clamp_min(0.)[..., None]
    self.shin_offsets = self.shin_offsets * self.origin.new_tensor((-1., 0., 1.))
    self.hold_steps = math.ceil(LANDING_HOLD / self.step_dt)
    self.crossed = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
    self.landed = torch.zeros_like(self.crossed)
    self.touched = torch.zeros_like(self.ids, dtype=torch.bool)
    self.foot_touched = torch.zeros_like(self.crossed)
    self.shin_touched = torch.zeros_like(self.crossed)
    self.hold = torch.zeros_like(self.ids)
    self.post_steps_required = math.ceil(cfg.post_landing_seconds / self.step_dt)
    self.landing_step = torch.full_like(self.ids, -1)
    self.landing_forward = self.origin.new_zeros(self.num_envs)
    self.wall_touched = torch.zeros_like(self.touched)
    self.post_wall_touched = torch.zeros_like(self.touched)
    if cfg.reward_mode in ("second_step", "second_landing"):
      self.face_sensors = self._face_sensors()
      self.first_foot = torch.full_like(self.ids, -1)
      self.approach_speed = self.origin.new_zeros(self.num_envs)
      self.top_supported = torch.zeros_like(self.crossed)
      self.front_hit = torch.zeros_like(self.crossed)
      self.second_top_cross = torch.zeros_like(self.touched)
      self.second_clean_cross = torch.zeros_like(self.touched)
    if cfg.reward_mode == "second_landing":
      self.top_touched = torch.zeros_like(self.crossed)
      self.second_entered = torch.zeros_like(self.touched)
      self.second_touched_ground = torch.zeros_like(self.touched)
      self.first_touched_ground = torch.zeros_like(self.touched)
      self.first_clean_landed = torch.zeros_like(self.touched)
      self.first_safe_landed = torch.zeros_like(self.touched)
      self.second_clean_landed = torch.zeros_like(self.touched)
    self.reset(seed=cfg.seed)

  @property
  def unwrapped(self):
    return self.env

  def _face_sensors(self):
    return [self.env.scene.sensors[f"hurdle_{side}_faces"] for side in SIDES]

  def _geometry_ids(self, part, geom_type):
    model = self.env.sim.mj_model
    groups = [[i for i in range(model.ngeom)
               if model.geom_type[i] == geom_type
               and model.body(model.geom_bodyid[i]).name == f"robot/{side}_{part}"
               and (model.geom_contype[i] or model.geom_conaffinity[i])]
              for side in SIDES]
    if len(groups[0]) != len(groups[1]) or not groups[0]:
      raise RuntimeError(f"K1 collision geometry missing or asymmetric for {part}")
    return torch.tensor(groups, dtype=torch.long, device=self.device)

  def _forward(self, values):
    return self.hurdle_y + self.origin[:, 1] - values

  def _geometry(self):
    data = self.env.sim.data
    feet = data.geom_xpos[:, self.foot_ids]
    shins = data.geom_xpos[:, self.shin_ids]
    axes = data.geom_xmat[:, self.shin_ids].reshape(*shins.shape[:-1], 3, 3)[..., 2]
    # Sample a shin cylinder along its long axis. Foot spheres are actual
    # collision geometry, including the toe and heel.
    shin_points = shins[..., None, :] + axes[..., None, :] * self.shin_offsets[None, ..., None]
    points = torch.cat((feet, shin_points.flatten(2, 3)), dim=2)
    radii = torch.cat((self.foot_radius,
                       self.shin_radius.expand(-1, -1, 3).flatten(1)), dim=1)
    forward = (self.hurdle_y + self.origin[:, 1])[:, None, None] - points[..., 1]
    bottom = points[..., 2] - self.origin[:, None, None, 2] - radii
    return forward, bottom, radii

  def _contact(self, name):
    data = self.env.scene.sensors[name].data
    found = (data.found > 0).flatten(1).any(1)
    return found | (data.force_history.norm(dim=-1) > 1e-6).flatten(1).any(1)

  def reset(self, *, seed=None, env_ids=None):
    ids = self.ids if env_ids is None else env_ids
    self.low_obs, _ = self.env.reset(seed=seed, env_ids=ids)
    self.set_command.apply(self.low_obs, self.command)
    self._clear_bar(ids)
    return self.get_observations()

  def _clear_bar(self, ids):
    self.crossed[ids] = False
    self.landed[ids] = False
    self.touched[ids] = False
    self.foot_touched[ids] = False
    self.shin_touched[ids] = False
    self.hold[ids] = 0
    self.landing_step[ids] = -1
    self.landing_forward[ids] = 0.
    self.wall_touched[ids] = False
    self.post_wall_touched[ids] = False
    if self.cfg.reward_mode in ("second_step", "second_landing"):
      self.first_foot[ids] = -1
      self.approach_speed[ids] = 0.
      self.top_supported[ids] = False
      self.front_hit[ids] = False
      self.second_top_cross[ids] = False
      self.second_clean_cross[ids] = False
    if self.cfg.reward_mode == "second_landing":
      self.top_touched[ids] = False
      self.second_entered[ids] = False
      self.second_touched_ground[ids] = False
      self.first_touched_ground[ids] = False
      self.first_clean_landed[ids] = False
      self.first_safe_landed[ids] = False
      self.second_clean_landed[ids] = False

  def get_observations(self):
    root = self.robot.root_link_pos_w
    distance = -self._forward(root[:, 1])
    heading = self.robot.heading_w + math.pi / 2
    obstacle = torch.stack((distance - self.half, distance + self.half, self.height,
                            root[:, 0] - self.origin[:, 0], heading.sin(), heading.cos()), dim=1)
    obs = torch.cat((self.low_obs["actor"], obstacle), dim=1)
    return TensorDict({"policy": obs}, batch_size=[self.num_envs])

  def step(self, actions, *, reset_done=True):
    prior, _, _ = self._geometry()
    old_forward = self._forward(self.robot.root_link_pos_w[:, 1])
    if self.cfg.reward_mode in ("second_step", "second_landing"):
      prior_speed = -self.robot.root_link_lin_vel_w[:, 1].clone()
      for sensor in self.face_sensors:
        sensor.begin_step()
    self.low_obs, _, _, _, _ = self.env.step(actions)
    self.set_command.apply(self.low_obs, self.command)
    forward, bottom, radii = self._geometry()
    root = self.robot.root_link_pos_w - self.origin
    new_forward = self.hurdle_y - root[:, 1]
    gravity = self.robot.projected_gravity_b
    data = self.env.sim.data
    bad = ~(torch.isfinite(data.qpos).all(1) & torch.isfinite(data.qvel).all(1)
            & torch.isfinite(data.qacc).all(1) & torch.isfinite(self.get_observations()["policy"]).all(1))

    foot_hits = torch.stack([self._contact(f"hurdle_{side}_foot") for side in SIDES], dim=1)
    shin_hits = torch.stack([self._contact(f"hurdle_{side}_shin") for side in SIDES], dim=1)
    hits = self._contact("hurdle_body") | foot_hits.any(1) | shin_hits.any(1)
    self.foot_touched |= foot_hits
    self.shin_touched |= shin_hits
    first_contact = hits & ~self.touched
    self.touched |= hits

    nfeet = self.foot_ids.shape[1]
    foot_rear = (forward[..., :nfeet] - radii[:, :nfeet]).amin(2)
    feet_past = foot_rear > self.half
    new_cross = feet_past & ~self.crossed
    self.crossed |= feet_past
    on_ground = self.ground.data.found > 0
    self.landed = feet_past & (self.landed | on_ground)
    fallen = (root[:, 2] < self.course.fall_height) | (-gravity[:, 2] < .65)
    outside = root[:, 0].abs() >= self.course.half_w - .07
    failed = fallen | outside | bad
    stable = (feet_past.all(1) & self.landed.all(1) & on_ground.any(1)
              & (new_forward > self.half) & (-gravity[:, 2] > .91)
              & (self.robot.root_link_lin_vel_w[:, 2].abs() < .45) & ~failed)
    self.hold = torch.where(stable, self.hold + 1, 0)
    landed_now = (self.hold >= self.hold_steps) & (self.landing_step < 0)
    self.landing_step = torch.where(landed_now, self.episode_length_buf, self.landing_step)
    self.landing_forward = torch.where(landed_now, new_forward, self.landing_forward)
    landed = self.landing_step >= 0
    clean = landed_now & ~self.touched
    if self.post_steps_required:
      post_steps = self.episode_length_buf - self.landing_step
      post_distance = new_forward - self.landing_forward
      success = (stable & landed & (post_steps >= self.post_steps_required)
                 & (post_distance >= .20 * self.cfg.post_landing_seconds))
    else:
      success = landed_now
    timeout = (self.episode_length_buf >= self.max_episode_length) & ~success & ~failed
    done = success | failed | timeout
    if self.post_steps_required:
      wall = self._contact(WALL_SENSOR)
      self.wall_touched |= wall
      self.post_wall_touched |= landed & wall

    # Local soft boundary, adapted from Humanoid Parkour Learning. Penalize
    # insufficient clearance only while a sample moves toward/across the bar.
    near = (forward + radii >= -self.half - CLEARANCE_LEAD) & (forward - radii <= self.half)
    deficit = (self.height[:, None, None] + CLEARANCE_MARGIN - bottom).clamp(0., .25)
    distance = (forward - prior).clamp(0., .08)
    clearance = -(deficit * distance * near).amax(dim=(1, 2)) * 12.
    action_delta = self.env.action_manager.action - self.env.action_manager.prev_action
    terms = {
      "progress": 1.5 * (new_forward.clamp(max=self.half + .40 + .50 * self.cfg.post_landing_seconds) -
                         old_forward.clamp(max=self.half + .40 + .50 * self.cfg.post_landing_seconds)).clamp(-.08, .08),
      "clearance": clearance if self.cfg.clearance else torch.zeros_like(clearance),
      "contact": -.6 * hits.float(),
      "feet_over": 1.5 * new_cross.sum(1) * ~self.touched * ~failed,
      "landing": 6.0 * clean.float(),
      "fall_or_exit": -4.0 * failed.float(),
      "posture": -.30 * gravity[:, :2].square().sum(1) * self.step_dt,
      "action_rate": -.04 * action_delta.square().mean(1) * self.step_dt,
      "time": torch.full_like(new_forward, -.10 * self.step_dt),
    }
    forward_speed = -self.robot.root_link_lin_vel_w[:, 1]
    front_gap = -self.half - (forward[..., :nfeet] + radii[:, :nfeet]).amax(dim=(1, 2))
    approach_phase = (front_gap > .25) & ~landed
    if self.cfg.track_approach_speed:
      approach_weight = ((front_gap - .25) / .40).clamp(0., 1.)
      post_weight = ((self.episode_length_buf - self.landing_step) * self.step_dt / .20).clamp(0., 1.)
      weight = torch.where(landed, post_weight, approach_weight)
      error = (forward_speed - self.command[:, 0]) / .25
      tracking = .75 * self.step_dt * torch.exp(-error.square())
      terms["progress"] *= 1. - weight
      terms["speed_tracking"] = weight * tracking
    if self.cfg.reward_mode == "clean_aligned":
      # Shape the swing before the front face, based on the lowest foot geometry.
      feet_forward = forward[..., :nfeet]
      feet_radii = radii[:, :nfeet]
      gap = (-self.half - feet_forward - feet_radii).clamp_min(0.)
      approach = (1. - gap / .18).clamp(0., 1.)
      before_back = (feet_forward - feet_radii <= self.half)
      foot_deficit = deficit[..., :nfeet]
      foot_motion = distance[..., :nfeet]
      soft_clearance = (foot_deficit * foot_motion * approach * before_back).amax(dim=(1, 2))
      # Leave room for brief balancing movements while either foot is at the bar.
      over_bar = ((feet_forward + feet_radii >= -self.half - .08) & before_back).any(dim=(1, 2))
      turn = (self.robot.heading_w + math.pi / 2).cos()
      lateral = self.robot.root_link_lin_vel_w[:, 0].clamp(-1., 1.)
      yaw_rate = self.robot.root_link_ang_vel_w[:, 2].clamp(-2., 2.)
      sway_weight = torch.where(over_bar, .25, 1.) * self.step_dt
      terms.update(
        clearance=-12. * soft_clearance if self.cfg.clearance else torch.zeros_like(soft_clearance),
        contact=-2. * first_contact.float(),
        center=-.45 * (root[:, 0] / .30).square().clamp(max=4.) * self.step_dt,
        heading=-.60 * (1. - turn) * self.step_dt,
        sway=-(.10 * lateral.square() + .06 * yaw_rate.square()) * sway_weight,
      )
    second_metrics = {}
    if self.cfg.reward_mode in ("second_step", "second_landing"):
      toe_forward = (forward[..., :nfeet] + radii[:, :nfeet]).amax(2)
      entered = (toe_forward >= -self.half) | foot_hits
      lead = toe_forward.masked_fill(~entered, -torch.inf).argmax(1)
      first_entry = (self.first_foot < 0) & entered.any(1) & ~failed
      self.first_foot = torch.where(first_entry, lead, self.first_foot)
      self.approach_speed = torch.where(first_entry, prior_speed, self.approach_speed)
      known = self.first_foot >= 0
      second = (1 - self.first_foot.clamp_min(0))[:, None]
      front = torch.stack([sensor.front for sensor in self.face_sensors], dim=1)
      top = torch.stack([sensor.top for sensor in self.face_sensors], dim=1)
      new_front = front & ~self.front_hit
      self.front_hit |= front
      self.top_supported |= top
      crossed_now = known & new_cross.gather(1, second).squeeze(1) & ~failed
      no_front = ~self.front_hit.gather(1, second).squeeze(1)
      top_now = crossed_now & no_front & self.top_supported.gather(1, second).squeeze(1)
      clean_now = crossed_now & ~(self.foot_touched | self.shin_touched).gather(1, second).squeeze(1)
      self.second_top_cross |= top_now
      self.second_clean_cross |= clean_now
      second_front = known & new_front.gather(1, second).squeeze(1) & ~failed
      terms.update(
        clearance=torch.zeros_like(clearance),
        contact=-self.cfg.second_front_penalty * second_front.float(),
        feet_over=1.5 * (top_now | clean_now).float(),
        landing=6.0 * landed_now.float(),
      )
      second_metrics = {
        "second_top_cross": self.second_top_cross.clone(),
        "second_clean_cross": self.second_clean_cross.clone(),
        "second_front_hit": known & self.front_hit.gather(1, second).squeeze(1),
        "second_qualified_landing": success & (self.second_top_cross | self.second_clean_cross),
      }
      if self.cfg.reward_mode == "second_landing":
        first = self.first_foot.clamp_min(0)[:, None]
        top_touch = torch.stack([sensor.top_touch for sensor in self.face_sensors], dim=1)
        first_front = known & new_front.gather(1, first).squeeze(1) & ~failed
        new_top = top_touch & ~self.top_touched
        first_top = known & new_top.gather(1, first).squeeze(1) & ~failed
        second_top = known & new_top.gather(1, second).squeeze(1) & ~failed
        self.top_touched |= top_touch
        self.second_entered |= known & entered.gather(1, second).squeeze(1)
        first_ground = (self.second_entered & ~self.second_touched_ground
                        & on_ground.gather(1, second).squeeze(1) & ~failed)
        self.second_touched_ground |= first_ground
        foot_clear = ~(self.foot_touched | self.shin_touched).gather(1, second).squeeze(1)
        clean_landing = first_ground & feet_past.gather(1, second).squeeze(1) & foot_clear
        self.second_clean_landed |= clean_landing
        lead_touchdown = (known & ~self.first_touched_ground
                          & on_ground.gather(1, first).squeeze(1) & ~failed)
        self.first_touched_ground |= lead_touchdown
        first_clear = ~(self.foot_touched | self.shin_touched).gather(1, first).squeeze(1)
        first_clean_landing = lead_touchdown & feet_past.gather(1, first).squeeze(1) & first_clear
        self.first_clean_landed |= first_clean_landing
        rear_clear = foot_rear.gather(1, first).squeeze(1) >= self.half + FIRST_LANDING_REAR_MARGIN
        first_safe_landing = first_clean_landing & rear_clear
        self.first_safe_landed |= first_safe_landing
        terms.update(
          feet_over=2. * clean_landing.float(),
          landing=6. * clean.float() + self.cfg.contact_landing_reward * (landed_now & self.touched).float(),
          first_front_contact=-self.cfg.first_front_penalty * first_front.float(),
          first_top_contact=-self.cfg.first_top_penalty * first_top.float(),
          first_safe_landing=self.cfg.first_clean_landing_bonus * first_safe_landing.float(),
          second_top_contact=-self.cfg.second_top_penalty * second_top.float(),
        )
        second_metrics.update(
          first_front_hit=known & self.front_hit.gather(1, first).squeeze(1),
          first_top_touch=known & self.top_touched.gather(1, first).squeeze(1),
          first_top_support=known & self.top_supported.gather(1, first).squeeze(1),
          first_clean_ground_landing=self.first_clean_landed.clone(),
          first_clean_stable_landing=success & self.first_clean_landed,
          first_safe_ground_landing=self.first_safe_landed.clone(),
          second_top_touch=known & self.top_touched.gather(1, second).squeeze(1),
          second_clean_ground_landing=self.second_clean_landed.clone(),
          second_clean_stable_landing=success & self.second_clean_landed,
        )
    terms = {name: torch.where(bad, -4. if name == "fall_or_exit" else 0., value)
             for name, value in terms.items()}
    extras = {
      **second_metrics,
      **({"approach_reached": known, "approach_speed_mps": self.approach_speed.clone()}
         if self.cfg.reward_mode in ("second_step", "second_landing") else {}),
      "time_outs": timeout,
      "reward_terms": terms,
      "clean": landed & ~self.touched,
      "landed": landed,
      "post_walk_completed": success,
      "clean_post_walk": success & ~self.touched,
      "wall_touched": self.wall_touched.clone(),
      "post_wall_touched": self.post_wall_touched.clone(),
      "approach_phase": approach_phase,
      "forward_speed_mps": forward_speed,
      "fallen": fallen,
      "touched": self.touched.clone(),
      "feet_crossed": self.crossed.clone(),
      "both_feet_past": feet_past.all(1),
      "torso_roll_deg": torch.rad2deg(torch.atan2(-gravity[:, 1], -gravity[:, 2])),
      "center_error_m": root[:, 0].abs(),
      "foot_contact": self.foot_touched.clone(),
      "shin_contact": self.shin_touched.clone(),
      "numerical_failure": bad,
      "log": {f"HurdleReward/{name}": value.mean() for name, value in terms.items()},
    }
    extras["log"].update({f"Hurdle/{name}": extras[name].float().mean()
                          for name in ("clean", "landed", "touched", "numerical_failure")})
    extras["log"].update({f"Hurdle/{name}": value.float().mean()
                          for name, value in second_metrics.items()})
    ids = done.nonzero(as_tuple=True)[0]
    obs = self.reset(env_ids=ids) if reset_done and ids.numel() else self.get_observations()
    return obs, sum(terms.values()), done.long(), extras

  def close(self):
    self.env.close()
