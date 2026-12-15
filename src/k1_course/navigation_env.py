"""Hierarchical RSL-RL environment for K1 point goals, sections and the full lap."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_rl_cfg
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from . import POLICY_TASK_ID
from .controller import LocomotionCommand
from .course_cfg import CourseCfg
from .coverage_spawns import CoverageSpawnPool, ROLLOUT_MIXES, SPLIT_SOCCER_MIX, TRACKED_TASK_MIXES, WEIGHTED_TASK_MIX
from .curriculum import CURRICULUM_DIM, SECTION_PHASE, STAGES, CoursePerception, section, task_target
from .env_cfg import make_course_env_cfg
from .lap_timer import LapTimer
from .navigation_policy import (
  COMMAND_LIMITS, LOCOMOTION_STEPS, OBSERVATION_DIM, curriculum_observation,
  point_goal_observation, velocity_command,
)
from .policy import DEFAULT_ONNX, OnnxPolicy
from .section_rewards import REWARD_MODES, SectionRewards, add_hurdle_sensors
from .referee import WALL_SENSOR, RefereeCfg
from .soccer_alignment import SoccerAlignment, SoccerAlignmentStarts
from .soccer_rewards import SoccerRecoveryRewards, SoccerRewards, ball_contact_sensor_cfg
from .six_task_spawns import SixTaskSpawnPool, fixed_task_ids
from .spawns import SPAWN_MODES, SpawnPool


@dataclass(frozen=True)
class NavigationCfg:
  num_envs: int = 1
  seed: int = 0
  goal_xy: tuple[float, float] = (1.5, 0.0)
  goal_radius: float = 0.20
  max_episode_length: int | None = None
  locomotion_onnx: str = str(DEFAULT_ONNX)
  hurdle_onnx: str | None = None
  fixed_hurdle_actor: bool = False
  hurdle_landing_switch: bool = False
  continuous_hurdles: bool = False
  hurdle_lean_guard: bool = True
  hurdle_switch_distance: float = .85
  max_forward_speed: float = COMMAND_LIMITS[0]
  stage: str = "point"
  reward_mode: str | None = None
  spawn_mode: str = "fixed"
  partial_goals: bool = False
  adaptive_spawns: bool = False
  rollout_mix: str | None = None
  lap_observations: bool = False
  zigzag_ablation: str | None = None
  zigzag_exit_waypoint: bool = False
  stairs_heading_reward: bool = False
  soccer_commit_reward: bool = False
  soccer_recovery_reward: bool = False
  soccer_directional_push_reward: bool = False
  hurdle_alignment_reward: bool = False
  hurdle_preparation: bool = False
  soccer_align_position_scale: float = .4
  soccer_align_success_reward: float = 1.
  soccer_align_cosine: float = .98
  soccer_align_heading_deg: float = 20.

  def __post_init__(self):
    if self.reward_mode is None:
      integrated = self.rollout_mix in TRACKED_TASK_MIXES
      object.__setattr__(self, "reward_mode", "course_v2" if integrated else "baseline")


class NavigationEnv(VecEnv):
  """Three upper actions in [-1, 1], held for up to five locomotion steps.

  The single ``policy`` observation group serves both actor and critic. It
  begins with body-frame goal xy, distance, linear/angular velocity, projected
  gravity and previous command. Curriculum actors also receive terrain and task features.
  ``step`` returns post-reset observations and exposes the first terminal
  observation in ``extras["terminal_observation"]`` for rows with ``done``.
  """

  num_actions = len(COMMAND_LIMITS)
  locomotion_steps = LOCOMOTION_STEPS

  def __init__(self, cfg: NavigationCfg | None = None, device: str = "cpu", *, extra_sensors=None, configure_startup=None):
    self.cfg = cfg if cfg is not None else NavigationCfg()
    self.device = torch.device(device)
    self._diagnose_nonfinite = os.environ.get("K1_DIAGNOSE_NONFINITE") == "1"
    self.num_envs = self.cfg.num_envs
    self.stage = self.cfg.stage
    if self.stage not in ("point", *STAGES):
      raise ValueError(f"unknown navigation stage {self.stage}")
    if self.cfg.spawn_mode not in SPAWN_MODES:
      raise ValueError(f"unknown spawn mode {self.cfg.spawn_mode}")
    if self.cfg.spawn_mode != "fixed" and self.stage == "point":
      raise ValueError("sampled spawns require a course stage")
    if self.cfg.partial_goals and self.cfg.spawn_mode == "fixed":
      raise ValueError("partial goals require sampled spawns")
    if self.cfg.adaptive_spawns and self.cfg.spawn_mode != "coverage":
      raise ValueError("adaptive spawns require coverage mode")
    if self.cfg.rollout_mix and (self.cfg.rollout_mix not in ROLLOUT_MIXES or self.stage != "full"
        or self.cfg.spawn_mode != "coverage" or not self.cfg.partial_goals or self.cfg.adaptive_spawns):
      raise ValueError("rollout mix requires full coverage, partial goals and disabled adaptive spawns")
    fixed_task_ids(self.cfg.rollout_mix, self.num_envs)
    self.weighted_tasks = self.cfg.rollout_mix == WEIGHTED_TASK_MIX
    self.split_soccer = self.cfg.rollout_mix == SPLIT_SOCCER_MIX
    if self.split_soccer and not self.cfg.soccer_recovery_reward:
      raise ValueError("split soccer training requires the soccer recovery reward")
    if not all(math.isfinite(value) and value >= 0 for value in (
        self.cfg.soccer_align_position_scale, self.cfg.soccer_align_success_reward)):
      raise ValueError("soccer alignment rewards must be finite and nonnegative")
    if self.cfg.zigzag_exit_waypoint and self.cfg.rollout_mix not in TRACKED_TASK_MIXES:
      raise ValueError("the additional zigzag exit waypoint requires six-task training")
    arm = self.cfg.zigzag_ablation
    if arm is not None and (
        (self.stage, self.cfg.spawn_mode, self.cfg.rollout_mix) != {
          "A": ("zigzag", "fixed", None),
          "B": ("full", "coverage", "zigzag-only"),
          "C": ("full", "coverage", "zigzag-only"),
          "D": ("full", "coverage", "zigzag-history"),
        }.get(arm) or self.cfg.reward_mode != "section_v1" or not self.cfg.lap_observations):
      raise ValueError("invalid zigzag ablation setup")
    self.course = (CourseCfg(rough_x0=5.0, low_hurdle_height=0.0, high_hurdle_height=0.0)
                   if self.stage == "point" else CourseCfg())
    setup = section(self.course, self.stage) if self.stage != "point" else None
    self.max_episode_length = self.cfg.max_episode_length
    if self.max_episode_length is None and self.cfg.reward_mode == "soccer_align55":
      self.max_episode_length = 200
    if self.max_episode_length is None:
      self.max_episode_length = setup.steps if setup else 50
    if self.num_envs < 1 or self.max_episode_length < 1:
      raise ValueError("num_envs and max_episode_length must be positive")
    if (not math.isfinite(self.cfg.goal_radius) or self.cfg.goal_radius <= 0
        or not all(math.isfinite(v) for v in self.cfg.goal_xy)):
      raise ValueError("the goal must be finite and its radius must be positive")

    self._policy = OnnxPolicy(self.cfg.locomotion_onnx, device, batch_locomotion=True)
    low_cfg = make_course_env_cfg(self.course, num_envs=self.num_envs)
    if self.cfg.reward_mode not in REWARD_MODES:
      raise ValueError(f"unknown reward mode {self.cfg.reward_mode}")
    alignment_mode = self.cfg.reward_mode == "soccer_align55"
    if (self.cfg.hurdle_landing_switch or self.cfg.continuous_hurdles) and (
        not self.cfg.hurdle_onnx or self.cfg.fixed_hurdle_actor):
      raise ValueError("landing handoff requires walking and hurdle actors")
    if self.cfg.fixed_hurdle_actor and (not self.cfg.hurdle_onnx or self.stage != "hurdles"):
      raise ValueError("a fixed hurdle actor requires hurdle-only training and its ONNX")
    if self.cfg.hurdle_onnx and (
        self.stage not in ("hurdles", "full") or self.cfg.reward_mode not in ("section_v1", "course_v2")
        or not .30 <= self.cfg.hurdle_switch_distance <= 1.30):
      raise ValueError("hurdle playback requires hurdle section sensors and a switch distance of .30–1.30 m")
    if alignment_mode and (self.stage != "soccer" or self.cfg.spawn_mode != "fixed"):
      raise ValueError("soccer_align55 requires the soccer stage and uses its own kickoff sampler")
    use_sections = self.cfg.reward_mode in ("section_v1", "course_v2")
    if self.cfg.stairs_heading_reward and not use_sections:
      raise ValueError("stairs_heading_reward requires section_v1 or course_v2")
    use_soccer = self.cfg.reward_mode == "course_v2" and self.stage in ("soccer", "full")
    if (self.cfg.soccer_commit_reward or self.cfg.soccer_recovery_reward) and not use_soccer:
      raise ValueError("soccer shaping requires course_v2 and the soccer or full stage")
    if self.cfg.soccer_commit_reward and self.cfg.soccer_recovery_reward:
      raise ValueError("select either soccer_commit_reward or soccer_recovery_reward")
    if self.cfg.soccer_directional_push_reward and not self.cfg.soccer_recovery_reward:
      raise ValueError("soccer_directional_push_reward requires soccer_recovery_reward")
    if self.cfg.hurdle_preparation and (
        self.stage != "hurdles" or self.cfg.fixed_hurdle_actor or not self.cfg.hurdle_onnx
        or not self.cfg.hurdle_alignment_reward or not self.cfg.lap_observations
        or self.cfg.partial_goals or self.cfg.spawn_mode != "diverse"):
      raise ValueError("hurdle preparation requires diverse hurdle starts, lap inputs and two switched policies")
    if self.cfg.hurdle_alignment_reward and (not use_sections or self.stage not in ("full", "hurdles")):
      raise ValueError("hurdle_alignment_reward requires section rewards and the hurdles or full stage")
    if self.cfg.soccer_recovery_reward or alignment_mode:
      low_cfg.scene.sensors += (ball_contact_sensor_cfg(low_cfg.decimation),)
    if use_sections and self.stage in ("full", "hurdles"):
      add_hurdle_sensors(low_cfg, self.course)
      if extra_sensors is not None:
        extra_sensors(low_cfg, self.course)
    if setup:
      pose = low_cfg.events["reset_base"].params["pose_range"]
      for key, center, noise in zip(("x", "y", "yaw"), setup.start, (0.05, 0.05, 0.1), strict=True):
        pose[key] = (center - noise, center + noise)
    low_cfg.seed = self.cfg.seed
    # Goal, fall and timeout are handled after observing each locomotion step.
    low_cfg.terminations.clear()
    low_cfg.rewards.clear()
    if configure_startup is not None:
      configure_startup(low_cfg,self.course)
    self.env = ManagerBasedRlEnv(cfg=low_cfg, device=device)
    self.step_dt = self.locomotion_steps * self.env.step_dt
    self._locomotion_command = LocomotionCommand(self.env, sync_gait_phase=True)
    self._joint_clip = load_rl_cfg(POLICY_TASK_ID).clip_actions
    self._robot = self.env.scene["robot"].data
    self._wall = self.env.scene.sensors[WALL_SENSOR]

    self._env_ids = torch.arange(self.num_envs, device=self.device)
    self.episode_length_buf = torch.zeros_like(self._env_ids)
    self.last_command = torch.zeros(self.num_envs, self.num_actions, device=self.device)
    self._wall_active = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
    if not 0. < self.cfg.max_forward_speed <= 1.5:
      raise ValueError("max_forward_speed must be in (0, 1.5] m/s")
    self._command_limits = torch.tensor((self.cfg.max_forward_speed, *COMMAND_LIMITS[1:]), device=self.device)
    self._goal = torch.tensor(self.cfg.goal_xy, device=self.device)
    self._fall_tilt_cos = math.cos(math.radians(RefereeCfg().fall_tilt_deg))
    self.perception = None
    if setup:
      if self.device.type == "cuda":
        from .warp_perception import WarpCoursePerception

        self.perception = WarpCoursePerception(self.env)
      else:
        self.perception = CoursePerception(self.env)
    self.observation_dim = CURRICULUM_DIM if setup else OBSERVATION_DIM
    self.checkpoints = torch.zeros_like(self._env_ids)
    self.timers = [LapTimer(self.course) for _ in range(self.num_envs)] if self.stage == "full" else []
    self.alignment = SoccerAlignment(self) if alignment_mode else None
    self.alignment_starts = None
    if alignment_mode:
      self.env.reset()
      self.alignment_starts = SoccerAlignmentStarts(self.env, self.course, self.cfg.seed)
      for name in ("reset_base", "reset_ball"):
        event = self.env.event_manager.get_term_cfg(name)
        event.func = getattr(self.alignment_starts, name)
        event.params = {}
    self.spawns = None
    self.coverage = None
    self.six_tasks = None
    if self.cfg.spawn_mode != "fixed":
      self.env.reset()
      if self.cfg.spawn_mode == "coverage":
        if self.cfg.rollout_mix in TRACKED_TASK_MIXES:
          self.six_tasks = SixTaskSpawnPool(self.env, self.course, self.stage, self.cfg.goal_radius,
                                            self.cfg.seed, self.cfg.rollout_mix, self.cfg.zigzag_exit_waypoint)
          self.coverage = self.six_tasks
        else:
          self.coverage = CoverageSpawnPool(self.env, self.course, self.stage, self.cfg.goal_radius,
                                            self.cfg.seed, self.cfg.adaptive_spawns, self.cfg.rollout_mix)
        self.spawns = self.coverage
      else:
        self.spawns = SpawnPool(self.env, self.course, self.stage, self.cfg.goal_radius, self.cfg.seed,
                                preparation=self.cfg.hurdle_preparation)
      event = self.env.event_manager.get_term_cfg("reset_base")
      event.func = self.spawns.reset_base
      event.params = {}
      if self.weighted_tasks or self.split_soccer:
        event = self.env.event_manager.get_term_cfg("reset_ball")
        original, params = event.func, event.params
        event.func = lambda env, ids: self.six_tasks.reset_ball(env, ids, original, params, self.soccer_rewards)
        event.params = {}
    self.zigzag_regions = None
    if arm in ("B", "C", "D"):
      self.zigzag_regions = self.checkpoints.new_tensor(
        [r.stage == "zigzag" for r in self.spawns.regions], dtype=torch.bool)
    self.zigzag_target = self._goal.new_tensor(section(self.course, "zigzag").target)
    self.section_rewards = SectionRewards(self) if use_sections else None
    self.preparation = None
    if self.cfg.hurdle_preparation:
      from .hurdle_preparation import HurdlePreparation
      self.preparation = HurdlePreparation(self)
    self.hurdle_switch = None
    if self.cfg.hurdle_onnx:
      from .hurdle_switch import HurdlePolicySwitch

      self.hurdle_switch = HurdlePolicySwitch(
        self, self.cfg.hurdle_onnx, self.cfg.hurdle_switch_distance, fixed=self.cfg.fixed_hurdle_actor)
    if self.cfg.soccer_recovery_reward:
      self.soccer_rewards = SoccerRecoveryRewards(self)
    else:
      self.soccer_rewards = SoccerRewards(self, self.cfg.soccer_commit_reward) if use_soccer else None
    if self.split_soccer:
      self.soccer_alignment_steps = torch.zeros_like(self.episode_length_buf)
    self.reset()

  def _position(self) -> torch.Tensor:
    return self._robot.root_link_pos_w - self.env.scene.env_origins

  def _wall_contact(self) -> torch.Tensor:
    data = self._wall.data
    found = (data.found > 0).reshape(self.num_envs, -1).any(dim=1)
    # The history covers contacts between the 50 Hz locomotion steps.
    if data.force_history is not None:
      found |= (data.force_history.norm(dim=-1) > 1e-6).reshape(self.num_envs, -1).any(dim=1)
    return found

  def _observe(self) -> torch.Tensor:
    if self.perception is not None:
      if self.cfg.rollout_mix or self.cfg.lap_observations:
        phase = self.checkpoints if self.stage == "full" else torch.full_like(self.checkpoints, SECTION_PHASE[self.stage])
        if self.cfg.hurdle_preparation:
          phase = self.checkpoints
        return curriculum_observation(self.env, self.perception, self.course, "full", phase, self.last_command)
      targets = self.spawns.targets(self._ball_xy()) if self.cfg.partial_goals else None
      return curriculum_observation(self.env, self.perception, self.course, self.stage,
                                    self.checkpoints, self.last_command, targets=targets)
    return point_goal_observation(self._robot, self.env.scene.env_origins, self._goal, self.last_command)

  def _ball_xy(self):
    return (self.env.scene["ball"].data.root_link_pos_w - self.env.scene.env_origins)[:, :2]

  def _distance(self, position):
    if self.stage == "point":
      return (self._goal - position[:, :2]).norm(dim=1)
    if self.cfg.hurdle_preparation:
      return position[:, 1] - self.course.lap_end_y
    ball = self._ball_xy()
    if self.cfg.partial_goals:
      target, soccer = self.spawns.targets(ball)
      if self.weighted_tasks:
        hurdles = self.six_tasks.stage_id[self.spawns.region] == self.six_tasks.tasks.index("hurdles")
        lap_target, _ = task_target(self.course, "full", self.checkpoints, ball)
        target = torch.where(hurdles[:, None], lap_target, target)
    else:
      target, soccer = task_target(self.course, self.stage, self.checkpoints, ball)
    if self.zigzag_regions is not None:
      zigzag = self.zigzag_regions[self.spawns.region]
      target = torch.where(zigzag[:, None], self.zigzag_target, target)
      soccer = soccer & ~zigzag
    if self.soccer_rewards is not None and self.stage == "full" and not self.cfg.partial_goals:
      before_exit = soccer & ~self.soccer_rewards.enabled
      target = torch.where(before_exit[:, None], self.soccer_rewards.exit_goal, target)
      soccer = soccer & ~before_exit
    mouth = ball.new_tensor((self.course.goal_centre_x, self.course.top_y1 + self.course.ball_radius))
    return (target - position[:, :2]).norm(dim=1) + soccer * (mouth - ball).norm(dim=1)

  def _advance_lap(self, position, active, success, missed):
    ball = self._ball_xy().tolist()
    xy = position[:, :2].tolist()
    times = self.env.episode_length_buf.tolist()
    for i in active.nonzero(as_tuple=True)[0].tolist():
      timer = self.timers[i]
      timer.update(times[i] * self.env.step_dt, *xy[i], *ball[i], log=lambda _: None)
      self.checkpoints[i] = timer.checkpoints
      success[i] = timer.status == "finished"
      missed[i] = timer.status == "dnf"

  @property
  def unwrapped(self) -> ManagerBasedRlEnv:
    return self.env

  def _check_finite(self, phase: str, **values: torch.Tensor) -> None:
    invalid = {name: ~torch.isfinite(value) for name, value in values.items()}
    for name, mask in invalid.items():
      if mask.any():
        entries = mask.nonzero()[:8].tolist()
        rows = sorted({entry[0] for entry in entries})
        positions = self._position()[rows].tolist()
        episode_steps = self.episode_length_buf[rows].tolist()
        print(
          f"K1_NONFINITE stage={self.stage} phase={phase} field={name} "
          f"indices={entries} position={positions} episode_steps={episode_steps}",
          flush=True,
        )
        raise FloatingPointError(f"Nonfinite {name} during {phase}")

  def get_observations(self) -> TensorDict:
    policy = self._observe()
    if self._diagnose_nonfinite:
      self._check_finite("upper observation", policy=policy)
    self._last_policy_observation = policy
    groups = {"policy": policy}
    if self.six_tasks is not None:
      pool = self.six_tasks
      groups["spawn_task"] = pool.labels().unsqueeze(1)
    return TensorDict(groups, batch_size=[self.num_envs])

  def reset(self, *, seed: int | None = None, env_ids: torch.Tensor | None = None,
            spawn_case: int | None = None) -> TensorDict:
    ids = self._env_ids if env_ids is None else env_ids
    if spawn_case is not None and (self.spawns is None or not 0 <= spawn_case < len(self.spawns.evaluation)):
      raise ValueError("spawn_case must identify a held-out diverse spawn")
    if self.spawns is not None:
      if seed is not None:
        self.spawns.reseed(seed)
      self.spawns.override = spawn_case
    if self.alignment_starts is not None and seed is not None:
      self.alignment_starts.reseed(seed)
    try:
      self._low_obs, _ = self.env.reset(seed=seed, env_ids=ids)
    finally:
      if self.spawns is not None:
        self.spawns.override = None
    self.episode_length_buf[ids] = 0
    if self.split_soccer:
      self.soccer_alignment_steps[ids] = 0
    if self.coverage is not None:
      self.coverage.record_start(ids)
    self.checkpoints[ids] = 0
    if self.cfg.hurdle_preparation:
      self.preparation.reset(ids)
      self.checkpoints[ids] = 3 + (self._position()[ids, 1] < self.course.cp4_y).long()
    if self.stage == "full":
      positions = self._position()[:, :2].tolist()
      initial_cp = self.checkpoints[ids] if self.spawns is None else self.spawns.cp[self.spawns.region[ids]]
      self.checkpoints[ids] = initial_cp
      for i, cp in zip(ids.tolist(), initial_cp.tolist(), strict=True):
        x, y = positions[i]
        started = self.spawns is not None and (cp > 0 or x >= self.course.start_line_x)
        self.timers[i] = LapTimer(self.course, started=started, status="running" if started else "waiting",
                                  cp_times=[0.] * cp + [None] * (4-cp), goal_scored=cp >= 3)
        self.timers[i].update(0., x, y, *self.course.ball_pos[:2], log=lambda _: None)
    if self.section_rewards is not None:
      self.section_rewards.reset(ids, self._position())
    if self.hurdle_switch is not None:
      self.hurdle_switch.reset(ids)
    if self.soccer_rewards is not None:
      self.soccer_rewards.reset(ids)
    if self.alignment is not None:
      self.alignment.reset(ids)
    if self.straight_push is not None:
      self.straight_push.reset(ids)
    self.last_command[ids] = 0.0
    self._wall_active[ids] = False
    if self.push_starts is not None and self.push_starts.ready:
      self.push_starts.restore(ids)
    self._locomotion_command.apply(self._low_obs, self.last_command)
    return self.get_observations()

  record_soccer_rollouts = False
  straight_push = None
  push_starts = None

  def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    if actions.shape != self.last_command.shape:
      raise ValueError(f"expected actions with shape {tuple(self.last_command.shape)}")
    if self._diagnose_nonfinite:
      self._check_finite("upper action", action=actions)
    command = velocity_command(actions.to(self.last_command), self._command_limits)
    command_change = ((command - self.last_command) / self._command_limits).norm(dim=1)
    self.last_command.copy_(command)
    self.episode_length_buf += 1
    budget = self.max_episode_length
    if self.cfg.partial_goals:
      budget = self.spawns.budget[self.spawns.region].clamp(max=budget)
    zigzag = None
    if self.zigzag_regions is not None:
      zigzag = self.zigzag_regions[self.spawns.region]
      budget = torch.where(zigzag, min(self.max_episode_length, section(self.course, "zigzag").steps), budget)
      initial_fin = self.coverage.fin_task[self.spawns.region]
    at_limit = self.episode_length_buf >= budget

    position = self._position()
    if self.record_soccer_rollouts:
      trace_start = torch.cat((position[:, :2], self._robot.heading_w[:, None], self._ball_xy()), dim=1)
    distance = self._distance(position)
    progress = torch.zeros_like(distance)
    low_steps = torch.zeros_like(self.episode_length_buf)
    wall_starts = torch.zeros_like(low_steps)
    hurdle_mode_walls = torch.zeros_like(low_steps) if self.hurdle_switch is not None else None
    active = torch.ones_like(at_limit)
    reached = torch.zeros_like(active)
    fallen = torch.zeros_like(active)
    numerical_failure = torch.zeros_like(active)
    time_outs = torch.zeros_like(active)
    missed = torch.zeros_like(active)
    cp_before = self.checkpoints.clone()
    terminal = command.new_zeros((self.num_envs, self.observation_dim))

    terminal_xy = command.new_zeros((self.num_envs, 2))

    replaced_goal = torch.zeros_like(active)
    replaced_checkpoint = torch.zeros_like(active)
    section_terms = {}
    if self.cfg.soccer_recovery_reward:
      foot_ball_contacts = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.bool)
    second_fin = torch.zeros_like(active)
    if self.split_soccer:
      alignment_only = self.six_tasks.labels() == self.six_tasks.tasks.index("soccer_align")
    spawn_region = self.spawns.region.clone() if self.spawns is not None else None
    spawn_waypoint = self.spawns.waypoint.clone() if self.spawns is not None else None
    if self.coverage is not None:
      spawn_cell = self.coverage.cell.clone()
      held_out = self.coverage.held_out.clone()
      if self.six_tasks is not None:
        start_yaw = self.six_tasks.start_yaw.clone()
    if self.alignment is not None:
      alignment_stats = torch.zeros(self.num_envs, 4, device=self.device)
      alignment_disturbed = torch.zeros_like(active)
      alignment_group = self.alignment_starts.groups[self.alignment_starts.indices]
    if self.straight_push is not None:
      aligned_now = torch.zeros_like(active)
      align_at_trigger = torch.zeros_like(alignment_stats)
      push_wall_starts = torch.zeros_like(wall_starts)
      first_push_wall = torch.zeros_like(active)
    training_push = self.push_starts is not None and self.push_starts.ready
    if training_push:
      push_ball_progress = torch.zeros_like(progress)
      push_robot_approach = torch.zeros_like(progress)
      push_alignment = torch.zeros_like(progress)
    for substep in range(self.locomotion_steps):
      if training_push:
        push_old_ball = self._ball_xy().clone()
      if self.alignment is not None:
        alignment_previous = self.alignment.geometry(position)
      applied = command * active.unsqueeze(1)
      if self.straight_push is not None:
        applied = self.straight_push.apply(applied, active)
      if self.hurdle_switch is not None:
        applied = self.hurdle_switch.apply(applied, active)
      self._locomotion_command.apply(self._low_obs, applied)
      if self._diagnose_nonfinite:
        phase = f"substep {substep}"
        self._check_finite(f"{phase} before ONNX", low_actor=self._low_obs["actor"])
      joints = (self._policy(self._low_obs) if self.hurdle_switch is None
                else self.hurdle_switch.actions(self._low_obs, self._policy))
      if self._diagnose_nonfinite:
        self._check_finite(f"{phase} after ONNX", joint_actions=joints)
      if self._joint_clip is not None:
        joints = joints.clamp(-self._joint_clip, self._joint_clip)
      self._low_obs, _, _, _, _ = self.env.step(joints)

      previous_position = position
      position = self._position()
      data = self.env.sim.data
      bad = ~(torch.isfinite(data.qpos).all(dim=1) & torch.isfinite(data.qvel).all(dim=1)
              & torch.isfinite(data.qacc).all(dim=1) & torch.isfinite(position).all(dim=1)
              & torch.isfinite(self._low_obs["actor"]).all(dim=1))
      low_steps += active
      if bad.any():
        failed = active & bad
        ids = bad.nonzero(as_tuple=True)[0]
        terminal_xy[failed] = previous_position[failed, :2]
        terminal[failed] = self._last_policy_observation[failed]
        numerical_failure |= failed
        active &= ~bad
        print(
          f"K1_NUMERICAL_RESET stage={self.stage} substep={substep} rows={ids.tolist()} "
          f"episode_steps={self.episode_length_buf[ids].tolist()} "
          f"last_xy={previous_position[ids, :2].tolist()}",
          flush=True,
        )
        # Restore corrupted worlds before the next batched physics step. The
        # usual upper reset below gives ended rows a fresh state to start from.
        # A temporary physics repair is outside the training reset distribution.
        if self.coverage is not None:
          self.coverage.override = 0
        try:
          self._low_obs, _ = self.env.reset(env_ids=ids)
        finally:
          if self.coverage is not None:
            self.coverage.override = None
        position = self._position()
        self._check_finite("numerical recovery", qpos=data.qpos, qvel=data.qvel,
                           qacc=data.qacc, position=position, low_actor=self._low_obs["actor"])
        if not active.any():
          break
      next_distance = self._distance(position)
      legacy_progress = active if self.soccer_rewards is None else active & ~self.soccer_rewards.enabled
      progress += torch.where(legacy_progress, distance - next_distance, 0.0)
      distance = next_distance
      contact = self._wall_contact()
      contact_started = active & contact & ~self._wall_active
      wall_starts += contact_started
      if hurdle_mode_walls is not None:
        hurdle_mode_walls += contact_started & self.hurdle_switch.active
      if self.straight_push is not None:
        push_contact = contact_started & self.straight_push.started
        push_wall_starts += push_contact
        first_push_wall |= push_contact & ~self.straight_push.wall_seen
        self.straight_push.wall_seen |= push_contact
      self._wall_active.copy_(torch.where(active, contact, self._wall_active))

      height = position[:, 2]
      if self.perception is not None:
        ground = height.new_tensor([self.course.ground_height(x, y) for x, y in position[:, :2].tolist()])
        height = height - ground
      down = active & ((height < self.course.fall_height)
                       | (-self._robot.projected_gravity_b[:, 2] < self._fall_tilt_cos))
      if training_push:
        ball_reward, approach_reward, alignment_reward = self.straight_push.progress_reward(
          push_old_ball, self._ball_xy(), previous_position[:, :2], position[:, :2],
          self._robot.heading_w, self.alignment.foot_ball_contact(),
          active & ~down & self.straight_push.started)
        push_ball_progress += ball_reward
        push_robot_approach += approach_reward
        push_alignment += alignment_reward
      goal = active & ~down & (distance <= self.cfg.goal_radius)
      if self.cfg.hurdle_preparation:
        self.checkpoints[active & (position[:, 1] < self.course.cp4_y)] = 4
        goal = active & ~down & (previous_position[:, 1] > self.course.lap_end_y) & (distance <= 0) & (
          position[:, 0].abs() < self.course.half_w + .2)
      if self.alignment is not None:
        aligning = active if self.straight_push is None else active & ~self.straight_push.started
        goal, disturbed, align_terms, current_stats = self.alignment.step(
          alignment_previous, position, aligning, down, contact)
        if self.push_starts is not None and not self.push_starts.ready:
          self.push_starts.capture(goal)
        if self.straight_push is not None:
          aligned_now |= goal
          align_at_trigger = torch.where(goal[:, None], current_stats, align_at_trigger)
          goal = self.straight_push.advance(goal, self._ball_xy(), active, down)
        alignment_disturbed |= disturbed
        alignment_stats = torch.where(active[:, None], current_stats, alignment_stats)
        for key, value in align_terms.items():
          section_terms[key] = section_terms.get(key, 0.) + value
      elif self.cfg.partial_goals or self.stage == "soccer":
        ball = self._ball_xy()
        bx, by = ball.unbind(1)
        scored = active & ~down & (by > self.course.top_y1 + self.course.ball_radius) & (
          (bx - self.course.goal_centre_x).abs() < self.course.goal_width / 2)
        if self.cfg.partial_goals:
          _, soccer = self.spawns.targets(ball)
          lap_section_goal = goal
          subgoal = torch.where(soccer, scored, goal)
          if self.split_soccer:
            subgoal &= ~alignment_only
          if self.weighted_tasks:
            hurdles = self.six_tasks.stage_id[self.spawns.region] == self.six_tasks.tasks.index("hurdles")
            subgoal &= ~hurdles
          if zigzag is not None:
            subgoal &= ~zigzag
          goal = self.spawns.advance(subgoal)
          if zigzag is not None:
            goal = torch.where(zigzag, lap_section_goal, goal)
          spawn_waypoint = torch.where(active, self.spawns.waypoint, spawn_waypoint)
          distance = self._distance(position)
        else:
          goal = scored
      if self.section_rewards is not None:
        second_before = self.section_rewards.fin_index == 1
        for key, value in self.section_rewards.step(previous_position, position, active, down, contact, goal).items():
          if self.cfg.zigzag_ablation == "A":
            continue
          if zigzag is not None and (self.cfg.zigzag_ablation == "B" or key not in ("fin_pass", "fin_clean")):
            value = torch.where(zigzag, 0., value)
          section_terms[key] = section_terms.get(key, 0.) + value
        second_fin |= second_before & (self.section_rewards.fin_index == 2)
      if self.stage == "full":
        lap_goal = torch.zeros_like(goal)
        lap_active = active & ~down
        if self.split_soccer:
          lap_active &= ~alignment_only
        if zigzag is not None:
          lap_active &= ~zigzag
        if self.soccer_rewards is not None:
          was_cp2 = self.checkpoints == 2
        self._advance_lap(position, lap_active, lap_goal, missed)
        goal = ((goal | lap_goal) & ~missed) if self.cfg.partial_goals else lap_goal
        if self.soccer_rewards is None:
          distance = self._distance(position)  # Rebase after advancing the checkpoint.
      if self.soccer_rewards is not None:
        score = goal if self.stage == "soccer" else was_cp2 & (self.checkpoints == 3)
        paid = self.soccer_rewards.enabled & active & ~down & score
        replaced_goal |= paid & goal
        if self.stage == "full":
          replaced_checkpoint |= paid
        options = {"alignment_only": alignment_only} if self.split_soccer else {}
        for key, value in self.soccer_rewards.step(position, active, down, contact, score, **options).items():
          section_terms[key] = section_terms.get(key, 0.) + value
        if self.cfg.soccer_recovery_reward:
          foot_ball_contacts |= self.soccer_rewards.foot_contacts & active[:, None]
        if self.split_soccer:
          settled = self.soccer_rewards.alignment_ready & alignment_only
          self.soccer_alignment_steps = torch.where(settled, self.soccer_alignment_steps + 1, 0)
          goal |= self.soccer_alignment_steps >= math.ceil(.20 / self.env.step_dt)
        distance = self._distance(position)
      terminal_event = missed if self.alignment is None else alignment_disturbed
      expired = at_limit & (substep == self.locomotion_steps - 1)
      if self.straight_push is not None:
        expired = torch.where(self.straight_push.started,
                              self.straight_push.steps >= self.straight_push.budget, expired)
      timeout = active & ~down & ~goal & ~terminal_event & expired
      finished = active & (down | goal | timeout | terminal_event)
      reached |= goal
      fallen |= down
      time_outs |= timeout
      if finished.any():
        terminal_xy[finished] = position[finished, :2]
        terminal[finished] = self._observe()[finished]
        active &= ~finished
        if not active.any():
          break

    goal_reward = (reached & ~replaced_goal).float()
    if self.split_soccer:
      goal_reward = torch.where(alignment_only, goal_reward * self.cfg.soccer_align_success_reward, goal_reward)
    terms = {
      **section_terms,
      "progress": progress,
      "goal": goal_reward,
      "wall_contact": -0.5 * wall_starts,
      "fall": -fallen.float(),
      "numerical_failure": -numerical_failure.float(),
      "time": -0.01 * self.env.step_dt * low_steps,
      "command_change": -0.01 * command_change,
    }
    if self.alignment is not None:
      terms.pop("progress")
      terms.pop("goal")
    if training_push:
      terms = {
        "soccer_push_score": 8.0 * reached,
        "soccer_push_first_wall": -3.0 * first_push_wall,
        "soccer_push_ball_progress": push_ball_progress,
        "soccer_push_robot_approach": push_robot_approach,
        "soccer_push_alignment": push_alignment,
        "numerical_failure": -numerical_failure.float(),
      }
    if self.stage == "full":
      terms["checkpoint"] = (self.checkpoints - cp_before).float() - replaced_checkpoint.float()
      terms["missed_checkpoint"] = -missed.float()
    rewards = sum(terms.values())
    done = ~active
    extras = {
      "reward_terms": terms,
      "log": {f"Navigation/{name}": value.mean() for name, value in terms.items()},
      "goal_reached": reached,
      "fallen": fallen,
      "second_fin_pass": second_fin,
      "numerical_failure": numerical_failure,
      "missed_checkpoint": missed,
      "checkpoints": self.checkpoints.clone(),
      "terminal_xy": terminal_xy,
      "wall_contact_starts": wall_starts,
      "locomotion_steps": low_steps,
      "time_outs": time_outs,
      "terminal_observation": TensorDict({"policy": terminal}, batch_size=[self.num_envs]),
    }
    if self.hurdle_switch is not None:
      extras["hurdle_switch_starts"] = self.hurdle_switch.starts.clone()
      extras["hurdle_mode_wall_starts"] = hurdle_mode_walls
      extras["log"]["Navigation/hurdle_switches"] = self.hurdle_switch.starts.float().mean()
    if self.alignment is not None:
      extras["alignment_stats"] = alignment_stats
      extras["alignment_group"] = alignment_group
      extras["alignment_ball_disturbed"] = alignment_disturbed
      extras["log"]["Alignment/cosine_mean"] = alignment_stats[:, 0].mean()
      extras["log"]["Alignment/goal_rate_per_step"] = reached.float().mean()
    if self.straight_push is not None:
      extras["alignment_for_push"] = aligned_now
      extras["push_alignment_stats"] = align_at_trigger
      extras["push_wall_starts"] = push_wall_starts
    if self.section_rewards is not None:
      extras["fin_index"] = self.section_rewards.fin_index.clone()
      extras["projected_gravity"] = self._robot.projected_gravity_b.clone()
      extras["heading_yaw"] = self._robot.heading_w.clone()
    if self.cfg.soccer_recovery_reward:
      extras["foot_ball_contacts"] = foot_ball_contacts
    if self.stage == "soccer" or self.soccer_rewards is not None:
      extras["ball_xy"] = self._ball_xy().clone()
    if self.spawns is not None:
      extras["spawn_region"] = spawn_region
      extras["spawn_waypoint"] = spawn_waypoint
    if self.coverage is not None:
      end_xy = torch.where(done[:, None], terminal_xy, self._position()[:, :2])
      curriculum_success = reached
      if zigzag is not None:
        curriculum_success = torch.where(zigzag, self.section_rewards.fin_index > initial_fin, reached)
      self.coverage.record_step(spawn_cell, held_out, end_xy, done, reached, numerical_failure,
                                wall_starts, fallen, second_fin, curriculum_success=curriculum_success)
      if self.six_tasks is not None:
        self.six_tasks.record_step_details(spawn_cell, start_yaw, held_out, time_outs, missed)
      extras["spawn_cell"] = spawn_cell
    if self.record_soccer_rollouts:
      trace_end = torch.cat((self._position()[:, :2], self._robot.heading_w[:, None], self._ball_xy()), dim=1)
      extras["soccer_trace"] = (trace_start, trace_end, command)
    ids = done.nonzero(as_tuple=True)[0]
    obs = self.reset(env_ids=ids) if ids.numel() else self.get_observations()
    return obs, rewards, done.long(), extras

  def close(self) -> None:
    self.env.close()
