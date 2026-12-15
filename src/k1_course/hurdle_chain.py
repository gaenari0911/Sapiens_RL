"""Lower PPO on the three original low hurdles, from real handoffs and landings."""
import math
import torch
import mujoco_warp as mw
import warp as wp
from mjlab.sensor import ContactMatch, ContactSensorCfg
from .hurdle_env import HurdleEnv, HurdleCfg, HurdleFaceSensorCfg, SIDES
from .navigation_env import NavigationCfg, NavigationEnv
from .navigation_policy import NavigationOnnxPolicy
from .soccer_push_starts import SoccerPushStarts


def add_faces(cfg, course):
  # add_hurdle_sensors binds these secondary names to the original course geoms.
  for i in range(len(course.low_hurdles)):
    bar = ContactMatch("geom", f"low_hurdle_{i}")
    for side in SIDES:
      cfg.scene.sensors += (
        HurdleFaceSensorCfg(name=f"{side}_faces_{i}",
          primary=ContactMatch("body", f"{side}_ankle_roll_link", entity="robot"),
          secondary=bar, fields=("found","force","normal"), num_slots=8),
        ContactSensorCfg(name=f"{side}_shin_{i}",
          primary=ContactMatch("body", f"{side}_knee_link", entity="robot"),
          secondary=bar, fields=("found","force"), reduce="netforce", history_length=cfg.decimation),
      )


def corridor(n, device, prep, seed=7341, train=False, configure=None):
  cfg = NavigationCfg(num_envs=n, seed=seed, stage="hurdles", lap_observations=True,
    reward_mode="course_v2", hurdle_preparation=True, hurdle_alignment_reward=True,
    spawn_mode="diverse", continuous_hurdles=True, hurdle_landing_switch=True,
    hurdle_switch_distance=.50, locomotion_onnx="../policies/k1_stairs.onnx",
    hurdle_onnx=str(prep/"hurdle_batched.onnx"), max_forward_speed=1.)
  nav = NavigationEnv(cfg, device, extra_sensors=add_faces if train else configure)
  sw = nav.hurdle_switch
  # No handcrafted steering during or after the three bars.
  sw._corridor_commands = lambda pos, walk: torch.where(sw.active[:,None], sw._command, walk)
  return nav


@torch.no_grad()
def collect(nav, upper):
  """Store only initial states. No teacher actions or rewards enter PPO storage."""
  sw, pool = nav.hurdle_switch, nav.spawns
  low = nav.env
  origins = low.scene.env_origins
  if not torch.equal(origins, origins[:1].expand_as(origins)):
    raise RuntimeError("cross-row replay requires identical world origins")
  poses = pool.poses[0, nav._env_ids.remainder(pool.poses.shape[1])]
  def corner(env, ids):
    pool._write_reset(env,ids,torch.zeros_like(ids),poses[ids])
  low.event_manager.get_term_cfg("reset_base").func = corner
  actor = NavigationOnnxPolicy(upper, nav.device)
  obs = nav.reset(seed=nav.cfg.seed)
  assert torch.allclose(nav._position()[:,:2], poses[:,:2], atol=1e-4)
  live = torch.ones_like(sw.active)
  stores = [SoccerPushStarts(nav, 1) for _ in range(3)]
  original = sw.apply
  def tap(command, running):
    prev = sw.landing.index.clone()
    applied = original(command, running)
    nav._locomotion_command.apply(nav._low_obs, applied)
    valid = live & running & sw.active
    y = nav._position()[:,1]
    bars = nav.section_rewards.hurdle_y
    stores[0].capture(valid & nav.preparation.entry & (y>bars[0]+nav.course.hurdle_thickness/2))
    for i in (1,2):
      in_gap = ((y<bars[i-1]-nav.course.hurdle_thickness/2) &
                (y>bars[i]+nav.course.hurdle_thickness/2+.25))
      stores[i].capture(valid & (prev == i-1) & (sw.landing.index == i) & in_gap)
    return applied
  sw.apply = tap
  try:
    for i in range(nav.max_episode_length):
      obs, _, done, info = nav.step(actor.actor({"actor": obs["policy"]}))
      if (live & info["numerical_failure"].bool()).any():
        raise RuntimeError("nonfinite state while collecting handoffs")
      live &= ~done.bool() & (stores[2].counts == 0)
      if not live.any():
        break
  finally:
    sw.apply = original
  sizes = [int(s.counts.sum()) for s in stores]
  print("Captured frozen lower entry, bar 1 landing, bar 2 landing:", sizes, flush=True)
  if min(sizes) < max(1, nav.num_envs // 4):
    raise RuntimeError("insufficient real start states")
  bank = {name:torch.cat([s.banks[name][s.counts>0,0] for s in stores])
          for name in stores[0].banks}
  return stores[0], bank, sizes


class Faces:
  def __init__(self, chain, side):
    self.chain = chain
    self.sensors = [chain.env.scene.sensors[f"{side}_faces_{i}"] for i in range(3)]

  def begin_step(self):
    for sensor in self.sensors:
      sensor.begin_step()

  def __getattr__(self, name):
    return self.chain.select([getattr(s,name) for s in self.sensors])


class HurdleChain(HurdleEnv):
  def __init__(self, n, device, prep, seed=41, *, study=None):
    self.study = study
    self.nav = corridor(n, device, prep, train=True)
    self.env, self.course = self.nav.env, self.nav.course
    if study is not None:
      study.prepare(self.nav)
    self.store, self.bank, self.sizes = collect(self.nav, prep/"upper_400.onnx")
    self.cfg = HurdleCfg(num_envs=n, seed=seed, heights=(self.course.low_hurdle_height,),
      site="chain", seconds=14., approach=(.85,1.20), reward_mode="second_landing",
      first_front_penalty=.25, second_front_penalty=.50, second_top_penalty=.25,
      clearance=False)
    self.bars = self.nav.section_rewards.hurdle_y
    rows = torch.arange(n, device=device)
    # Fixed rows keep proportions in PPO even when recovery episodes are shorter.
    rank = (rows+.5)/n if study is None else (study.row+.5)/study.n
    self.group = torch.bucketize(rank, self.bars.new_tensor([.40,.70,.85]))
    self.bar = torch.zeros_like(rows)
    self.hurdle_y = self.bars[self.bar]
    self.furthest = torch.zeros_like(self.hurdle_y)
    self.wall = torch.zeros_like(self.bar, dtype=torch.bool)
    self.recovery = torch.zeros_like(self.bar)
    self.env.event_manager.get_term_cfg("reset_base").func = self._near
    self._initialize(self.cfg)
    self.episode_length_buf = torch.zeros_like(self.ids)  # independent of restored gait clocks
    self.hold_steps = math.ceil(.06/self.step_dt)
    print("rollout rows", torch.bincount(self.group).tolist(), flush=True)

  def _near(self, env, ids):
    pool = self.nav.spawns
    p = pool.poses[1,0].expand(len(ids),-1).clone()
    p[:,0].uniform_(-.10,.10)
    p[:,1].uniform_(.85,1.20)
    p[:,1] += self.bars[0] + self.half
    p[:,3].uniform_(-math.pi/2-.12, -math.pi/2+.12)
    if self.study is not None:
      u = self.study.draws(ids)
      p[:,0] = .20*u[:,0]-.10
      p[:,1] = self.bars[0]+self.half+.85+.35*u[:,1]
      p[:,3] = -math.pi/2-.12+.24*u[:,2]
    pool._write_reset(env, ids, torch.ones_like(ids), p)

  def _face_sensors(self):
    return [Faces(self, side) for side in SIDES]

  def select(self, items):
    return torch.stack(items,1)[self.ids,self.bar]

  def _contact(self, name):
    if name == "hurdle_body":
      return self.select([super(HurdleChain,self)._contact(f"low_hurdle_{i}") for i in range(3)])
    _, side, part = name.split("_")
    if part == "foot":
      return self.select([s.hit for s in self.face_sensors[SIDES.index(side)].sensors])
    return self.select([super(HurdleChain,self)._contact(f"{side}_shin_{i}") for i in range(3)])

  def _clear_bar(self, ids):
    super()._clear_bar(ids)
    if self.study is not None:
      self.study.clear(ids)

  def reset(self, *, seed=None, env_ids=None):
    ids = self.ids if env_ids is None else env_ids
    if self.study is not None:
      self.study.start(ids)
    previous = self.low_obs["actor"].clone() if env_ids is not None else None
    self.low_obs, _ = self.env.reset(seed=seed, env_ids=ids)
    if previous is not None:
      previous[ids] = self.low_obs["actor"][ids]
      self.low_obs["actor"].copy_(previous)
    self.nav._low_obs = self.low_obs
    self.bar[ids] = (self.group[ids]-1).clamp_min(0)
    self.hurdle_y[ids] = self.bars[self.bar[ids]]
    dyn = ids[self.group[ids]!=1]
    if dyn.numel():
      a,b,c = self.sizes
      start = self.bar[dyn]
      u = (torch.rand(len(dyn),device=self.device) if self.study is None
           else self.study.draws(dyn)[:,3])
      sample = (u*start.new_tensor([a,b,c])[start]).long()
      sample += start.new_tensor([0,a,a+b])[start]
      for key, buffer in self.store.buffers().items():
        buffer[dyn] = self.bank[key][sample]
      self.store.mask.zero_()
      self.store.mask[dyn] = True
      sim = self.env.sim
      with wp.ScopedDevice(sim.wp_device):
        mw.set_state(sim.wp_model, sim.wp_data, self.store.wp_state, self.store.signature,
                     active=self.store.wp_mask)
      sim.forward()
      sim.sense()
    self.set_command.apply(self.low_obs, self.command)
    if seed is not None and dyn.numel():
      assert torch.allclose(self.low_obs["actor"][dyn],self.bank["low_actor_input"][sample],atol=1e-5)
      assert torch.isfinite(self.env.sim.data.qpos).all()
      actual = (self.nav._position()[dyn,1,None] < self.bars-self.half).sum(1)
      wrong = actual!=self.bar[dyn]
      if wrong.any():
        raise RuntimeError(f"restore mismatch {dyn[wrong][:10]} target={self.bar[dyn[wrong]][:10]} y={self.nav._position()[dyn[wrong],1][:10]} sample={sample[wrong][:10]}")
    self._clear_bar(ids)
    if self.episode_length_buf is not self.env.episode_length_buf:
      self.episode_length_buf[ids] = 0
    self.wall[ids] = False
    self.furthest[ids] = self.nav._position()[ids,1]
    self.recovery[ids] = (self.bar[ids]>0).long()*20
    return self.get_observations()

  def step(self, actions, *, reset_done=True):
    self.episode_length_buf += 1
    _, _, _, info = super().step(actions,reset_done=False)
    t = info["reward_terms"]
    bad = info["numerical_failure"]
    fail = t["fall_or_exit"] < 0
    landed = info["landed"] & ~fail
    finish = landed & (self.bar==2)
    full = finish & (self.group<2)
    timeout = (self.episode_length_buf >= self.max_episode_length) & ~finish & ~fail
    done = finish | timeout | fail
    pos = self.nav._position()
    x,y = pos[:,0],pos[:,1]
    advance = (self.furthest-y).clamp(0.,.08)
    self.furthest = torch.minimum(self.furthest,y)
    yaw_cos = -self.robot.heading_w.sin()
    tilt = self.robot.projected_gravity_b[:,:2].square().sum(1)
    rate = self.robot.root_link_ang_vel_w[:,:2].square().sum(1).clamp_max(16.)
    wall = self.nav._wall_contact()
    onset = wall & ~self.wall
    self.wall.copy_(wall)
    self.recovery = torch.where(landed,20,(self.recovery-1).clamp_min(0))
    dt = self.step_dt
    t.update(
      center=.75*advance*torch.exp(-(x/.16).square()),
      heading=.50*advance*yaw_cos,
      balance=-(3.*tilt+.035*rate)*dt,
      wall=-.50*onset.float()-.60*wall.float()*dt,
      recover=-(self.recovery>0).float()*(5.*tilt+.06*rate)*dt,
      three_bars=3.*full.float())
    for key in ("center","heading","balance","wall","recover","three_bars"):
      t[key] = torch.where(bad,0.,t[key])
    if self.study is not None:
      t.update(self.study.compute(self,info,fail))
    info["time_outs"] = timeout
    info["log"].update({f"HurdleReward/{k}":v.mean() for k,v in t.items()})
    info["log"].update({f"Chain/{k}":v.float().mean() for k,v in
      dict(three=full,finish=finish,fail=fail,wall_start=onset,x=x.abs(),roll=info["torso_roll_deg"].abs()).items()})
    passed = (landed & ~done).nonzero(as_tuple=True)[0]
    if passed.numel():
      self.bar[passed] += 1
      self.hurdle_y[passed] = self.bars[self.bar[passed]]
      self._clear_bar(passed)
    ids = done.nonzero(as_tuple=True)[0]
    obs = self.reset(env_ids=ids) if reset_done and ids.numel() else self.get_observations()
    return obs, sum(t.values()), done.long(), info

