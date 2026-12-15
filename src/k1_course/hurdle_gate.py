"""Optional upper Bernoulli branch. The velocity actor and lower actors stay fixed."""
import torch
from torch import nn
from torch.distributions import Bernoulli, kl_divergence
from tensordict import TensorDict
from rsl_rl.modules.distribution import Distribution
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.algorithms import PPO

FEATURES = ("gap", "lateral", "sin_yaw", "cos_yaw", "south", "side", "vertical",
            "lean_x", "lean_y", "roll_rate", "pitch_rate", "yaw_rate",
            "phase_1", "phase_2", "height")


def observe_gate(e):
  sw = e.hurdle_switch
  r = e._robot
  pos = e._position()
  gap = pos[:,1] - e.section_rewards.hurdle_y[0] - e.course.hurdle_thickness/2
  # Only the first approach offers a choice. Missing it keeps walking enabled.
  valid = ((sw.starts == 0) & ~sw.active & (sw.landing.index == 0) &
           (e.checkpoints == 3) & (pos[:,0].abs() < e.course.half_w) &
           (gap > 0.) & (gap <= 1.30))
  vx,vy,vz = r.root_link_lin_vel_w.unbind(1)
  phase = e._low_obs["actor"][:,e._locomotion_command.phase_slice]
  ax,ay,az = r.root_link_ang_vel_w.unbind(1)
  g = r.projected_gravity_b
  x = torch.stack(((gap-.5)/.20, pos[:,0]/.15, r.heading_w.cos()/.25, -r.heading_w.sin(),
                   (-vy-.5)/.35, vx/.25, vz/.3, g[:,0]/.1, g[:,1]/.1, ax,ay,az,
                   phase[:,0],phase[:,1], torch.full_like(gap,e.course.low_hurdle_height/.143)),1)
  return x.clamp(-5,5), valid, gap


class ModeDistribution(Distribution):
  def update(self, mlp_output):
    self.dist = Bernoulli(logits=mlp_output,validate_args=False)

  def sample(self):
    return self.dist.sample()

  def deterministic_output(self, mlp_output):
    return mlp_output.sigmoid()

  def as_deterministic_output_module(self):
    return nn.Sigmoid()

  input_dim = property(lambda self: 1)
  mean = property(lambda self: self.dist.probs)
  std = property(lambda self: self.dist.stddev)
  entropy = property(lambda self: self.dist.entropy().sum(-1))
  params = property(lambda self: (self.dist.logits,))

  def log_prob(self, actions):
    return self.dist.log_prob(actions).sum(-1)

  def kl_divergence(self, old_params, new_params):
    return kl_divergence(Bernoulli(logits=old_params[0]),Bernoulli(logits=new_params[0])).sum(-1)


class ModeLogit(nn.Module):
  """A trainable warm start at 50 cm plus a posture-dependent correction."""
  def __init__(self):
    super().__init__()
    self.linear = nn.Linear(len(FEATURES),1)
    self.body = nn.Sequential(nn.Linear(len(FEATURES),32),nn.ELU(),nn.Linear(32,32),
                              nn.ELU(),nn.Linear(32,1))
    with torch.no_grad():
      self.linear.weight.zero_()
      self.linear.weight[0,0] = -3.
      self.linear.bias.zero_()
      self.body[-1].weight.zero_()
      self.body[-1].bias.zero_()

  def forward(self,x):
    return self.linear(x)+self.body(x)


def batch(x):
  return TensorDict({"gate":x},batch_size=[len(x)])


def make_ppo(device):
  obs = batch(torch.zeros(1,len(FEATURES),device=device))
  groups = {"actor":["gate"],"critic":["gate"]}
  actor = MLPModel(obs,groups,"actor",1,(32,32),
                   distribution_cfg={"class_name":"k1_course.hurdle_gate:ModeDistribution"})
  actor.mlp = ModeLogit()
  critic = MLPModel(obs,groups,"critic",1,(64,64))
  return PPO(actor,critic,RolloutStorage("rl",1,1,obs,(1,),device),device=device,
             learning_rate=.0025, schedule="fixed", num_learning_epochs=5, num_mini_batches=1,
             entropy_coef=.005, clip_param=.20, value_loss_coef=.5, use_clipped_value_loss=False)


def update(alg, x, action, logit, returns):
  """Compact only genuine decisions, retaining the full subsequent episode return."""
  obs = batch(x)
  n = len(x)
  assert n > 1 and x.shape==(n,len(FEATURES))
  assert action.shape==logit.shape==(n,1) and returns.shape==(n,)
  assert torch.isfinite(x).all() and torch.isfinite(returns).all()
  alg.storage = RolloutStorage("rl",n,1,obs,(1,),alg.device)
  rec = RolloutStorage.Transition()
  rec.observations = obs
  rec.actions = action
  rec.distribution_params = (logit,)
  rec.actions_log_prob = Bernoulli(logits=logit).log_prob(action).sum(-1)
  rec.dones = torch.ones_like(returns,dtype=torch.bool)
  rec.rewards = returns
  with torch.no_grad():
    torch.testing.assert_close(alg.actor.mlp(x),logit,atol=2.e-5,rtol=1.e-5)
    rec.values = alg.critic(obs)
    alg.storage.add_transition(rec)
    # Each compact record already contains its discounted Monte Carlo target.
    alg.compute_returns(obs)
  # Choose an exact divisor so the shuffled sampler never drops decisions.
  alg.num_mini_batches = next(k for k in (4,3,2,1) if n%k==0 and n>=k*64 or k==1)
  losses = alg.update()
  with torch.no_grad():
    new = alg.actor.mlp(x)
    losses["kl"] = float(alg.actor.distribution.kl_divergence((logit,),(new,)).mean())
    losses["logit_change"] = float((new-logit).abs().mean())
    if not torch.isfinite(new).all():
      raise RuntimeError("invalid probabilities")
  return losses


def install_eval(e,arm,output,updates):
  models = [torch.jit.load(str(output/f"gate_{k}.jit"),map_location=e.device).eval() for k in updates]
  sw = e.hurdle_switch
  sw.mode_rows = arm>=2
  sw.mode_request = torch.zeros_like(sw.active)
  step = e.step
  def evaluate(actions):
    x,valid,_ = observe_gate(e)
    sw.mode_request.zero_()
    for j,m in enumerate(models,2):
      idx = (arm==j) & valid
      sw.mode_request |= idx & (m(x).flatten()>=.5)
    return step(actions)
  e.step = evaluate

