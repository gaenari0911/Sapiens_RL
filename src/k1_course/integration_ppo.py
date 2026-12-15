"""On-policy multi-teacher warm-up for the shared velocity policy (stage 5-2)."""
import torch
from torch.nn import functional as F
from tensordict import TensorDict
from rsl_rl.algorithms import PPO


def features(obs,role):
  """Extend the 29 physical observations: alignment, pushing, post-score."""
  tags=obs.new_zeros((len(obs),3))
  if role:
    tags[:,role-1]=1
  return torch.cat([obs,tags],1)


def initialize(model,source):
  """Exactly preserve output on all old inputs; extra flags start at zero weight."""
  dst=model.state_dict()
  assert set(dst)==set(source)
  for key,x in source.items():
    if x.shape==dst[key].shape:
      dst[key].copy_(x)
    else:
      assert key in ("mlp.0.weight","obs_normalizer._mean","obs_normalizer._var","obs_normalizer._std")
      assert x.shape[-1]==29 and dst[key].shape[-1]==32
      dst[key][...,:29].copy_(x)
      dst[key][...,29:].fill_(float(key.endswith(("_std","_var"))))
  model.load_state_dict(dst)


def coefficient(i,n,initial=1.0):
  return initial*max(0.,1.-(i-1)/max(1,int(.8*n)))


def to_student(mean,teacher_limit,student_limit):
  out=mean.clamp(-1,1)
  out[:,0]=out[:,0].clamp_min(0)*(teacher_limit/student_limit)
  return out


def command_loss(mean,reference,mask,weights=1.):
  """MSE in normalized velocity coordinates. Ignore matching saturated commands."""
  low=mean.new_tensor([0.,-1.,-1.])
  delta=mean-reference
  same=((mean<=low)&(reference<=low)) | ((mean>=1.)&(reference>=1.))
  error=torch.where(same,0.,delta).square().mean(-1)
  return (error*mask*weights).sum()/mask.sum().clamp_min(1)


def teacher_weights(decay,early,keep_start):
  # Per-transition weighting. Never renormalize by the sum of weights.
  return decay + (1.-decay)*early if keep_start else decay


def push_start_mask(low_steps,steps_per_command):
  # The physical push clock survives PPO rollout boundaries and resets per world.
  return low_steps < 10*steps_per_command


class IntegrationPPO(PPO):
  """RSL-RL 5.0.1 feed-forward PPO, fixed LR, with optional actor supervision."""
  weight=0.
  keep_start=False

  def update(self):
    assert not (self.actor.is_recurrent or self.critic.is_recurrent or self.rnd or self.symmetry
                or self.is_multi_gpu or self.normalize_advantage_per_mini_batch)
    assert self.schedule=="fixed" and self.use_clipped_value_loss
    st=self.storage
    assert st.step==st.num_transitions_per_env and st.step*st.num_envs%self.num_mini_batches==0
    logs=[]
    for batch in st.mini_batch_generator(self.num_mini_batches,self.num_learning_epochs):
      ob=batch.observations
      self.actor(ob,stochastic_output=True)
      logp=self.actor.get_output_log_prob(batch.actions).reshape(-1)
      ratio=(logp-batch.old_actions_log_prob.reshape(-1)).exp()
      advantage=batch.advantages.reshape(-1)
      valid=ob["control"].reshape(-1)
      count=valid.sum().clamp_min(1)
      surrogate=-torch.minimum(ratio*advantage,ratio.clamp(1-self.clip_param,1+self.clip_param)*advantage)
      policy_loss=(surrogate*valid).sum()/count
      entropy=(self.actor.output_entropy.reshape(-1)*valid).sum()/count
      values=self.critic(ob)
      clipped=batch.values+(values-batch.values).clamp(-self.clip_param,self.clip_param)
      value_loss=torch.maximum((values-batch.returns).square(),(clipped-batch.returns).square()).mean()
      extra=command_loss(self.actor.output_mean,ob["reference"],valid*ob["teach"].reshape(-1))
      loss=policy_loss+self.value_loss_coef*value_loss-self.entropy_coef*entropy
      if self.keep_start:
        weights=teacher_weights(self.weight,ob["early"].flatten(),True)
        loss=loss+command_loss(self.actor.output_mean,ob["reference"],valid*ob["teach"].flatten(),weights)
      elif self.weight:
        loss=loss+self.weight*extra
      self.optimizer.zero_grad()
      loss.backward()
      for net in (self.actor,self.critic):
        torch.nn.utils.clip_grad_norm_(net.parameters(),self.max_grad_norm,error_if_nonfinite=True)
      self.optimizer.step()
      logs.append(torch.stack([x.detach() for x in (policy_loss,value_loss,entropy,extra,loss)]))
    st.clear()
    totals=torch.stack(logs).mean(0)
    assert torch.isfinite(totals).all()
    return dict(zip(("surrogate","value","entropy","teacher_mse","total"),totals.tolist()))

