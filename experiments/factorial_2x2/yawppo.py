"""Same loss as IntegrationPPO except for rows with yaw-only control."""
import torch
from k1_course.integration_ppo import IntegrationPPO,command_loss,teacher_weights
def selected_likelihood(mean,std,old_mean,old_std,act,mode):
  # 0 = fixed, 1 = ordinary full action, 2 = yaw alone. The Gaussian is diagonal.
  current=torch.distributions.Normal(mean,std)
  previous=torch.distributions.Normal(old_mean,old_std)
  used=(mode[:,None]==1) | ((mode[:,None]==2) & (torch.arange(3,device=mean.device)==2))
  delta=(current.log_prob(act)-previous.log_prob(act))
  ratio=torch.where(used,delta,0.).sum(1).exp()
  entropy=torch.where(used,current.entropy(),0.).sum(1)
  return ratio,entropy

class TurnPPO(IntegrationPPO):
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
      mode=ob["control"].reshape(-1)
      ratio,entropy_used=selected_likelihood(*self.actor.output_distribution_params,
          *batch.old_distribution_params,batch.actions,mode)
      advantage=batch.advantages.reshape(-1)
      valid=(mode>0).float()
      count=valid.sum().clamp_min(1)
      surrogate=-torch.minimum(ratio*advantage,ratio.clamp(1-self.clip_param,1+self.clip_param)*advantage)
      policy_loss=(surrogate*valid).sum()/count
      entropy=(entropy_used*valid).sum()/count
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


