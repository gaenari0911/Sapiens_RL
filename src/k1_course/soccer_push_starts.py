"""Collect and restore same-world states reached by the frozen alignment policy."""

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp


class SoccerPushStarts:
  def __init__(self, env, per_world):
    self.env = env
    self.capacity = per_world
    sim = env.unwrapped.sim
    self.signature = mujoco.mjtState.mjSTATE_INTEGRATION.value
    width = mujoco.mj_stateSize(sim.mj_model, self.signature)
    self.state = torch.zeros((env.num_envs, width), device=env.device)
    self.mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self.wp_state = wp.from_torch(self.state, dtype=wp.float32)
    self.wp_mask = wp.from_torch(self.mask, dtype=wp.bool)
    self.counts = torch.zeros_like(env.episode_length_buf)
    self.ready = False
    self.banks = {}

  def buffers(self):
    low = self.env.unwrapped
    return {
      "physics": self.state,
      "gait_clock": low.episode_length_buf,
      "command": self.env.last_command,
      "low_actor_input": self.env._low_obs["actor"],
      "last_action": low.action_manager.action,
      "previous_action": low.action_manager.prev_action,
      "previous_previous_action": low.action_manager.prev_prev_action,
    }

  def capture(self, aligned):
    self.mask.copy_(aligned & (self.counts < self.capacity))
    if not self.mask.any():
      return
    sim = self.env.unwrapped.sim
    with wp.ScopedDevice(sim.wp_device):
      mjwarp.get_state(sim.wp_model, sim.wp_data, self.wp_state, self.signature, active=self.wp_mask)
    ids = self.mask.nonzero(as_tuple=True)[0]
    counts = self.counts[ids]
    for name, buffer in self.buffers().items():
      if name not in self.banks:
        self.banks[name] = buffer.new_empty((len(buffer), self.capacity, *buffer.shape[1:]))
      self.banks[name][ids, counts] = buffer[ids]
    self.counts[ids] += 1

  def restore(self, ids):
    sample = (torch.rand(len(ids), device=ids.device) * self.counts[ids]).long()
    for name, buffer in self.buffers().items():
      buffer[ids] = self.banks[name][ids, sample]
    self.mask.zero_()
    self.mask[ids] = True
    sim = self.env.unwrapped.sim
    with wp.ScopedDevice(sim.wp_device):
      mjwarp.set_state(sim.wp_model, sim.wp_data, self.wp_state, self.signature, active=self.wp_mask)
    sim.forward()
    sim.sense()
    self.env.straight_push.started[ids] = True
