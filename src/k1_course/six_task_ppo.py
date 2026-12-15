"""Inspect six-task labels in RSL-RL storage before each standard PPO update."""

import torch
from rsl_rl.algorithms import PPO

from .six_task_spawns import fixed_task_ids, task_names


class SixTaskPPO(PPO):
  def __init__(self, *args, fixed_task_rows, assignment=None, **kwargs):
    super().__init__(*args, **kwargs)
    self.fixed_task_rows = fixed_task_rows
    self.assignment = assignment or "six-task-transitions"
    self.tasks = task_names(self.assignment)
    self.task_counts = []
    self.soccer_recorder = None

  def process_env_step(self, obs, rewards, dones, extras):
    if self.soccer_recorder is not None:
      self.soccer_recorder.add_step(extras)
    super().process_env_step(obs, rewards, dones, extras)

  def update(self):
    store = self.storage
    labels = store.observations["spawn_task"][:, :, 0].long()
    if store.step != store.num_transitions_per_env or (labels < 0).any() or (labels >= len(self.tasks)).any():
      raise RuntimeError("Incomplete task rollout or invalid training task in PPO storage")
    if self.fixed_task_rows:
      expected = labels.new_tensor(fixed_task_ids(self.assignment, store.num_envs))
      if not torch.equal(labels, expected.expand_as(labels)):
        raise RuntimeError("Task assignment changed within a fixed-quota PPO rollout")
    counts = torch.bincount(labels.flatten(), minlength=len(self.tasks)).tolist()
    if self.soccer_recorder is not None:
      self.soccer_recorder.prepare_update(store)
    losses = super().update()
    if self.soccer_recorder is not None:
      self.soccer_recorder.finish_update()
    report = dict(zip(self.tasks, counts, strict=True))
    self.task_counts.append(report)
    print(f"K1_PPO_TASK_TRANSITIONS {report}", flush=True)
    return losses
