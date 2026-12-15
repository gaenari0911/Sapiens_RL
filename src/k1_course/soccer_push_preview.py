"""Capture a small set of complete push episodes from actual PPO storage."""

import json
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO


class SoccerPushPreviewPPO(PPO):
  def __init__(self, *args, preview_directory, locomotion_dt, **kwargs):
    super().__init__(*args, **kwargs)
    if self.normalize_advantage_per_mini_batch:
      raise ValueError("Preview requires rollout-wide advantage normalization")
    self.directory = Path(preview_directory)
    self.directory.mkdir()
    self.locomotion_dt = locomotion_dt
    self.pending = []
    self.samples = [[] for _ in range(min(16, self.storage.num_envs))]
    self.finished = [False] * len(self.samples)
    self.reward_names = None
    self.update_number = 1

  def process_env_step(self, obs, rewards, dones, extras):
    if not all(self.finished):
      terms = extras["reward_terms"]
      if self.reward_names is None:
        self.reward_names = tuple(terms)
      start, end, command = extras["soccer_trace"]
      rows = slice(0, len(self.samples))
      flags = torch.stack((extras["goal_reached"][rows], extras["fallen"][rows],
                           extras["numerical_failure"][rows]), dim=1)
      self.pending.append(torch.cat((start[rows], end[rows], command[rows], flags,
                                    extras["locomotion_steps"][rows, None],
                                    torch.stack([terms[key][rows] for key in self.reward_names], dim=1)), dim=1))
    super().process_env_step(obs, rewards, dones, extras)

  def update(self):
    if self.pending:
      storage = self.storage
      rows = slice(0, len(self.samples))
      telemetry = torch.stack(self.pending).cpu().tolist()
      ppo = torch.cat((storage.advantages[:, rows], storage.rewards[:, rows],
                       storage.dones[:, rows]), dim=2).cpu().tolist()
    losses = super().update()
    if self.pending:
      for batch_step, (step_rows, ppo_rows) in enumerate(zip(telemetry, ppo, strict=True)):
        for row, (trace, targets) in enumerate(zip(step_rows, ppo_rows, strict=True)):
          if self.finished[row]:
            continue
          advantage, reward, done = targets
          terms = dict(zip(self.reward_names, trace[17:], strict=True))
          self.samples[row].append(dict(update=self.update_number, rollout_step=batch_step,
                                        start=trace[:5], end=trace[5:10], command=trace[10:13],
                                        advantage=advantage, reward=reward, reward_terms=terms, seconds=self.locomotion_dt * trace[16]))
          if done:
            goal, fall, failure = trace[13:16]
            status = "goal" if goal else ("fall" if fall else ("numerical reset" if failure else "timeout"))
            file = self.directory / f"push-{row+1:02d}.json"
            file.write_text(json.dumps(dict(group=f"push from an aligned state | {status}",
                                            outcome=status, steps=self.samples[row]), allow_nan=False))
            self.finished[row] = True
      self.pending.clear()
    self.update_number += 1
    return losses
