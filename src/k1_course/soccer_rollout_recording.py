"""Keep scored soccer episodes with the exact rollout-normalized PPO advantages."""

import json

import torch

from .six_task_spawns import fixed_task_ids, task_names


class SoccerRolloutRecorder:
  def __init__(self, directory, env, first_update):
    self.directory = directory
    self.directory.mkdir()
    self.update = first_update
    self.low_dt = env.unwrapped.step_dt
    self.course = env.course
    mix = env.cfg.rollout_mix
    soccer = task_names(mix).index("soccer")
    self.rows = torch.tensor([row for row, label in enumerate(fixed_task_ids(mix, env.num_envs))
                              if label == soccer], device=env.device)
    self.groups = env.six_tasks.cell_groups
    self.episode_steps = [[] for _ in self.rows]
    self.rollout_steps = []
    self.reward_names = None
    self.sequence = 0
    self.completed = []

  def add_step(self, info):
    terms = info["reward_terms"]
    if self.reward_names is None:
      self.reward_names = tuple(terms)
    start, end, command = info["soccer_trace"]
    rows = self.rows
    self.rollout_steps.append(torch.cat((
      start[rows], end[rows], command[rows],
      info["spawn_cell"][rows, None], info["goal_reached"][rows, None],
      info["locomotion_steps"][rows, None],
      torch.stack([terms[name][rows] for name in self.reward_names], dim=1),
    ), dim=1))

  def prepare_update(self, storage):
    if len(self.rollout_steps) != storage.step:
      raise RuntimeError("Soccer trace and PPO storage lengths differ")
    rows = self.rows
    metadata = torch.stack(self.rollout_steps).cpu().tolist()
    ppo = torch.cat((storage.advantages[:, rows], storage.rewards[:, rows],
                     storage.actions[:, rows], storage.dones[:, rows]), dim=2).cpu().tolist()
    for batch_step, (positions, transitions) in enumerate(zip(metadata, ppo, strict=True)):
      for index, (row, transition) in enumerate(zip(positions, transitions, strict=True)):
        advantage, reward, vx, vy, yaw_rate, done = transition
        cell, reached, low_steps = row[13:16]
        terms = dict(zip(self.reward_names, row[16:], strict=True))
        history = self.episode_steps[index]
        history.append(dict(update=self.update, rollout_step=batch_step, start=row[:5], end=row[5:10],
                            command=row[10:13], action=[vx, vy, yaw_rate],
                            advantage=advantage, reward=reward, reward_terms=terms,
                            seconds=self.low_dt * low_steps))
        if done:
          bx, by = row[8:10]
          if reached and self.course.ball_scored(bx, by):
            self.completed.append((index, int(cell), history))
          self.episode_steps[index] = []

  def finish_update(self):
    for index, cell, steps in self.completed:
      self.sequence += 1
      path = self.directory / f"goal-{self.sequence:04d}.json"
      pending = path.with_suffix(".tmp")
      data = dict(env=int(self.rows[index]), cell=cell, group=self.groups[cell], steps=steps)
      pending.write_text(json.dumps(data, allow_nan=False))
      pending.replace(path)
    self.completed.clear()
    self.rollout_steps.clear()
    self.update += 1
