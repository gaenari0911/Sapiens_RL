"""Compare training checkpoints on matched held-out soccer alignment poses."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from export_navigation import checkpoint_actor
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.soccer_alignment import GROUPS


@torch.inference_mode()
def evaluate(env, actor, seed):
  obs = env.reset(seed=seed)
  start = torch.cat((env._position(), env._robot.heading_w[:, None], env._ball_xy()), dim=1)
  group = env.alignment_starts.groups[env.alignment_starts.indices]
  initial_cosine = env.alignment.geometry(env._position())[1]
  succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  active = torch.ones_like(succeeded)
  disturbed, fell = succeeded.clone(), succeeded.clone()
  terminal = start.new_zeros((env.num_envs, 4))
  for _ in range(env.max_episode_length):
    obs, _, done, info = env.step(actor(obs))
    finished = active & done.bool()
    terminal[finished] = info["alignment_stats"][finished]
    succeeded |= finished & info["goal_reached"]
    disturbed |= finished & info["alignment_ball_disturbed"]
    fell |= finished & info["fallen"]
    active &= ~finished
    if not active.any():
      break
  if active.any():
    raise RuntimeError("Some evaluation episodes have no terminal state")

  def report(rows):
    cos, heading, error, behind = terminal[rows].unbind(1)
    success = succeeded[rows]
    return dict(trials=int(rows.sum()), successes=int(success.sum()), disturbed=int(disturbed[rows].sum()),
                falls=int(fell[rows].sum()), initial_cosine_median=round(float(initial_cosine[rows].median()), 5),
                terminal_cosine_median=round(float(cos.median()), 5),
                terminal_cosine_ge_099=int((cos >= .99).sum()),
                terminal_cosine_ge_099_and_behind=int(((cos >= .99) & behind.bool()).sum()),
                success_cosine_min=round(float(cos[success].min()), 5) if success.any() else None,
                success_cosine_median=round(float(cos[success].median()), 5) if success.any() else None,
                terminal_position_error_median=round(float(error.median()), 4),
                terminal_heading_error_deg_median=round(float(heading.clamp(-1, 1).acos().rad2deg().median()), 2))

  return start.cpu(), dict(overall=report(torch.ones_like(active)),
                            groups={name: report(rows) for i, name in enumerate(GROUPS)
                                    if (rows := group == i).any()})


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoints", type=Path, nargs="+")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--seed", type=int, default=952)
  parser.add_argument("--cases", type=int, default=160)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  checkpoints = [torch.load(path, map_location="cpu", weights_only=True) for path in args.checkpoints]
  cfg = NavigationCfg(**checkpoints[0]["infos"]["navigation_cfg"])
  env = NavigationEnv(replace(cfg, num_envs=args.cases, seed=args.seed), device=args.device)
  try:
    starts = None
    results = {}
    for path, checkpoint in zip(args.checkpoints, checkpoints, strict=True):
      actor = checkpoint_actor(checkpoint, cfg, args.device)
      initial, result = evaluate(env, actor, args.seed)
      if starts is not None:
        torch.testing.assert_close(initial, starts, atol=0, rtol=0)
      starts = initial
      results[path.name] = result
      print(path.name, json.dumps(result["overall"]), flush=True)
    args.output.write_text(json.dumps(dict(seed=args.seed, starts=starts.tolist(), results=results), indent=2))
  finally:
    env.close()


if __name__ == "__main__":
  main()
