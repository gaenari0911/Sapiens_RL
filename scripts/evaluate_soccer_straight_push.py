"""Evaluate uninterrupted fixed-speed pushes triggered by the alignment policy."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from export_navigation import checkpoint_actor
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.soccer_alignment import GROUPS
from k1_course.soccer_straight_push import LearnedSoccerPush, SoccerStraightPush


@torch.inference_mode()
def trial(env, actor, seed):
  obs = env.reset(seed=seed)
  start = torch.cat((env._position(), env._robot.heading_w[:, None], env._ball_xy()), dim=1)
  group = env.alignment_starts.groups[env.alignment_starts.indices]
  aligned = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  scored, falls, premature, push_timeout = (torch.zeros_like(aligned) for _ in range(4))
  active = torch.ones_like(aligned)
  wall_contacts = torch.zeros_like(group)
  trigger_stats = torch.zeros(env.num_envs, 4, device=env.device)
  max_push_steps = -(-env.straight_push.budget // env.locomotion_steps)
  for _ in range(env.max_episode_length + max_push_steps + 1):
    obs, _, done, info = env.step(actor(obs))
    triggered = active & info["alignment_for_push"]
    aligned |= triggered
    trigger_stats[triggered] = info["push_alignment_stats"][triggered]
    finished = active & done.bool()
    scored |= finished & info["goal_reached"]
    falls |= finished & info["fallen"]
    premature |= finished & info["alignment_ball_disturbed"]
    push_timeout |= finished & aligned & info["time_outs"]
    wall_contacts += info["push_wall_starts"] * active
    active &= ~finished
    if not active.any():
      break
  if active.any() or (scored & ~aligned).any():
    raise RuntimeError("Invalid push trial termination")
  return dict(seed=seed, starts=start.cpu().tolist(), group=group.cpu().tolist(),
              aligned=aligned.cpu().tolist(), scored=scored.cpu().tolist(), fell=falls.cpu().tolist(),
              premature=premature.cpu().tolist(), push_timeout=push_timeout.cpu().tolist(),
              wall_contacts=wall_contacts.cpu().tolist(), trigger_stats=trigger_stats.cpu().tolist())


def aggregate(trials):
  names = ("aligned", "scored", "fell", "premature", "push_timeout", "wall_contacts")
  reports = {name: {"trials": 0, "wall_hit_trials": 0, "clean_goals": 0, **dict.fromkeys(names, 0)} for name in ("all", *GROUPS)}
  for trial in trials:
    for i, category in enumerate(trial["group"]):
      for name in ("all", GROUPS[category]):
        report = reports[name]
        report["trials"] += 1
        hit = trial["wall_contacts"][i] > 0
        report["wall_hit_trials"] += hit
        report["clean_goals"] += trial["scored"][i] and not hit
        for key in names:
          report[key] += trial[key][i]
  return reports


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--cases", type=int, default=160, help="paired starts from each seed")
  parser.add_argument("--seeds", nargs="+", type=int, default=(953, 1673))
  parser.add_argument("--speeds", nargs="+", type=float, default=(.45, .65))
  parser.add_argument("--push-seconds", type=float, default=6.)
  parser.add_argument("--push-checkpoint", type=Path, help="also evaluate a learned push")
  parser.add_argument("--alignment-cosine", type=float, help="override checkpoint alignment success cosine")
  parser.add_argument("--alignment-heading-deg", type=float, help="override checkpoint facing tolerance")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  cfg = NavigationCfg(**checkpoint["infos"]["navigation_cfg"])
  overrides = {"soccer_align_cosine": args.alignment_cosine,
               "soccer_align_heading_deg": args.alignment_heading_deg}
  cfg = replace(cfg, **{name: value for name, value in overrides.items() if value is not None})
  if cfg.reward_mode != "soccer_align55" or args.cases < 1 or args.push_seconds <= 0:
    parser.error("provide an alignment checkpoint, positive cases and positive push duration")
  if any(not 0 < speed <= .65 for speed in args.speeds):
    parser.error("push speeds must be in (0, 0.65] m/s")
  actor = checkpoint_actor(checkpoint, cfg, args.device)
  push_actor = None
  if args.push_checkpoint:
    push_actor = checkpoint_actor(torch.load(args.push_checkpoint, map_location="cpu", weights_only=True),
                                 cfg, args.device)
  results = {str(speed): [] for speed in args.speeds}
  if push_actor is not None:
    results["learned"] = []
  for seed in args.seeds:
    env = NavigationEnv(replace(cfg, num_envs=args.cases, seed=seed), device=args.device)
    try:
      reference = None
      for speed in results:
        env.straight_push = (LearnedSoccerPush(env, push_actor, args.push_seconds) if speed == "learned"
                             else SoccerStraightPush(env, float(speed), args.push_seconds))
        data = trial(env, actor, seed)
        if reference is not None and (data["starts"], data["group"]) != reference:
          raise RuntimeError("Push speeds did not receive the same starting poses")
        reference = data["starts"], data["group"]
        results[speed].append(data)
        print(seed, speed, aggregate([data])["all"], flush=True)
    finally:
      env.close()
  output = {"checkpoint": str(args.checkpoint), "push_seconds": args.push_seconds,
            "push_checkpoint": str(args.push_checkpoint) if args.push_checkpoint else None,
            "alignment_cosine": cfg.soccer_align_cosine, "alignment_heading_deg": cfg.soccer_align_heading_deg,
            "results": {speed: dict(summary=aggregate(trials), episodes=trials)
                        for speed, trials in results.items()}}
  args.output.write_text(json.dumps(output, indent=2) + "\n")
  for speed, result in output["results"].items():
    print(speed, "TOTAL", result["summary"]["all"], flush=True)


if __name__ == "__main__":
  main()
