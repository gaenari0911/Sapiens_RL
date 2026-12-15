"""Summarize the five-start deterministic evaluations and rank screening candidates."""

import argparse
import json
from pathlib import Path

SUITES = ("zigzag", "fin_2", "flat", "rough", "corner", "stairs")


def summary(folder, arm, iteration):
  result = {}
  for suite in SUITES:
    path = folder / f"{suite}-{arm}-model_{iteration}.json"
    episodes = json.loads(path.read_text())["episodes"]
    result[suite] = {
      "attempts": len(episodes),
      "successes": sum(r["status"] == "success" for r in episodes),
      "approaches_second_fin": sum(r["second_fin_approach"] for r in episodes),
      "passes_second_fin": sum(r["second_fin_pass"] for r in episodes),
      "clean_second_fin_passes": sum(r["second_fin_clean"] for r in episodes),
      "contact_episodes": sum(r["contact_starts"] > 0 for r in episodes),
      "contact_starts": sum(r["contact_starts"] for r in episodes),
      "falls": sum(r["status"] == "fall" for r in episodes),
      "numerical_failures": sum(r["status"] == "numerical_failure" for r in episodes),
    }
  return result


def rank(metrics):
  zigzag = metrics["zigzag"]
  wall = metrics["fin_2"]
  return (
    -sum(m["numerical_failures"] for m in metrics.values()),
    zigzag["successes"], zigzag["passes_second_fin"], wall["passes_second_fin"],
    zigzag["clean_second_fin_passes"] + wall["clean_second_fin_passes"],
    sum(metrics[s]["successes"] for s in ("flat", "rough", "corner", "stairs")),
    -sum(m["falls"] for m in metrics.values()),
    -zigzag["contact_starts"]-wall["contact_starts"],
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("evaluation", type=Path)
  parser.add_argument("--iteration", type=int, default=99)
  parser.add_argument("--arms", nargs="+", default=["A", "B", "C", "D"])
  args = parser.parse_args()
  results = {arm: summary(args.evaluation, arm, args.iteration) for arm in args.arms}
  candidates = [arm for arm in args.arms if arm != "A"]
  candidate = max(candidates, key=lambda arm: rank(results[arm]))
  print(json.dumps(dict(candidate=candidate, iteration=args.iteration, metrics=results), indent=2))


if __name__ == "__main__":
  main()
