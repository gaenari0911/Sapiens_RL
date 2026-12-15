"""Draw one trajectory and training-advantage figure per scored episode."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from k1_course.course_cfg import CourseCfg


def plot(path, destination):
  data = json.loads(path.read_text())
  steps = data["steps"]
  advantages = np.array([step["advantage"] for step in steps])
  commands = np.array([step["command"] for step in steps])
  reward = np.array([step["reward"] for step in steps])
  states = np.vstack((steps[0]["start"], [step["end"] for step in steps]))
  xy, ball = states[:, :2], states[:, 3:5]
  elapsed = np.cumsum([0, *(step["seconds"] for step in steps)])
  course = CourseCfg()

  fig = plt.figure(figsize=(13, 7.2), layout="constrained")
  grid = fig.add_gridspec(3, 2, width_ratios=[1, 1.35])
  route = fig.add_subplot(grid[:, 0])
  advantage = fig.add_subplot(grid[0, 1])
  velocity = fig.add_subplot(grid[1, 1], sharex=advantage)
  rewards = fig.add_subplot(grid[2, 1], sharex=advantage)

  limit = max(abs(advantages).max(), .001)
  lines = LineCollection(np.stack((xy[:-1], xy[1:]), axis=1), cmap="RdBu",
                         norm=TwoSlopeNorm(0, -limit, limit), linewidth=2.6)
  lines.set_array(advantages)
  route.add_collection(lines)
  fig.colorbar(lines, ax=route, shrink=.60, pad=.02, label="PPO advantage")
  route.plot(*ball.T, "k--", linewidth=1.3, label="Ball path")
  route.scatter(*xy[0], c="#0c8059", s=48, zorder=4, label="Robot start")
  if data.get("outcome", "goal") == "goal":
    route.scatter(*ball[-1], marker="*", c="#e69c00", s=125, zorder=4, label="Goal scored")
  else:
    route.scatter(*ball[-1], marker="x", c="#232a31", s=55, zorder=4, label="Ball at end")
  route.axhline(course.top_y0, lw=2, color="#7b8086")
  route.axhline(course.top_y1, lw=2, color="#7b8086")
  route.plot(np.array([-1, 1]) * course.goal_width / 2 + course.goal_centre_x,
             [course.top_y1] * 2, lw=4, color="#e69c00")
  for wall in course.fins():
    route.add_patch(Rectangle((wall.x - course.fin_thickness / 2, wall.y0),
                              course.fin_thickness, wall.y1 - wall.y0, color="#7b8086"))
  arrow = np.arange(0, len(xy), max(1, len(xy) // 18))
  route.quiver(*xy[arrow].T, np.cos(states[arrow, 2]), np.sin(states[arrow, 2]),
               angles="xy", scale_units="xy", scale=6, width=.006, color="#24292f", alpha=.65)
  coords = np.vstack((xy, ball))
  route.set(xlim=(coords[:, 0].min() - .4, coords[:, 0].max() + .4),
            ylim=(min(course.top_y0, coords[:, 1].min()) - .15, coords[:, 1].max() + .25),
            aspect="equal", title="Robot and ball trajectory", xlabel="Course x (m)", ylabel="Course y (m)")
  route.legend(loc="lower right", fontsize=8)
  route.grid(alpha=.15)

  advantage.axhline(0, color="#555", linewidth=.8)
  advantage.stairs(advantages, elapsed, color="#374c80")
  advantage.set(ylabel="Advantage", title="Rollout-normalized advantage used in PPO")
  for index, label in enumerate(("Forward m/s", "Lateral m/s", "Yaw rad/s")):
    velocity.stairs(commands[:, index], elapsed, label=label)
  velocity.set(ylabel="Command")
  velocity.legend(ncols=3, fontsize=8, loc="upper left")
  rewards.stairs(reward, elapsed, label="Total PPO reward", color="#222")
  for name in ("soccer_approach", "soccer_alignment", "soccer_push", "soccer_score",
               "soccer_push_ball_progress", "soccer_push_robot_approach", "soccer_push_alignment",
               "soccer_push_heading_progress",
               "soccer_push_lateral_progress", "soccer_push_first_wall", "soccer_push_score"):
    values = [step["reward_terms"].get(name, 0) for step in steps]
    if any(values):
      rewards.stairs(values, elapsed, label=name.removeprefix("soccer_"))
  rewards.set(xlabel="Simulation time (s)", ylabel="Reward")
  rewards.legend(ncols=3, fontsize=8, loc="upper left")
  for ax in (advantage, velocity, rewards):
    for i in range(1, len(steps)):
      if steps[i]["update"] != steps[i - 1]["update"]:
        ax.axvline(elapsed[i], color="#a7aab0", linestyle=":", linewidth=.8)
    ax.grid(axis="y", alpha=.2)
    ax.set_xlim(elapsed[0], elapsed[-1])
  fig.suptitle(f"{path.stem}  |  {data['group'].replace('_', ' ')}  |  "
               f"PPO updates {steps[0]['update']}–{steps[-1]['update']}  |  {elapsed[-1]:.2f} s")
  pending = destination.with_suffix(".tmp")
  fig.savefig(pending, format="png", dpi=145)
  pending.replace(destination)
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path, help="soccer_rollouts folder")
  args = parser.parse_args()
  output = args.directory / "images"
  output.mkdir(exist_ok=True)
  for file in sorted((*args.directory.glob("goal-*.json"), *args.directory.glob("push-*.json"))):
    image = output / file.with_suffix(".png").name
    if not image.exists():
      plot(file, image)
  print(f"{len(list(output.glob('*.png')))} images in {output}")


if __name__ == "__main__":
  main()
