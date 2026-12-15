"""Render sampled K1 spawn positions and yaw over the actual MuJoCo course."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from k1_course.coverage_spawns import COURSES
from k1_course.navigation_env import NavigationCfg, NavigationEnv


def render(env, rows, size):
  model = env.env.sim.mj_model
  data = mujoco.MjData(model)
  data.qpos[:] = env.env.sim.data.qpos[0].cpu().numpy()
  # Hide the single simulated robot. The overlay represents all sampled poses.
  data.qpos[env.coverage.clearance.root[2]] -= 30
  mujoco.mj_forward(model, data)
  origin = env.env.scene.env_origins[0].cpu().numpy()
  xmin, xmax, ymin, ymax = env.course.bounds()
  camera = mujoco.MjvCamera()
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.orthographic = 1
  camera.elevation, camera.azimuth = -90, 90
  camera.lookat[:] = origin + [(xmin+xmax)/2, (ymin+ymax)/2, 0.]
  span = max(xmax-xmin, ymax-ymin) + .7
  camera.distance = span / (2*np.tan(np.deg2rad(model.vis.global_.fovy)/2))
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, size)
  model.vis.global_.offheight = max(model.vis.global_.offheight, size)
  with mujoco.Renderer(model, height=size, width=size) as renderer:
    renderer.update_scene(data, camera)
    # Set a metre-scale orthographic frustum for both eyes of the mono view.
    views = renderer.scene.camera
    centre = (views[0].pos + views[1].pos) / 2
    for view in views:
      view.pos[:] = centre
      view.orthographic = 1
      view.frustum_top = span / 2
      view.frustum_bottom = -span / 2
      view.frustum_center = 0
    image = Image.fromarray(renderer.render()).convert("RGBA")
    view = views[0]
    right = np.cross(view.forward, view.up)
    delta = np.array([row[1:4] for row in rows]) + origin - view.pos
    vertical_span = view.frustum_top-view.frustum_bottom
    x = ((delta @ right - view.frustum_center) / vertical_span + .5)*size
    y = (view.frustum_top-delta @ view.up)/vertical_span*size
    heading = np.array([row[4] for row in rows])
    directions = np.column_stack((np.cos(heading), np.sin(heading), np.zeros(len(rows))))
    dx = directions @ right
    dy = -directions @ view.up

  if not ((0 <= x).all() and (x < size).all() and (0 <= y).all() and (y < size).all()):
    raise RuntimeError("A sampled spawn lies outside the camera frame")
  overlay = Image.new("RGBA", image.size)
  draw = ImageDraw.Draw(overlay)
  scale = size/4200
  radius, length, head = 2.7*scale, 18*scale, 4.8*scale
  line = (126, 15, 30, 198)
  for px, py, vx, vy in zip(x, y, dx, dy, strict=True):
    end = (px + length*vx, py + length*vy)
    draw.line(((px, py), end), fill=line, width=max(1, round(1.5*scale)))
    draw.polygon((end, (end[0]-head*vx-head*.54*vy, end[1]-head*vy+head*.54*vx),
                  (end[0]-head*vx+head*.54*vy, end[1]-head*vy-head*.54*vx)), fill=line)
  for px, py in zip(x, y, strict=True):
    draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill=(255, 26, 37, 255))
  return Image.alpha_composite(image, overlay).convert("RGB")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--per-course", type=int, default=1000)
  parser.add_argument("--seed", type=int, default=249)
  parser.add_argument("--size", type=int, default=4200)
  args = parser.parse_args()
  if min(args.per_course, args.size) < 1:
    parser.error("sample count and image size must be positive")
  start = perf_counter()
  env = NavigationEnv(NavigationCfg(stage="full", spawn_mode="coverage", seed=args.seed))
  try:
    pool = env.coverage
    pool.reseed(args.seed)
    rows = []
    used_cells = set()
    for _ in range(args.per_course*len(COURSES)):
      cell, _, pose = pool._training_pose()
      rows.append((pool.cells[cell][1].course, *pose))
      used_cells.add(cell)
    counts = Counter(row[0] for row in rows)
    if counts != dict.fromkeys(COURSES, args.per_course):
      raise RuntimeError(f"Unbalanced spawn counts: {counts}")
    image = render(env, rows, args.size)
  finally:
    env.close()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  image.save(args.output)
  with args.output.with_suffix(".csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(("course", "x_m", "y_m", "z_m", "yaw_rad"))
    writer.writerows(rows)
  print(f"{dict(counts)} | {len(used_cells)} cells | {perf_counter()-start:.1f} s | {args.output}")


if __name__ == "__main__":
  main()
