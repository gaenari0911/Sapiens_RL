"""Freeze collision-checked CPU evaluation poses for the six-task study."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from evaluate_zigzag_ablation import SEEDS, SOCCER_SUITE, SUITES, WALL_SUITES, reset_suite
from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.six_task_spawns import TASKS, YAW_BANDS, spatial_group

HELD_OUT_SEED = 851643
HELD_OUT_COUNT = 24


def sample_held_out(env):
  rng = np.random.default_rng(HELD_OUT_SEED)
  pool = env.coverage
  groups = {name: defaultdict(list) for name in TASKS}
  centers = {}
  for cell_id, (_, cell) in enumerate(pool.cells):
    task = cell.task.stage
    if task not in groups:
      continue
    center = (np.asarray(cell.low) + cell.high) / 2
    centers[cell_id] = center
    group = spatial_group(cell, env.course)
    groups[task][group].append(cell_id)

  result = {}
  for name, strata in groups.items():
    if not strata or HELD_OUT_COUNT % len(strata):
      raise ValueError(f"Expected evenly divisible spatial groups for {name}: {list(strata)}")
    cases = []
    samples = defaultdict(list)
    candidates = {group: rng.permutation(ids).tolist() for group, ids in strata.items()}
    for i in range(HELD_OUT_COUNT):
      group = tuple(strata)[i % len(strata)]
      yaw = tuple(YAW_BANDS)[i % len(YAW_BANDS)]
      # Advance the yaw band across rounds even when group count is a multiple of three.
      if len(strata) % len(YAW_BANDS) == 0:
        yaw = tuple(YAW_BANDS)[(i + i // len(strata)) % len(YAW_BANDS)]
      used = samples[group]
      # Prefer spatially separated cells, then revisit only when necessary.
      def spacing(cell_id):
        return min((float(np.linalg.norm(centers[cell_id] - centers[j])) for j in used), default=0.)
      for cell_id in sorted(candidates[group], key=spacing, reverse=True):
        _, cell = pool.cells[cell_id]
        reserved = (pool.anchors[cell_id][:2], *pool.reserved.get(cell_id, ()),
                    *(case["xyz_yaw"][:2] for case in cases))
        pose = pool._draw(cell, rng, 96, reserved, yaw_range=YAW_BANDS[yaw])
        if pose is not None:
          used.append(cell_id)
          cases.append(dict(seed=9001+i, cell=cell_id, region=cell.task.name, spatial_group=group,
                            yaw_band=yaw, xyz_yaw=pose))
          break
      else:
        raise RuntimeError(f"No collision-free held-out pose for {name}/{group}/{yaw}")
    result[name] = cases
  return result


def snapshot(env, seeds):
  xy_z = env._position()
  yaw = env._robot.heading_w
  pose = torch.cat((xy_z, yaw[:, None]), dim=1)
  assert pose.isfinite().all()
  qpos = env.env.sim.data.qpos
  digest = hashlib.sha256(qpos.cpu().numpy().tobytes()).hexdigest()
  return digest, [dict(seed=seed, xyz_yaw=row) for seed, row in zip(seeds, pose.tolist(), strict=True)]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  env = NavigationEnv(NavigationCfg(stage="full", spawn_mode="coverage"))
  try:
    held_out = sample_held_out(env)
  finally:
    env.close()
  development = {}
  for name in (*TASKS, *WALL_SUITES):
    stage, budget = ("zigzag", 120) if name in WALL_SUITES else (
      SOCCER_SUITE if name == "soccer" else SUITES[name])
    env = NavigationEnv(NavigationCfg(stage=stage, num_envs=len(SEEDS), max_episode_length=budget,
                                      lap_observations=True, reward_mode="section_v1"))
    try:
      reset_suite(env, name)
      digest, starts = snapshot(env, SEEDS)
      reset_suite(env, name)
      assert snapshot(env, SEEDS)[0] == digest, name
      if name in WALL_SUITES:
        assert env.section_rewards.fin_index.eq(WALL_SUITES.index(name)).all(), name
      development[name] = dict(upper_steps=budget, qpos_sha256_cpu=digest, cases=starts)
    finally:
      env.close()
    if name in WALL_SUITES:
      print(f"Verified {name}: {len(SEEDS)} mirrored development poses", flush=True)
      continue
    cases = held_out[name]
    env = NavigationEnv(NavigationCfg(stage=stage, num_envs=len(cases), max_episode_length=budget,
                                      lap_observations=True, reward_mode="section_v1"))
    try:
      reset_suite(env, name, cases)
      _, actual = snapshot(env, [case["seed"] for case in cases])
      expected = np.array([case["xyz_yaw"] for case in cases])
      poses = np.array([row["xyz_yaw"] for row in actual])
      np.testing.assert_allclose(poses[:, :3], expected[:, :3], rtol=0, atol=1e-5)
      np.testing.assert_allclose(np.sin(poses[:, 3]), np.sin(expected[:, 3]), rtol=0, atol=1e-5)
      np.testing.assert_allclose(np.cos(poses[:, 3]), np.cos(expected[:, 3]), rtol=0, atol=1e-5)
    finally:
      env.close()
    print(f"Verified {name}: {len(SEEDS)} development and {len(cases)} held-out poses", flush=True)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open("x") as file:
    json.dump(dict(held_out_seed=HELD_OUT_SEED, development=development, held_out=held_out), file, indent=2)
    file.write("\n")


if __name__ == "__main__":
  main()
