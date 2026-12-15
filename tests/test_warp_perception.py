"""Use CPU Warp to check the CUDA training sensor geometry against native MuJoCo."""

import math

import torch

from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.warp_perception import WarpCoursePerception


def test_batched_course_rays():
  env = NavigationEnv(NavigationCfg(stage="full", num_envs=4))
  try:
    warp = WarpCoursePerception(env.env)
    c = env.course
    fin = c.fins()[0]
    regions = [(c.rough_x0 + 0.65, 0.1, 0.3), (c.L, c.stairs_y0 - 0.3, math.pi/2),
               (fin.x + 0.5, (fin.y0 + fin.y1)/2, math.pi), (0, max(c.low_hurdles) + 0.3, -math.pi/2)]
    pose = torch.tensor(regions)
    for shift in (0, 1):
      pose = pose.roll(shift, 0)
      points = env.env.scene.env_origins + torch.cat((pose[:, :2], torch.full((4, 1), 0.8)), 1)
      expected = env.perception.scan(points, pose[:, 2])
      actual = warp.scan(points, pose[:, 2])
      torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
      print("Warp ray max error [m]", (actual-expected).abs().max().item())
  finally:
    env.close()
