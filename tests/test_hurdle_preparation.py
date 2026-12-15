import math
from types import SimpleNamespace

import torch

from k1_course.hurdle_preparation import HurdlePreparation, quality


def test_pose_and_speed_scores():
  x = torch.tensor([0., .12, .24])
  c, h, s = quality(x, x, torch.tensor([.35, .5, .85]))
  assert c[0] == h[0] == s[0] == s[1] == 1
  assert c[0] > c[1] > c[2] and h[0] > h[1] > h[2] and s[2] < .1


def test_preparation_transfers_once_then_recovers_on_progress():
  mask = torch.ones(2, dtype=torch.bool)
  off = ~mask
  env = SimpleNamespace(checkpoints=mask.long(), env=SimpleNamespace(step_dt=.02),
                        cfg=SimpleNamespace(hurdle_switch_distance=.85),
                        hurdle_switch=SimpleNamespace(active=mask),
                        _robot=SimpleNamespace(heading_w=torch.full((2,), -math.pi/2),
                                               root_link_lin_vel_w=torch.tensor([[0.,-.45,0.]]*2)))
  prep = HurdlePreparation(env)
  pos = torch.zeros(2,3)
  prep.before(pos, mask, torch.full((2,), .84), mask)
  terms = prep.step(pos, mask.float(), off, mask, torch.tensor([False, True]))
  assert terms["handoff_speed"].tolist()[0] > 0 and terms["handoff_pose"][1] == 0
  assert terms["approach_pose"].sum() == 0
  prep.before(pos, off, torch.full((2,), -.4), mask)
  assert not sum(prep.step(pos,mask.float(),mask,mask,off).values()).any()
  env.hurdle_switch.active = off
  prep.reset(torch.tensor([1]))
  assert prep.remaining.tolist() == [50, 0]
  assert not sum(prep.step(pos, off.float(), off,mask,off).values()).any()
  assert prep.step(pos,mask.float(),off,mask,off)["recovery_pose"].tolist() == [1.5,0.]
  for _ in range(48):
    prep.step(pos,mask.float(),off,mask,off)
  assert not prep.step(pos,mask.float(),off,mask,off)["recovery_pose"].any()
