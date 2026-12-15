"""Boundary and asynchronous reset tests for physical hurdle handoff."""
import math
from types import SimpleNamespace
from unittest.mock import patch

import torch
from k1_course.hurdle_switch import HurdlePolicySwitch


def make_switch(landing=True, continuous=False):
  ids = torch.arange(4)
  pos = torch.zeros(4, 3)
  pos[:, 1] = 7.8
  trailing = torch.full((4,), 8.)
  support = torch.ones(4, 2)
  support[:, 1] = 0.
  sections = SimpleNamespace(hurdle_y=torch.tensor([7.,5.,3.]),
      hurdle_index=ids*0, hurdle_hit=torch.zeros(4,3,dtype=torch.bool),
      feet_ground=SimpleNamespace(data=SimpleNamespace(found=support)),
      foot_bounds=None, _max_extent=lambda bounds, axis: trailing)
  robot = SimpleNamespace(heading_w=torch.full((4,),-math.pi/2),
      root_link_lin_vel_w=torch.tensor([[0.,-.5,0.]]*4),
      projected_gravity_b=torch.tensor([[0.,0.,-1.]]*4))
  env = SimpleNamespace(num_envs=4,checkpoints=ids*0+3,stage="hurdles",_env_ids=ids,
      _position=lambda: pos, _robot=robot, section_rewards=sections, device="cpu",
      cfg=SimpleNamespace(hurdle_landing_switch=landing,hurdle_preparation=False,continuous_hurdles=continuous,hurdle_lean_guard=True),
      course=SimpleNamespace(hurdle_thickness=.10,half_w=.596),
      env=SimpleNamespace(step_dt=.02), last_command=torch.zeros(4,3))
  with patch("k1_course.hurdle_switch.OnnxPolicy") as policy:
    policy.return_value.sess.get_inputs.return_value=[SimpleNamespace(shape=[1,86])]
    policy.return_value.out_width=23
    sw=HurdlePolicySwitch(env,"unused",.85)
  sw.reset(ids)
  return sw, pos, trailing, support


def tick(sw):
  return sw.apply(torch.tensor([[.9,0.,0.]]*4), torch.ones(4,dtype=torch.bool))


def test_physical_landing_and_partial_reset():
  sw,p,tail,support = make_switch()
  assert (tick(sw)[:,0]==.5).all()
  p[:,1]=6.45
  tail[:]=6.85
  tail[0]=6.97
  support[1]=0.
  sw.env._robot.projected_gravity_b[2,2]=-.8
  sw.env._robot.root_link_lin_vel_w[3,2]=.7
  for _ in range(5):
    assert (tick(sw)[:,0]==.5).all()
  assert not sw.landing.index.any()
  tail[0]=6.85
  support[1,1]=1.
  for _ in range(2):
    tick(sw)
  support[1]=0.
  assert tick(sw)[:,0].tolist()==torch.tensor([.9,.5,.5,.5]).tolist()
  assert sw.landing.index.tolist()==[1,0,0,0]
  assert not sw.sections.hurdle_index.any()
  p[1,1]=2.6
  sw.reset(torch.tensor([1]))
  assert sw.landing.index.tolist()==[1,3,0,0]
  assert sw.active.tolist()==[False,False,True,True]
  assert sw.starts.tolist()==[1,0,1,1]
  p[0,1]=5.75
  assert tick(sw)[0,0]==.5
  assert sw.starts[0]==2 and sw.selected[0]==1
  assert not sw.sections.hurdle_index.any()


def test_never_switch_directly_between_bars():
  sw,p,tail,support=make_switch()
  tick(sw)
  p[:,1]=5.72
  tail[:]=6.
  tick(sw)
  tick(sw)
  assert (tick(sw)[:,0]==.9).all()
  assert (tick(sw)[:,0]==.5).all()
  assert (sw.selected==1).all()


def test_legacy_keeps_reward_timing():
  sw,p,tail,support=make_switch(False)
  tick(sw)
  p[:,1]=6.4
  tail[:]=6.6
  for _ in range(5):
    assert (tick(sw)[:,0]==.5).all()
  sw.sections.hurdle_index[:]=1
  assert (tick(sw)[:,0]==.9).all()


def test_continuous_one_entry_and_only_final_release():
  sw,p,tail,support=make_switch(False, True)
  tick(sw)
  sw.elapsed[:] = sw.timeout_steps
  for j,bar in enumerate((7.,5.,3.)):
    assert sw.active.all() and (sw.selected==j).all()
    p[:,1]=bar-.50
    tail[:]=bar-.12
    for _ in range(2):
      assert (tick(sw)[:,0]==.50).all()
    cmd=tick(sw)
    assert (sw.landing.index==j+1).all()
    assert (cmd[:,0]==(.50 if j<2 else .90)).all()
    assert (sw.starts==1).all()
  assert not sw.active.any() and not sw.steering.any()
  assert not sw.sections.hurdle_index.any()
  p[0,1]=7.8
  tail[0]=8.
  sw.reset(torch.tensor([0]))
  tick(sw)
  assert sw.active.tolist()==[True,False,False,False]


def test_continuous_partial_reset_and_no_second_entry():
  sw,p,tail,support=make_switch(False, True)
  p[:,0]=torch.tensor([.18,-.18,.11,.3])
  c=tick(sw)
  assert (c[0,1:]<=0).all() and (c[1,1:]>=0).all()
  assert not c[2,1:].any() and not sw.active[3]
  p[3,0]=0.
  p[3,1]=6.55
  tail[3]=6.9
  for _ in range(3):
    tick(sw)
  p[3,1]=5.72
  tick(sw)
  assert not sw.active[3] and sw.starts[3]==0
  sw.reset(torch.tensor([1,3]))
  assert not sw.steering[1].any() and sw.active[0]
  tick(sw)
  assert sw.active[3] and sw.first[3]==1


def test_continuous_heading_limits_and_final_recovery():
  sw, p, tail, support = make_switch(False, True)
  p[:,0]=torch.tensor([.20,-.20,0.,.10])
  tick(sw)
  p[:,0]=torch.tensor([.35,-.35,0.,.10])
  for _ in range(15):
    c=tick(sw)
    assert (c[:,0]==.5).all() and not c[:,1].any()
  assert -.08 <= c[0,2] < 0 < c[1,2] <= .08
  assert c[2,2] > 0  # Bias correction at x=0 for the measured negative drift.
  sw.landing.index[:]=3
  p[:,1]=2.5
  c=tick(sw)
  assert not sw.active.any() and (c[:,0]==.9).all()
  assert c[0,1]<0<c[1,1] and c[0,2]<0<c[1,2]
  p[:,1]=-.8
  assert not tick(sw)[:,1:].any()
  sw.reset(sw.env._env_ids)
  assert not tick(sw)[:,1:].any()


def test_continuous_does_not_interfere_before_soccer_goal():
  sw,p,tail,support=make_switch(False,True)
  sw.env.stage="full"
  sw.env.checkpoints[:]=2
  for _ in range(10):
    assert torch.equal(tick(sw), torch.tensor([[.9,0.,0.]]*4))
  assert not sw.starts.any()


def test_lean_reduces_turning_without_changing_forward_speed():
  sw,p,tail,support=make_switch(False, True)
  p[:,0]=-.15
  sw.env._robot.projected_gravity_b[:,1]=torch.tensor([0.,.08,.13,-.13])
  c=tick(sw)
  assert (c[:,0]==.5).all() and (c[:,1]==0).all()
  assert c[0,2]>c[1,2]>0 and c[2,2]==c[3,2]==0
