from types import SimpleNamespace
import torch

from k1_course.goal_return import ReturnReward
from k1_course.integration_ppo import command_loss,features,coefficient,to_student


def test_connection_bonuses_and_progress():
  x=torch.tensor([[1.,10.],[1.,10.]])
  c=SimpleNamespace(L=9.3,top_y0=8.7,half_w=.596)
  r=ReturnReward(c,x)
  yaw=torch.zeros(2)
  yes=torch.ones(2,dtype=torch.bool)
  r.reset(torch.arange(2),torch.tensor([True,False]),yaw)
  corner=torch.tensor([[0.,9.4]]*2)
  lane=torch.tensor([[0.,8.6]]*2)
  def step(a,b):return r.step(a,b,yaw,yes,~yes,yes,.02)[1]
  a=step(x,corner)
  assert a['corner_once'].tolist()==[3.,0.]
  assert a['return_distance'][0]>0 and a['return_distance'][1]==0
  assert not step(corner,corner)['corner_once'].any()
  assert step(corner,lane)['lane_once'].tolist()==[5.,0.]
  assert all(not v.any() for v in step(lane,corner).values())
  assert all(not v.any() for v in step(corner,lane).values())


def test_connection_fall_and_wall_no_duplicate():
  c=SimpleNamespace(L=9.3,top_y0=8.7,half_w=.596)
  x=torch.tensor([[1.,10.],[0.,8.8]])
  r=ReturnReward(c,x)
  yaw=torch.zeros(2)
  yes=torch.ones(2,dtype=torch.bool)
  r.reset(torch.arange(2),torch.tensor([True,False]),yaw)
  _,d=r.step(x,x,yaw,yes,yes,yes,.02)
  assert d["return_fall"].tolist()==[-3.,0.]
  torch.testing.assert_close(d["return_wall"],torch.tensor([-.012,0.]))


def test_teacher_control_and_physical_units():
  src=torch.tensor([[2.,.5,-2.],[-1.,-3.,1.]])
  target=to_student(src,.65,1.)
  torch.testing.assert_close(target,torch.tensor([[.65,.5,-1.],[0.,-1.,1.]]))
  a=torch.tensor([[-1.,.5,-3.],[1.,0.,0.]],requires_grad=True)
  loss=command_loss(a,target,torch.tensor([1.,0.]))
  loss.backward()
  assert a.grad[0,0]<0 and a.grad[0,2]==0 and not a.grad[1].any()
  assert command_loss(a,target,torch.zeros(2))==0
  assert coefficient(1,100)==1 and coefficient(81,100)==coefficient(100,100)==0


def test_roles_only_change_appended_features():
  obs=torch.randn(4,29)
  for i in range(4):
    x=features(obs,i)
    assert torch.equal(x[:,:29],obs)
    assert (x[:,29:].sum(1)==int(i!=0)).all()
    if i:assert (x[:,28+i]==1).all()


def test_push_ab_clock_and_gradient():
  from k1_course.integration_ppo import push_start_mask,teacher_weights
  clock=torch.tensor([0,45,50,55,295])
  assert push_start_mask(clock,5).tolist()==[True,True,False,False,False]
  assert coefficient(1,400)==1 and coefficient(321,400)==0
  assert abs(coefficient(320,400)-1/320)<1e-6
  # Regular teacher, early push, late push, unsupervised, masked control.
  early=torch.tensor([0.,1.,0.,0.,1.])
  mask=torch.tensor([1.,1.,1.,0.,0.])
  for decay in (1.,.375,0.):
    for keep in (False,True):
      student=torch.full((5,3),.5,requires_grad=True)
      ref=torch.zeros_like(student)
      loss=command_loss(student,ref,mask,teacher_weights(decay,early,keep))
      loss.backward()
      scales=torch.tensor([decay,1. if keep else decay,decay,0.,0.])
      torch.testing.assert_close(student.grad,scales[:,None].expand(-1,3)/9)

