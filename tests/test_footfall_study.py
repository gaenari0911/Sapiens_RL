import torch
from k1_course.footfall_study import FootfallStudy

def test_rewards_and_partial_reset():
  s=FootfallStudy(1,"cpu",None,None)
  bar=torch.zeros(4,dtype=torch.long)
  no=torch.zeros(4,dtype=torch.bool)
  yes=~no
  def tick(x,y,high=.193,first=no,land=no,fail=no):
    gap=torch.tensor([[[x],[y]]]*4)
    z=torch.tensor([[[high],[.0]]]*4)
    return s.reward(bar,gap,z,torch.full((4,),.143),z[:,:,0]<.01,
      torch.zeros((4,2),dtype=torch.bool),first,land,fail)
  tick(.10,.05)
  tick(.04,.06)
  r=tick(-.01,.08)
  assert r['plant'].tolist()==[0.,1.5,1.5,1.5]
  assert r['edge_clearance'].tolist()==[0.,0.,.75,.75]
  assert tick(-.02,.08,first=yes)['clean_extra'].tolist()==[0.,0.,0.,2.]
  assert all(not v.any() for v in tick(-.03,.08,first=yes).values())
  assert tick(-.04,-.02,first=yes,land=yes)['clean_extra'].tolist()==[0.,0.,0.,3.]
  s.clear(torch.tensor([2]))
  tick(.04,.05)
  tick(.02,.05)
  r=tick(-.01,.05,high=.08)
  assert r["edge_clearance"].tolist()==[0.,0.,-.75,0.]
  assert r["plant"].tolist()==[0.,0.,1.5,0.]
  s.clear(torch.arange(4))
  assert all(not v.any() for v in tick(-.01,.05,fail=yes).values())


def test_no_stale_or_simultaneous_placement():
  s=FootfallStudy(1,"cpu",None,None)
  def step(x,y):
    return s.reward(torch.zeros(4,dtype=torch.long),torch.tensor([[[x],[y]]]*4),
      torch.zeros(4,2,1),torch.full((4,),.143),torch.ones(4,2,dtype=torch.bool),
      torch.zeros(4,2,dtype=torch.bool),*[torch.zeros(4,dtype=torch.bool)]*3)
  for _ in range(2):step(.10,.05)
  assert not step(-.01,-.01)["plant"].any()
  s.clear(torch.arange(4))
  assert not step(-.01,.05)["plant"].any()



def test_placement_age_and_equal_spawns():
  s=FootfallStudy(2,"cpu",None,None)
  ids=torch.arange(8)
  s.start(ids)
  samples=s.draws(ids).reshape(4,2,4)
  assert torch.equal(samples,samples[:1].expand_as(samples))
  s.start(ids[::2])
  assert not torch.equal(s.draws(ids[::2]),samples[:,0])
  assert torch.equal(s.draws(ids[1::2]),samples[:,1])
  s.age.fill_(20)
  gap=torch.tensor([[[-.001],[.08]]]*8)
  f=torch.zeros(8,2,dtype=torch.bool)
  r=s.reward(ids*0,gap,torch.ones_like(gap),torch.ones(8)*.143,f,f,*[f[:,0]]*3)
  assert not r['plant'].any()


def test_selection_uses_dev_only_and_requires_repeat(tmp_path):
  import json
  import importlib.util
  from pathlib import Path
  module=Path(__file__).resolve().parents[1]/"scripts"/"evaluate_footfall_study.py"
  spec=importlib.util.spec_from_file_location("study_eval",module)
  ev=importlib.util.module_from_spec(spec)
  spec.loader.exec_module(ev)
  base=dict(n=200,goal_reached=180,fallen=20,foot_clean_finish=11,wall_contact_starts=400,
            abs_roll_deg=2.6,one_switch=200,numerical_failure=0,all_clean_finish=4)
  def arm(clean,**kwargs):
    return dict(base,foot_clean_finish=clean,**kwargs)
  metrics={"base":dict(dev=base,check=base),
           "B_200":dict(dev=arm(35),check=arm(25,fallen=21,goal_reached=179)),
           "C_400":dict(dev=arm(20),check=arm(85)),
           "D_400":dict(dev=arm(50,wall_contact_starts=401),check=arm(80))}
  def choose():
    ev.select(tmp_path,metrics)
    d=json.loads((tmp_path/"selection.json").read_text())
    return d["development"],d["selected"]
  assert choose()==("B_200","base")
  metrics["B_200"]["check"]=arm(12)
  assert choose()==("B_200","B_200")
