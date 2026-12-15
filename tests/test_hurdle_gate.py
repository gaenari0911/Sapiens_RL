import torch
from k1_course.hurdle_gate import FEATURES, make_ppo, update, batch
from test_hurdle_switch import make_switch, tick


def test_mode_ratio_and_ppo_gradient():
  torch.manual_seed(42)
  alg = make_ppo("cpu")
  x = torch.zeros(256,len(FEATURES))
  x[:,0] = torch.linspace(-.4,.4,len(x))
  with torch.no_grad():
    old = alg.actor.mlp(x)
    a = alg.actor(batch(x),stochastic_output=True)
    lp = alg.actor.get_output_log_prob(a)
    p = alg.actor(batch(x))
    torch.testing.assert_close(lp,torch.where(a.bool(),p,1-p).log().flatten())
  loss = update(alg,x,a,old,2*a.flatten()-1)
  assert loss["logit_change"] > 0
  assert (alg.actor(batch(x))>p).all()


def test_no_rule_fallback_and_no_retrigger():
  sw,p,tail,support = make_switch(continuous=True)
  sw._corridor_commands = lambda pos,walk: torch.where(sw.active[:,None],sw._command,walk)
  sw.mode_rows = torch.tensor([True,True,True,False])
  sw.mode_request = torch.tensor([True,False,False,False])
  p[0,1]=8.14
  tick(sw)
  assert sw.active.tolist()==[True,False,False,True]
  assert not sw.mode_request.any()
  tick(sw)
  assert sw.active.tolist()==[True,False,False,True]
  for y in (6.6,4.6,2.6):
    p[:,1]=y
    tail[:]=y
    for _ in range(3):
      tick(sw)
    if y>3:
      assert sw.active[0]
  assert not sw.active.any()
  sw.mode_request.fill_(True)
  tick(sw)
  assert sw.starts.tolist()==[1,0,0,1]
  sw.reset(torch.tensor([0,1]))
  assert sw.starts.tolist()==[0,0,0,1]

