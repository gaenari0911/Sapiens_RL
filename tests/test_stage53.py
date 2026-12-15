import torch
from evaluate_integrated_lap import stage_flags,hold_next,cmd_for,actor,SOURCE
from train_stage53 import BASE,FOCUS

def test_phase_handles_scoring_and_repeated_changes():
    cp=torch.tensor([0,1,2,2,2,3,4])
    fins=torch.tensor([0,0,3,4,4,4,4])
    pushed=torch.tensor([0,0,0,0,1,1,1],dtype=torch.bool)
    f=stage_flags(cp,fins,pushed)
    assert f.int().tolist()==[[0,0,0]]*3+[[1,0,0],[0,1,0],[0,0,1],[0,0,1]]
    cmd=cmd_for(torch.full((7,3),1.4),f)
    torch.testing.assert_close(cmd[:,0],torch.tensor([1.,1.,1.,.65,.65,1.,1.]))
    assert (cmd[:,1]<=.25).all() and (cmd[:,2]<=.6).all()
    assert (cmd_for(-cmd,f)[:,0]==0).all()

def test_alignment_hold_geometry_and_wall():
    vals=torch.tensor
    err=vals([.12,.121,.12,.12,.12,.12])
    cos=vals([1.,1.,.989,1.,1.,1.])
    heading=vals([1.,1.,1.,.99,1.,1.])
    behind=vals([True,True,True,True,False,True])
    wall=vals([False]*5+[True])
    held=torch.zeros(6,dtype=torch.long)
    for _ in range(10):
        held=hold_next(held,(err,cos,heading,behind),wall,torch.ones_like(wall))
    assert held.tolist()==[10,0,0,0,0,0]
    assert not hold_next(held,(err,cos,heading,behind),~wall,~wall).any()

def test_quotas_and_checkpoint():
    for counts in [BASE,FOCUS]:
        assert sum(counts[:9])==400 and sum(counts[9:])==100
        assert sum(counts)*32==16000 and sum(counts[:5])%6==0
    assert [b-a for a,b in zip(BASE,FOCUS)]==[0]*9+[-10,-10,20,0,0]
    if (SOURCE/"A_decay_200.pt").exists():
        net=actor(SOURCE/"A_decay_200.pt","cpu")
        torch.testing.assert_close(net({"policy":torch.ones(3,32)}),net({"policy":torch.ones(3,32)}))



def test_linked_score_is_eight_for_both_budgets():
    from linked_course import score_bonus
    kind=torch.tensor([2,3,2,3])
    score=torch.tensor([True,True,False,False])
    total=score_bonus(kind,score)+score.float()+((kind==2)&score).float()
    torch.testing.assert_close(total,torch.tensor([8.,8.,0.,0.]))
