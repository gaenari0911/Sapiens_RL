"""Factorial online continuation, independently executed for each arm."""
import time, json, hashlib, sys, os
from types import SimpleNamespace
from copy import deepcopy
from common import *
from yawppo import TurnPPO
from refine import Mixed,NAMES,MjlabOnPolicyRunner,actor
from k1_course.integration_ppo import to_student
COUNTS=[40,40,40,128,40,20,20,0,120,0,22,0,30,0]
LR=0.000006
SEED=53041
def install_stairs(e):
    # Called at 50Hz after physics. Only new distance earns a bonus.
    original=e.section_rewards.step
    c=e.course
    def step(old,pos,active,down,wall,goal):
        before=e.section_rewards.stairs_furthest_y.clone()
        result=original(old,pos,active,down,wall,goal)
        x,y,z=pos.unbind(1)
        end=c.stairs_top_y[1]
        start=c.stairs_y0-.30
        zone=(active & ~down & (e.checkpoints==1) & ((x-c.L).abs()<c.half_w)
              & (y>=start) & (y<end))
        rise=((y-c.stairs_y0)/c.step_tread).floor().add(1).clamp(0,c.num_steps)
        clearance=z-rise*c.step_height
        gravity=e._robot.projected_gravity_b
        angle=(-gravity[:,2]).clamp(-1.,1.).acos().rad2deg()
        rate=e._robot.root_link_ang_vel_b[:,:2].norm(dim=1)
        low=((.57-clearance)/.12).clamp(0,1)
        lean=((angle-6)/14).clamp(0,1)
        shake=((rate-1.5)/3).clamp(0,1)
        progress=(y-torch.maximum(before,old[:,1]).clamp_min(start)).clamp(0,.06)
        healthy=(1-low)*(1-lean)*(~wall)
        result["stable_ascent"]=zone*(.35*progress*healthy-e.env.step_dt*(.55*low+.30*lean+.15*shake))
        return result
    e.section_rewards.step=step

class Frozen:
    def __init__(self,net):
        self.net=net
    @torch.no_grad()
    def apply(self,batch):
        batch['reference'].copy_(to_student(self.net(batch),1.,1.))
        batch['teach'].fill_(1.)
        return batch

def run(arm):
    assert arm in ('A','B','C','D')
    out=ROOT/arm
    out.mkdir(exist_ok=False)
    enabled=arm in ('C','D')
    stair=arm in ('B','D')
    spec=json.loads((ROOT/'selection.json').read_text())
    limits=spec['limits'] if enabled else [0.,0.,0.]
    assert not enabled or limits==[0.,0.,.015]
    assert sum(COUNTS)==500 and COUNTS[3]+COUNTS[10]==150 and COUNTS[8]+COUNTS[12]==150
    ck=torch.load(BASE,map_location='cpu',weights_only=True)
    assert ck['infos']['stage53_update']==550
    opts=SimpleNamespace(device='cuda:0',seed=SEED,resume=BASE,align_reference=BASE,approach_only=False)
    cfg=deepcopy(ck['infos']['runner_cfg'])
    cfg['algorithm']['learning_rate']=LR
    cfg['num_steps_per_env']=32
    env=Mixed(opts,COUNTS)
    try:
        env.references=Frozen(env.references.baseline)
        # This observation was packed with the same frozen +550 in both teacher roles.
        for e in (env.post,env.link):
            enable(e.hurdle_switch,e.last_command.new_tensor(limits))
        if stair:
            for e in (env.envs[0],env.link):install_stairs(e)
        runner=MjlabOnPolicyRunner(env,deepcopy(cfg),None,opts.device)
        alg=runner.alg
        alg.load(ck,None,True)
        assert type(alg).__name__=='IntegrationPPO'
        alg.__class__=TurnPPO
        for g in alg.optimizer.param_groups:g['lr']=LR
        alg.learning_rate=LR
        alg.weight=1.
        alg.train_mode()
        assert alg.optimizer.state
        for key,model in [('actor_state_dict',alg.actor),('critic_state_dict',alg.critic)]:
            for k,v in model.state_dict().items():
                torch.testing.assert_close(v.cpu(),ck[key][k],atol=0,rtol=0)
        with torch.no_grad():
            torch.testing.assert_close(alg.actor(env.obs),env.references.net(env.obs))
        settings=dict(arm=arm,seed=SEED,base=str(BASE),sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
          counts=dict(zip(NAMES,COUNTS)),steps=32,lr=LR,updates=400,teacher=550,teacher_weight=1.,
          stair_reward=stair,command_range=limits,fixed_onnx=True)
        (out/'settings.json').write_text(json.dumps(settings,indent=2))
        print('READY',settings,flush=True)
        torch.manual_seed(SEED+550)
        for i in range(1,401):
            tic=time.monotonic()
            total=torch.zeros(len(NAMES),5,device=opts.device)
            override=total.new_zeros(())
            credited=total.new_zeros(())
            stair_abs=total.new_zeros(())
            # Observe the actual reward term at the same boundary as the other section terms.
            if i==1:
                for e in (env.envs[0],env.link):
                    old_step=e.step
                    def monitored(action,func=old_step):
                        info=func(action)
                        r=info[3]['reward_terms']
                        if 'stable_ascent' in r:stair_abs.add_(r['stable_ascent'].abs().sum())
                        return info
                    e.step=monitored
            with torch.no_grad():
                for step in range(32):
                    ob=env.obs
                    act=alg.act(ob)
                    r,d,to,goal,fall,wall=env.step(act)
                    # Mixed marks rows with no walking substep as forced by the lower policy.
                    forced=ob['control'][:,0]==0
                    override+=forced.sum()
                    if enabled:
                        # Only yaw is applied during a full hurdle-only transition.
                        ob['control'][forced]=2.
                        ob['teach'][forced]=0.
                    credited+=(ob['control'][forced]>0).sum()
                    for key in ('control','teach'):
                        alg.transition.observations[key].copy_(ob[key])
                    alg.process_env_step(env.obs,r,d,{'time_outs':to})
                    total.index_add_(0,env.labels,torch.stack((torch.ones_like(r),d,goal,fall,wall),1).float())
                assert alg.storage.step==32 and total[:,0].tolist()==[n*32 for n in COUNTS]
                assert int(credited)==(int(override) if enabled else 0)
                if i==1:assert override>0 and (float(stair_abs)>0)==stair,(override,stair_abs)
                alg.compute_returns(env.obs)
                assert torch.isfinite(alg.storage.advantages).all()
            loss=alg.update()
            row=dict(update=i,base_plus=550+i,counts=total.int().tolist(),lr=alg.learning_rate,
                     transitions=int(total[:,0].sum()),hurdle_only=int(override),hurdle_credited=int(credited),
                     stair_reward_abs=float(stair_abs),loss=loss,elapsed=time.monotonic()-tic)
            assert all(torch.isfinite(torch.tensor(v)) for v in loss.values())
            if i%100==0:
                runner.current_learning_iteration=ck['iter']+i
                tmp=out/f'pending_{i}.pt'
                path=out/f'plus_{550+i}.pt'
                runner.save(str(tmp),dict(ck['infos'],runner_cfg=cfg,stage53_update=550+i,
                                          factorial=settings,additional_updates=i))
                reloaded=actor(tmp,opts.device)
                with torch.no_grad():torch.testing.assert_close(reloaded(env.obs),alg.actor(env.obs))
                tmp.replace(path)
            with (out/'rollouts.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print('UPDATE',i,'sec',round(row['elapsed'],2),'controlled',int(credited),'stairs',round(float(stair_abs),3),flush=True)
        (out/'TRAINED').touch()
    finally:
        env.close()
if __name__=='__main__':run(sys.argv[1])

