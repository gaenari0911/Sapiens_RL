"""Stage 5-3 online PPO. Dry run is the default. No model is written by the dry run."""
import argparse,json,hashlib,time
from pathlib import Path
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import torch
from tensordict import TensorDict
from mjlab.rl import MjlabOnPolicyRunner
from k1_course.goal_return import make_env
from k1_course.integration_ppo import features,coefficient,to_student
from k1_course.navigation_env import NavigationEnv
from k1_course.soccer_push_starts import SoccerPushStarts
from k1_course.soccer_straight_push import SoccerStraightPush
from train_return import indices
from integration_tasks import teacher
from evaluate_integrated_lap import SOURCE,actor
from phase_references import PhaseReferences, teacher_weight
from linked_course import Linked,install_control_mask

NAMES="flat rough corner stairs zigzag align push return_lane hurdle_finish start_cp2 stairs_fin zig_goal post_finish full".split()
BASE=[40,40,40,40,50,50,50,60,30,20,20,20,30,10]
FOCUS=[40,40,40,40,50,50,50,60,30,10,10,40,30,10]
START=SOURCE/"A_decay_200.pt"

@torch.no_grad()
def push_bank(e,model,seed):
    starts=SoccerPushStarts(e,2)
    e.push_starts=starts
    obs=e.reset(seed=seed)
    for _ in range(1000):
        obs,*_=e.step(model(obs))
        if (starts.counts==2).all():break
    if (starts.counts==0).any():raise RuntimeError("missing push starts")
    e.straight_push=SoccerStraightPush(e,None,6.)
    starts.ready=True
    e.reset()
    print("push starts",int(starts.counts.sum()),flush=True)


class Mixed:
    num_actions=3
    def __init__(self,a,counts):
        self.device=a.device
        self.references=PhaseReferences(actor(a.resume, a.device), actor(a.align_reference, a.device), a.approach_only)
        self.num_envs=sum(counts)
        self.envs=[]
        self.models=[]
        self.counts=counts
        self.seed=a.seed
        original=json.loads((SOURCE/"settings.json").read_text())["args"]
        setup=SimpleNamespace(**{key:Path(original[key]) for key in ("chain","gate","bank","prep")},device=a.device)
        sizes=[sum(counts[:5]),counts[5],counts[6]]
        for role,name in enumerate(("road","align","push")):
            teacher_model,cfg=teacher(original[name],a.device)
            self.models.append(teacher_model)
            seed=a.seed+role
            cfg=replace(cfg,num_envs=sizes[role],seed=seed,max_forward_speed=1. if role==0 else .65)
            e=NavigationEnv(cfg,a.device)
            self.envs.append(e)
            if role==0:
                e.six_tasks.fixed_ids=tuple(label for label,n in enumerate(counts[:5]) for _ in range(n))
            if role==2:
                push_bank(e,self.models[1],seed)
            else:
                e.reset(seed=seed)
        n=counts[7]+counts[12]
        mapping=indices()[:n].tolist()+[-1]*counts[8]
        assert not set(mapping).intersection(indices()[150:].tolist())
        group=torch.zeros(len(mapping),device=a.device,dtype=torch.long)
        group[-max(1,counts[8]//5):]=4
        self.post=make_env(setup,mapping,a.seed+3,group=group)
        install_control_mask(self.post)
        self.envs.append(self.post)
        self.link=Linked(a.device,a.seed+4,self.envs[0],[counts[i] for i in (9,10,11,13)])
        self.envs.append(self.link)
        self.sizes=[e.num_envs for e in self.envs]
        order=[0,1,2,3,4,5,6,7,12,8,9,10,11,13]
        self.labels=torch.tensor([i for i in order for _ in range(counts[i])],device=a.device)
        assert self.sizes==sizes+[n+counts[8],sum(counts[i] for i in (9,10,11,13))]
        assert torch.equal(self.envs[0].six_tasks.labels(),self.labels[:sizes[0]])
        self.cfg=replace(self.envs[0].cfg,num_envs=self.num_envs)
        self.unwrapped=self.envs[0].unwrapped
        self.obs=self.pack([e.get_observations() for e in self.envs])

    def get_observations(self):return self.obs

    @torch.no_grad()
    def pack(self,obs):
        batch=[]
        for role,x in enumerate(obs):
            z=x["policy"]
            if role<4:
                full=features(z,role)
            else:
                full=torch.cat((z,self.link.flags().float()),1)
            ref=z.new_zeros((len(z),3))
            teach=z.new_zeros((len(z),1))
            batch.append(TensorDict({"policy":full,"reference":ref,"teach":teach,
                        "control":torch.ones_like(teach)},batch_size=[len(z)]))
        return self.references.apply(torch.cat(batch,0))

    @torch.no_grad()
    def step(self,actions):
        self.post.control.zero_()
        values=[]
        for i,(env,u) in enumerate(zip(self.envs,actions.split(self.sizes),strict=True)):
            x,r,d,info=env.step(u)
            goal=info["goal_reached"].clone()
            if i==3:
                reach=(info["reward_terms"]["lane_once"]>0)&(env._env_ids<self.counts[7])&~d.bool()
                if reach.any():
                    goal |= reach
                    d[reach]=1
                    x=env.reset(env_ids=torch.where(reach)[0])
            if not torch.isfinite(r).all() or not torch.isfinite(x["policy"]).all():
                raise RuntimeError(f"invalid rollout in group {i}")
            if info["numerical_failure"].any():
                assert d[info["numerical_failure"]].all()
            if i in (3,4):
                mask=self.obs["control"].split(self.sizes)[i]
                mask[:,0]=env.control.float()
            values.append((x,r,d,info["time_outs"],goal,info["fallen"],info["wall_contact_starts"]))
        self.obs=self.pack([v[0] for v in values])
        return [torch.cat(q) for q in list(zip(*values))[1:]]

    def close(self):
        for e in self.envs:e.close()


def run(a):
    counts=FOCUS if a.mix=="focus" else BASE
    assert sum(counts[:9])==400 and sum(counts[9:])==100 and sum(counts)==500
    assert a.train and a.resume and a.align_reference
    if a.train and a.out is None:raise ValueError("supply a new --out directory")
    if a.train:a.out.mkdir(parents=True,exist_ok=False)
    source=a.resume or START
    ck=torch.load(source,map_location="cpu",weights_only=True)
    if not a.resume:
        assert ck["infos"]["arm"]=="A_decay" and ck["iter"]==199
    else:
        assert ck["infos"]["mix"]==a.mix
    assert ck["infos"]["stage53_update"] == 400 and a.updates == 600
    cfg=deepcopy(ck["infos"]["runner_cfg"])
    cfg["num_steps_per_env"]=32
    cfg["algorithm"]["learning_rate"]=a.lr
    env=Mixed(a,counts)
    try:
        runner=MjlabOnPolicyRunner(env,deepcopy(cfg),None,a.device)
        alg=runner.alg
        alg.load(ck,None,True)
        for g in alg.optimizer.param_groups:g["lr"]=a.lr
        alg.learning_rate=a.lr
        alg.train_mode()
        obs=env.obs
        with torch.no_grad():
            torch.testing.assert_close(alg.actor(obs),actor(source,a.device)(obs))
        start=ck["infos"].get("stage53_update",0)
        options=dict(seed=a.seed,source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            counts=dict(zip(NAMES,counts)),steps=32,lr=a.lr,prior=start,mix=a.mix,
            reference_weight=a.reference_weight,alignment_teacher=str(a.align_reference),
            approach_only=a.approach_only, schedule="hold100_fade100", last_update=a.updates)
        print("READY",json.dumps(options),flush=True)
        if a.train:(a.out/"settings.json").write_text(json.dumps(options,indent=2))
        torch.manual_seed(a.seed+start)
        for i in range(start+1,(a.updates if a.train else 1)+1):
            tic=time.monotonic()
            alg.weight=a.reference_weight * teacher_weight(i - 400)
            total=torch.zeros(len(NAMES),5,device=a.device)
            phases=torch.zeros(4,device=a.device)
            with torch.no_grad():
                for step in range(32):
                    ob=env.obs
                    act=alg.act(ob)
                    r,d,to,goal,fall,wall=env.step(act)
                    alg.transition.observations["control"].copy_(ob["control"])
                    alg.process_env_step(env.obs,r,d,{"time_outs":to})
                    total.index_add_(0,env.labels,torch.stack((torch.ones_like(r),d,goal,fall,wall),1).float())
                    role=(ob["policy"][:,29:]*r.new_tensor([1,2,3])).sum(1).long()
                    phases+=torch.bincount(role,minlength=4)
                assert alg.storage.step==32 and total[:,0].tolist()==[n*32 for n in counts]
                alg.compute_returns(env.obs)
                if not torch.isfinite(alg.storage.advantages).all():raise RuntimeError("nonfinite advantages")
            row=dict(update=i,counts=total.int().tolist(),phases=phases.int().tolist(),
                     weight=alg.weight,transitions=int(total[:,0].sum()))
            if a.device.startswith("cuda"):
                row["peak_gib"]=torch.cuda.max_memory_allocated(a.device)/(1024**3)
            if a.train:
                row["loss"]=alg.update()
                if i%50==0 or i==a.updates:
                    runner.current_learning_iteration=199+i
                    path=a.out/f"plus_{i}.pt"
                    runner.save(str(path),dict(ck["infos"],runner_cfg=cfg,mix=a.mix,stage53_update=i))
                    reloaded=actor(path,a.device)
                    with torch.no_grad():torch.testing.assert_close(reloaded(env.obs),alg.actor(env.obs))
            else:
                for key,net in [("actor_state_dict",alg.actor),("critic_state_dict",alg.critic)]:
                    for name,val in net.state_dict().items():
                        if "obs_normalizer" not in name:
                            torch.testing.assert_close(val.cpu(),ck[key][name],rtol=0,atol=0)
                row["optimizer_steps"]=0
            row["elapsed"]=time.monotonic()-tic
            print("UPDATE" if a.train else "DRY_RUN",json.dumps(row),flush=True)
            if a.train:
                with (a.out/"rollouts.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
    finally:env.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--seed",type=int,default=53041)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--mix",choices=["base","focus"],default="base")
    p.add_argument("--updates",type=int,default=100)
    p.add_argument("--train",action="store_true")
    p.add_argument("--resume",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--align-reference", type=Path, required=True)
    p.add_argument("--approach-only", action="store_true")
    p.add_argument("--reference-weight", type=float, default=1.)
    run(p.parse_args())

