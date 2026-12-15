"""Independent evaluation of the two velocity students, without teacher guidance."""
import json
import torch
from k1_course.integration_ppo import features
from k1_course.soccer_straight_push import LearnedSoccerPush
from train_integration import parse,learners,PairedTasks,TASKS,arms


@torch.no_grad()
def evaluate(a):
  ARMS=arms(a)
  t=PairedTasks(a,98252,evaluation=True)
  try:
    runners,_=learners(t,a)
    actors=[]
    for j,key in enumerate(ARMS):
      state=torch.load(a.out/f"{key}_{a.updates}.pt",map_location=a.device,weights_only=True)
      actor=runners[j].alg.actor.eval()
      actor.load_state_dict(state["actor_state_dict"])
      actors.append(actor)
    def infer(obs):
      return torch.stack([model({"policy":obs[i::2]}) for i,model in enumerate(actors)],1).flatten(0,1)
    report={k:{} for k in ARMS}
    data=[]
    for role,e in enumerate(t.envs):
      if role==1:
        # A separate push task starts from expert alignment poses. Here the
        # students must align and push themselves in one continuous episode.
        e.straight_push=LearnedSoccerPush(e,lambda x:infer(features(x["policy"],2)),6.)
      live=torch.ones_like(e._env_ids,dtype=torch.bool)
      rows=e._env_ids
      obs=e.get_observations()
      if role==0:
        labels=e.six_tasks.labels().clone()
        assert torch.equal(labels,t.labels[:t.sizes[0]].repeat_interleave(2))
      elif role==3:
        labels=torch.where(e.mapping>=0,7,8)
      else:
        labels=rows*0+4+role
      sums={name:rows*0 for name in ("success","fall","timeout","disturbed","walls","aligned","lane","trigger","steps")}
      if role==2 and a.push_ab:
        e.record_soccer_rollouts=True
        initial=e._ball_xy().clone()
        gap=(initial-e._position()[:,:2]).norm(dim=1)
        touch=torch.zeros_like(live)
        sensor=e.alignment.foot_ball_contact
        def tap():
          contact=sensor()
          touch.logical_or_(contact)
          return contact
        e.alignment.foot_ball_contact=tap
        first=torch.full_like(rows,-1)
        advance=torch.zeros_like(gap)
        approach=torch.zeros_like(gap)
        cmds=torch.zeros_like(e.last_command)
        mae=torch.zeros_like(cmds)
      for step in range(3 if a.smoke else e.max_episode_length+65):
        act=infer(features(obs["policy"],role))
        if role==2 and a.push_ab:
          touch.zero_()
          if step<10:
            from k1_course.navigation_policy import velocity_command
            cmd=velocity_command(act,e._command_limits)
            teacher=velocity_command(t.teachers[2](obs),e._command_limits)
            cmds+=cmd*live[:,None]/10
            mae+=(cmd-teacher).abs()*live[:,None]/10
        obs,_,done,info=e.step(act)
        if role==2 and a.push_ab:
          first[live & touch & (first<0)]=step
          advance+=info["reward_terms"]["soccer_push_ball_progress"]*live/3.
          if step<10:
            xy=info["soccer_trace"][1][:,:2]
            approach[live]=(gap-(initial-xy).norm(dim=1))[live]
        if (live&info["numerical_failure"].bool()).any():raise RuntimeError("invalid evaluation")
        for key,term in (("success","goal_reached"),("fall","fallen"),("timeout","time_outs"),
                          ("disturbed","alignment_ball_disturbed"),("walls","wall_contact_starts"),
                          ("aligned","alignment_for_push"),("steps","locomotion_steps")):
          if term in info:sums[key]+=live*info[term].long()
        if role==3:
          sums["lane"]+=live & (info["reward_terms"]["lane_once"]>0)
          sums["trigger"]=torch.maximum(sums["trigger"],live*info["hurdle_switch_starts"])
        live &= ~done.bool()
        if not live.any():break
      if role==2 and a.push_ab:
        sums.update(contact=(first>=0).long(),contact_1s=((first>=0)&(first<10)).long())
      if not a.smoke:
        assert not live.any()
        assert ((sums["success"]+sums["fall"]+sums["timeout"]+sums["disturbed"])==1).all()
        if role==1:assert (sums["success"]<=sums["aligned"]).all()
      for label in labels.unique().tolist():
        name=(*TASKS,"corner_to_finish")[label]
        for j,key in enumerate(ARMS):
          select=(labels==label)&(rows%2==j)
          counts={k:int(v[select].sum()) for k,v in sums.items()}
          report[key][name]=dict(n=int(select.sum()),**counts)
      data.append(dict(labels=labels.tolist(),**{k:v.tolist() for k,v in sums.items()}))
      if role==2 and a.push_ab:
        data[-1].update(contact_step=first.tolist(),progress=advance.tolist(),approach_1s=approach.tolist(),
                        command_1s=cmds.tolist(),mae_1s=mae.tolist())
        for j,key in enumerate(ARMS):
          report[key]["push"].update(approach_m=float(approach[j::2].mean()),progress_m=float(advance[j::2].mean()),
                command_1s=cmds[j::2].mean(0).tolist(),mae_1s=mae[j::2].mean(0).tolist())
      print("eval",role,step,flush=True)
    suffix=f"_{a.updates}" if a.push_ab else ""
    (a.out/f"evaluation{suffix}.json").write_text(json.dumps(report,indent=2))
    (a.out/f"trials{suffix}.json").write_text(json.dumps(data))
    for k,groups in report.items():
      print(k,{name:r["success"] for name,r in groups.items()})
  finally:t.close()


if __name__=="__main__":
  evaluate(parse())
