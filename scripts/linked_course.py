"""No-reposition connected rollouts for 5-3. Only used during training."""
import torch
from k1_course.navigation_env import NavigationEnv,NavigationCfg
from k1_course.lap_timer import LapTimer
from k1_course.goal_return import ReturnReward
from k1_course.soccer_alignment import SoccerAlignment
from k1_course.soccer_straight_push import SoccerStraightPush
from k1_course.soccer_rewards import ball_contact_sensor_cfg
from evaluate_integrated_lap import WALK,LOWER,setup_switch,choose_gate,stage_flags,hold_next


def score_bonus(kind, scored):
    # CP3 already pays +1. The short zigzag-to-goal episode also pays +1 at termination.
    return (7. - (kind == 2).float()) * scored


def install_control_mask(e):
    e.control=torch.zeros_like(e.checkpoints,dtype=torch.bool)
    sw=e.hurdle_switch
    apply=sw.apply
    def record(cmd,running):
        out=apply(cmd,running)
        e.control |= running & ~sw.active
        return out
    sw.apply=record


class Linked(NavigationEnv):
    """0 start to CP2, 1 stairs to first fin, 2 zigzag to score, 3 full lap."""
    def __init__(self,device,seed,road,counts):
        cfg=NavigationCfg(num_envs=sum(counts),seed=seed,stage="full",reward_mode="course_v2",
            max_forward_speed=1.,lap_observations=True,stairs_heading_reward=True,
            hurdle_alignment_reward=True,continuous_hurdles=True,hurdle_landing_switch=True,
            locomotion_onnx=str(WALK),hurdle_onnx=str(LOWER),hurdle_switch_distance=.50,
            soccer_align_cosine=.99,soccer_align_heading_deg=8.)
        def sensors(low,course):
            low.scene.sensors+=(ball_contact_sensor_cfg(low.decimation),)
        super().__init__(cfg,device,extra_sensors=sensors)
        self.soccer_rewards=None
        self.kind=torch.arange(4,device=device).repeat_interleave(torch.tensor(counts,device=device))
        self.bridge=ReturnReward(self.course,self._position())
        self.kick=SoccerStraightPush(self,None,6.)
        self.aim=SoccerAlignment(self)
        self.gate=setup_switch(self)
        install_control_mask(self)
        self.last_ball=self._ball_xy().clone()
        self.disturbed=torch.zeros_like(self.control)
        self.budget=self.kind.new_tensor([600,600,900,6000])[self.kind]
        self.old_geom=torch.stack(self.aim.geometry(self._position())[:3],1)
        self.prev_cp=self.checkpoints.clone()
        self.anchor=self._position()[:,:2].clone()
        self.anchor_time=self.checkpoints.clone()
        self.pool=road.six_tasks
        term=self.env.event_manager.get_term_cfg("reset_base")
        vanilla,params=term.func,term.params
        self.initial_cp=self.checkpoints.clone()
        def sample(env,ids):
            vanilla(env,ids,**params)
            self.initial_cp[ids]=0
            local=ids[(self.kind[ids]==1)|(self.kind[ids]==2)]
            if not len(local): return
            choices=[self.pool._sample_task("stairs" if n==1 else "zigzag")[0]
                     for n in self.kind[local].tolist()]
            v=self.last_command.new_tensor([item[2] for item in choices])
            self.initial_cp[local]=ids.new_tensor([self.pool.regions[item[1]].checkpoints for item in choices])
            yaw=v[:,3]/2
            zero=torch.zeros_like(yaw)
            quat=torch.stack((yaw.cos(),zero,zero,yaw.sin()),1)
            robot=env.scene["robot"]
            robot.write_root_link_pose_to_sim(torch.cat((env.scene.env_origins[local]+v[:,:3],quat),1),env_ids=local)
            robot.write_root_link_velocity_to_sim(v.new_zeros(len(local),6),env_ids=local)
        term.func=sample
        term.params={}
        base_step=self.section_rewards.step
        def substep(old,pos,active,down,wall,goal):
            flags=self.flags()
            align=flags[:,0]&active&~down
            push=flags[:,1]&active&~down
            terms=base_step(old,pos,active,down,wall,goal)
            self.prev_cp.copy_(self.checkpoints)
            ball=self._ball_xy()
            yaw=self._robot.heading_w
            old_geom=(*self.old_geom.unbind(1),self.control)
            _,disturbed,parts,_=self.aim.step(old_geom,pos,align,down,wall)
            geom=self.aim.geometry(pos)
            self.old_geom=torch.stack(geom[:3],1)
            # First disturbance is penalised once. Re-alignment uses the live ball.
            parts["align_ball_disturbed"]*=~self.disturbed
            self.disturbed |= disturbed
            self.hold=hold_next(self.hold,geom,wall,align)
            ready=(self.hold>=10)&align
            parts["align_success"]=ready.float()*3
            self.kick.started |= ready
            terms.update(parts)
            progress,approach,aim=self.kick.progress_reward(self.last_ball,ball,old[:,:2],pos[:,:2],
                                                   yaw,self.aim.foot_ball_contact(),push)
            first=push & wall & ~self.kick.wall_seen
            self.kick.wall_seen |= first
            self.last_ball.copy_(ball)
            terms.update(push_ball=progress,push_approach=approach,push_axis=aim,
                         push_first_wall=-3.*first+.5*(first&~self.prev_wall))
            self.prev_wall.copy_(wall)
            returning,extra=self.bridge.step(old,pos,yaw,active,down,wall,self.env.step_dt)
            terms.update(extra)
            # The lap code already pays one checkpoint point for CP3.
            scored=(ball[:,1]>self.course.top_y1+self.course.ball_radius)&(
                    (ball[:,0]-self.course.goal_centre_x).abs()<self.course.goal_width/2)
            terms["scored"]=score_bonus(self.kind, active & ~down & (self.checkpoints == 2) & scored)
            return terms
        self.section_rewards.step=substep
        self.hold=self.checkpoints.clone()
        self.prev_wall=self.control.clone()
        self.reset(seed=seed)

    def flags(self):
        return stage_flags(self.checkpoints,self.section_rewards.fin_index,self.kick.started)

    def reset(self,*,seed=None,env_ids=None,spawn_case=None):
        ob=super().reset(seed=seed,env_ids=env_ids,spawn_case=spawn_case)
        if not hasattr(self,"hold"):return ob
        ids=self._env_ids if env_ids is None else env_ids
        pos=self._position()
        self.checkpoints[ids]=self.initial_cp[ids]
        for i,cp in zip(ids.tolist(),self.initial_cp[ids].tolist()):
            if cp:
                tm=LapTimer(self.course,started=True,status="running",cp_times=[0.]*cp+[None]*(4-cp))
                tm.update(0.,*pos[i,:2].tolist(),*self._ball_xy()[i].tolist(),log=lambda _:None)
                self.timers[i]=tm
        self.section_rewards.reset(ids,pos)
        self.hurdle_switch.reset(ids)
        self.aim.reset(ids)
        self.kick.reset(ids)
        self.last_ball[ids]=self._ball_xy()[ids]
        self.old_geom[ids]=torch.stack(self.aim.geometry(pos)[:3],1)[ids]
        self.hold[ids]=0
        self.prev_wall[ids]=False
        self.disturbed[ids]=False
        self.anchor[ids]=pos[ids,:2]
        self.anchor_time[ids]=0
        self.bridge.reset(ids,torch.zeros_like(ids,dtype=torch.bool),self._robot.heading_w[ids])
        return self.get_observations()

    def _distance(self,position):
        baseline=super()._distance(position)
        if not hasattr(self,"hold"):return baseline
        # CP2 guidance up to the last fin only. Avoid paying for moving a
        # wandering ball and for both return shaping and CP4 distance at once.
        f=self.course.fins()[-1]
        target=position.new_tensor([f.x-.30,f.gap_y])
        zig=(position[:,:2]-target).norm(dim=1)
        gap=torch.where(self.checkpoints==2,zig,baseline)
        disable=self.flags()[:,:2].any(1)|(self.bridge.phase<2)
        return gap.masked_fill(disable,0.)

    def _advance_lap(self,position,active,success,missed):
        super()._advance_lap(position,active,success,missed)
        cp=self.checkpoints
        hit=(cp==3)&(self.prev_cp==2)&active
        self.bridge.phase[hit]=0
        self.bridge.heading[hit]=self._robot.heading_w[hit]
        sr=self.section_rewards
        success |= active & (((self.kind==0)&(cp>=2)) |
                             ((self.kind==1)&(cp>=2)&(sr.fin_index>=1)) |
                             ((self.kind==2)&(cp>=3)))
        moved=(position[:,:2]-self.anchor).norm(dim=1)>.5
        self.anchor[moved]=position[moved,:2]
        self.anchor_time[moved]=self.episode_length_buf[moved]
        stale=(self.episode_length_buf-self.anchor_time)>400
        missed |= active & ~success & stale

    def step(self,action):
        self.control.zero_()
        choose_gate(self,self.gate)
        cmd=action.clone()
        soccer=self.flags()[:,:2].any(1)
        cmd[soccer,0]=cmd[soccer,0].clamp(0.,1.)*.65
        self.max_episode_length=self.budget
        return super().step(cmd)

