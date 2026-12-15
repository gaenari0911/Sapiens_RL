"""View a trained integrated checkpoint from the official course start."""

import argparse
from pathlib import Path

import torch

from evaluate_integrated_lap import (
    CourseCfg,
    Driver,
    ManagerBasedRlEnv,
    POLICY_TASK_ID,
    Referee,
    RefereeCfg,
    RslRlVecEnvWrapper,
    add_hurdle_sensors,
    ball_contact_sensor_cfg,
    load_rl_cfg,
    make_course_env_cfg,
)

DEFAULT_CHECKPOINT = (
    Path("logs/a200-lap-20261213T0620Z/phase-refine-200-20261214T0639")
    / "training/plus_550.pt"
)


class ViewerPolicy:
    def __init__(self, env, course, referee, device, checkpoint):
        self.env = env
        self.course = course
        self.referee = referee
        self.device = device
        self.checkpoint = checkpoint
        self.driver = Driver(env, course, device, checkpoint)
        self.tick = 0
        self.done = False
        self.live = torch.ones(1, dtype=torch.bool, device=device)
        self.checkpoints = torch.zeros(1, dtype=torch.long, device=device)

    def reset(self):
        self.referee._restart(0)
        self.referee._last_ep[0] = int(self.env.unwrapped.episode_length_buf[0])
        self.referee.retired[0] = False
        self.driver = Driver(self.env, self.course, self.device, self.checkpoint)
        self.tick = 0
        self.done = False

    def __call__(self, obs):
        self.referee.step()
        timer = self.referee.timers[0]
        self.done = self.referee.retired[0] or timer.lap_time is not None
        self.live.fill_(not self.done)
        self.checkpoints.fill_(timer.checkpoints)
        actions, _, _ = self.driver.step(obs, self.live, self.checkpoints, self.tick)
        self.tick += 1
        return actions

    def hud(self, _index):
        driver = self.driver
        flags = driver.flags[0].tolist()
        if self.done:
            stage = "Lap finished" if self.referee.timers[0].lap_time is not None else "Run ended"
        elif bool(driver.hurdle_switch.active[0]):
            stage = "Hurdles"
        elif flags[2]:
            stage = "Return / finish"
        elif flags[1]:
            stage = "Ball push"
        elif flags[0]:
            stage = "Ball alignment"
        else:
            stage = "Course navigation"
        return [("Policy", self.checkpoint.stem), ("Stage", stage)]


def make_simulation(checkpoint, device, seed, spawn_noise):
    course = CourseCfg()
    cfg = make_course_env_cfg(course, num_envs=1, spawn_noise=spawn_noise, terminate_on_fall=False)
    cfg.seed = seed
    add_hurdle_sensors(cfg, course)
    cfg.scene.sensors += (ball_contact_sensor_cfg(cfg.decimation),)
    sim = ManagerBasedRlEnv(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(sim, clip_actions=load_rl_cfg(POLICY_TASK_ID).clip_actions)
    referee = Referee(
        env, course,
        RefereeCfg(fall_mode="dnf", stuck_timeout=40.0, one_shot=True, max_lap_time=90.0),
        meta={"mode": "integration-viewer", "policy": checkpoint.name},
    )
    return env, ViewerPolicy(env, course, referee, device, checkpoint)


def main():
    from k1_course.viewer import CourseViewer

    class IntegratedViewer(CourseViewer):
        def _execute_step(self):
            if self.policy.done:
                self.referee.finalize()
                self.pause()
                return False
            advanced = super()._execute_step()
            if self.policy.done:
                self.referee.finalize()
                self.pause()
            return advanced

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2026121353)
    parser.add_argument("--spawn-noise", type=float, default=0.0)
    args = parser.parse_args()
    env, policy = make_simulation(args.checkpoint, args.device, args.seed, args.spawn_noise)
    try:
        IntegratedViewer(env, policy, policy.referee, extra_hud=policy.hud).run()
    finally:
        policy.referee.finalize()
        env.close()


if __name__ == "__main__":
    main()

