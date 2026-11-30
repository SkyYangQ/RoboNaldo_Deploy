from .paths import DEPLOY_ROOT
"""clean3 MultiMode adapter, selected only for exported manifest packages."""
import sys
from collections import Counter
import numpy as np
from .simulation import ROOT
from .switching import SwitchableTrial
sys.path.insert(0, str(DEPLOY_ROOT))
from common.ctrlcomp import StateAndCmd, PolicyOutput
from policy.robonaldo.FreeKick import MUJOCO_TO_ISAAC
from .clean3_policy import ScoreMultiMode
from .colors import LOCOMOTION_RGBA


class Clean3Trial(SwitchableTrial):
    def __init__(self, package, seed=42):
        import mujoco
        self.mj=mujoco; self.package=package
        self.model=mujoco.MjModel.from_xml_path(str(DEPLOY_ROOT/'g1_description/scene_with_ball.xml'))
        self.model.opt.timestep=.005
        self.data=mujoco.MjData(self.model)
        self.policy=ScoreMultiMode(StateAndCmd(29), PolicyOutput(29), package, seed)
        self.policy.bind_sim(self.model,self.data)
        self.target_rng=np.random.default_rng()
        self.loco=None;self.walk_command=np.zeros(3)
        self.torso=self.policy.torso;self.ball=self.policy.ball
        self.bqa=self.policy.ball_q;self.bva=self.policy.ball_v
        self.motion=self.policy.motion;self.planner=self.policy.planner
        self.reset()

    def reset(self):
        if self.loco is not None:self.loco.exit()
        self.mode='freekick';self.walk_command[:]=0
        self.mj.mj_resetData(self.model,self.data)
        interface=self.policy.interface
        self.data.qpos[:3]=interface['root_init']['pos']
        self.data.qpos[3:7]=interface['root_init']['rot']
        self.data.qpos[7:36]=self.policy.default[MUJOCO_TO_ISAAC]
        # Reset places a stationary ball; launching is an explicit LB action.
        self.data.qpos[self.bqa:self.bqa+3]=self.policy.manifest['ball_initial']['pos']
        self.data.qpos[self.bqa+3:self.bqa+7]=[1,0,0,0]
        self.data.qvel[self.bva:self.bva+6]=0
        self.mj.mj_forward(self.model,self.data)
        self.policy.enter()
        self.model.geom_rgba[self.policy.robot_geoms] = LOCOMOTION_RGBA
        self.target=self.policy.target_pos_w
        self.tick=0;self.fall_time=None;self.minimum_height=float(self.data.qpos[2]);self.max_ball_speed=0.;self.trace=[]
        self.phases=Counter();self.contact_steps=0
        self._kicked_ball=False

    def select_mode(self, mode):
        if mode==self.mode:return
        if mode=='locomotion':
            self.policy.exit()
            super().select_mode(mode)
        elif mode=='freekick':
            self.loco.exit()
            self.policy.model.dof_armature[self.policy.robot_dof_ids]=self.policy.interface['armature']
            self.policy.refresh_sim();self.planner.reset();self.policy.reset_history()
            self.planner.height=float(self.policy.state_cmd.torso_pos_w[2])
            self.mode=mode
            self.model.geom_rgba[self.policy.robot_geoms] = LOCOMOTION_RGBA
            print('Mode: clean3 MultiMode; physical state preserved',flush=True)
        else:raise ValueError(mode)

    def serve(self):
        self.policy.serve(initial=False)
        # A new ball starts a new chase without resetting the robot or its history.
        if self.planner.hold_after_kick:
            self.planner.hold_after_kick = False
            self.planner.stabilizing = 0
            self.planner.cooldown = 0

    def step(self):
        if self.mode=='locomotion':return super().step()
        self.policy.target_pos_w=self.target
        self.policy.run()
        out=self.policy.policy_output;d=self.data
        self.phases[self.planner.phase]+=1
        limit=np.asarray(self.policy.interface['effort'])[MUJOCO_TO_ISAAC]
        touched=False
        for _ in range(4):
            d.ctrl[:]=np.clip(out.kps*(out.actions-d.qpos[7:36])-out.kds*d.qvel[6:35],-limit,limit)
            self.mj.mj_step(self.model,d)
            for contact in d.contact:
                bodies=[int(self.model.geom_bodyid[g]) for g in contact.geom]
                if self.ball in bodies and any(b not in (0,self.ball) for b in bodies):touched=True
        self.mj.mj_forward(self.model,d)
        assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        self.contact_steps+=int(touched)
        self.record_step()

    def report(self):
        return dict(package=str(self.package),target_pos_w=self.target.tolist(),active_policy=self.mode,simulation_seconds=float(self.data.time),
                    control_steps=self.tick,phase_steps=dict(self.phases),triggers=self.planner.triggers,
                    any_body_ball_contact_steps=self.contact_steps,minimum_root_height_m=self.minimum_height,
                    fall_time_s=self.fall_time,finite_state=bool(np.isfinite(self.data.qpos).all()),trace=self.trace,
                    scope='MuJoCo diagnostic, target recorded in report, clean observations, uniform reference sampling; not Isaac success-rate evaluation')
