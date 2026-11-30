from .paths import DEPLOY_ROOT
"""Manual independent locomotion/free-kick selection around the existing Trial.

Free-kick equations and observation protocol remain owned by Trial. Switching
never teleports the robot or ball; entering free-kick starts a fresh reference
cycle and observation history at the current physical state.
"""
import sys
import numpy as np
from .simulation import ROOT, Trial
from .perception import BallDetection
from .colors import MANUAL_LOCOMOTION_RGBA, TRACKING_RGBA
from .settings import PHYSICS_STEPS_PER_CONTROL


class SwitchableTrial(Trial):
    def __init__(self, package):
        self.target_rng = np.random.default_rng()
        self.loco = None
        self.mode = 'freekick'
        self.walk_command = np.zeros(3)
        super().__init__(package)

    def reset(self):
        super().reset()
        self.mode = 'freekick'
        self.walk_command[:] = 0
        self.paint_mode()
        if self.loco is not None:
            self.loco.exit()
            self.loco.action[:] = 0

    def randomize_target(self):
        """Recording-only helper; interactive reset/serve never calls this."""
        previous = getattr(self, '_previous_target', None)
        origin = self.data.qpos[:2]
        for _ in range(100):
            target = np.r_[origin + self.target_rng.uniform([-4., 4.], [4., 8.]), .12]
            if previous is None or np.linalg.norm(target[:2] - previous[:2]) >= 2.5:
                break
        self.target = target
        self._previous_target = target.copy()
        if hasattr(self, 'policy'):
            self.policy.target_pos_w = self.target
        print(f'Target: {self.target.round(2).tolist()}', flush=True)

    def select_mode(self, mode):
        if mode not in ('locomotion', 'freekick'):
            raise ValueError(mode)
        if mode == self.mode:
            return
        if mode == 'locomotion':
            if self.loco is None:
                sys.path.insert(0, str(DEPLOY_ROOT))
                from common.ctrlcomp import StateAndCmd, PolicyOutput
                from policy.loco_mode.LocoMode import LocoMode
                from common.utils import get_gravity_orientation
                self.gravity = get_gravity_orientation
                self.loco_state, self.loco_output = StateAndCmd(29), PolicyOutput(29)
                self.loco = LocoMode(self.loco_state, self.loco_output)
                # Deploy's policy output uses MuJoCo DFS joint order.
                ids = self.model.actuator_trnid[:, 0]
                assert np.array_equal(self.model.jnt_qposadr[ids], np.arange(7, 36))
                assert np.array_equal(self.model.jnt_dofadr[ids], np.arange(6, 35))
            self.loco.action[:] = 0
            self.loco.enter()
            self.walk_command[:] = 0
        else:
            self.loco.exit()
            self.planner.reset()
            self.detector = BallDetection()
            self.history = {}
            self.last_action = np.zeros(29)
            # Trial's detector starts sampling on tick zero.
            self.tick = 0
        self.mode = mode
        self.paint_mode()
        print(f'Mode: {mode} (robot and ball state preserved)', flush=True)

    def paint_mode(self):
        geoms = [i for i in range(self.model.ngeom)
                 if self.model.geom_bodyid[i] not in (0, self.ball)]
        self.model.geom_rgba[geoms] = MANUAL_LOCOMOTION_RGBA if self.mode == 'locomotion' else TRACKING_RGBA

    def step(self):
        if self.mode == 'freekick':
            return super().step()
        d, s, out = self.data, self.loco_state, self.loco_output
        s.q = d.qpos[7:36].copy()
        s.dq = d.qvel[6:35].copy()
        s.ang_vel = d.qvel[3:6].copy()
        s.gravity_ori = self.gravity(d.qpos[3:7])
        # Deploy maps [-1,1] linearly to asymmetric velocity ranges.
        # Convert a centred stick so released sticks request zero velocity.
        stick = np.clip(self.walk_command, -1, 1)
        ranges = np.array([self.loco.range_velx, self.loco.range_vely, self.loco.range_velz])
        desired = np.where(stick >= 0, stick*ranges[:, 1], -stick*ranges[:, 0])
        s.vel_cmd = 2*(desired-ranges[:, 0])/(ranges[:, 1]-ranges[:, 0])-1
        self.loco.run()
        # Limits in the same motor order as Deploy's output.
        # tau_limit is already in motor (DFS) order, unlike gains/actions.
        # Reordering it again incorrectly swaps left/right leg torque limits.
        limits = np.asarray(self.loco.tau_limit)
        for _ in range(PHYSICS_STEPS_PER_CONTROL):
            tau = out.kps*(out.actions-d.qpos[7:36])-out.kds*d.qvel[6:35]
            d.ctrl[:] = np.clip(tau, -limits, limits)
            self.mj.mj_step(self.model, d)
        self.mj.mj_forward(self.model, d)
        assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        self.record_step()

    def report(self):
        result = super().report()
        result['active_policy'] = self.mode
        result['scope'] = 'Manual policy switching demo; not transfer or shooting-success validation.'
        return result
