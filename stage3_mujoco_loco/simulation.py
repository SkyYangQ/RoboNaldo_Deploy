from .paths import DEPLOY_ROOT
"""G1 MJCF loading, observation assembly, ONNX inference and physics stepping.

Trial.step is the control pipeline. BallDetection and CommandPlanner own their
state independently so a new serve resets the planner, not sensor/history state.
"""
import json
from pathlib import Path
import numpy as np
from .geometry import rotation
from .commands import CommandPlanner
from .perception import BallDetection
from .settings import CONTROL_DT, PHYSICS_DT, PHYSICS_STEPS_PER_CONTROL, HISTORY_LENGTH

from .paths import ROOT


class Trial:
    def __init__(self, package):
        import mujoco
        import onnxruntime as ort
        self.mj = mujoco
        self.package = package
        self.contract = json.loads((package/'policy/contract.json').read_text())
        self.interface = json.loads((package/'policy/sim_interface.json').read_text())
        self.motion = np.load(package/'inputs/motion.npz')
        self.session = ort.InferenceSession(str(package/'policy/actor.onnx'), providers=['CPUExecutionProvider'])
        self.model = mujoco.MjModel.from_xml_path(str(DEPLOY_ROOT/'g1_description/scene_with_ball.xml'))
        self.model.opt.timestep = PHYSICS_DT
        self.data = mujoco.MjData(self.model)
        names = self.interface['joint_names']
        self.joints = np.array([self.model.joint(n).id for n in names])
        self.qa = self.model.jnt_qposadr[self.joints]
        self.va = self.model.jnt_dofadr[self.joints]
        self.act = np.array([self.model.actuator(n).id for n in names])
        self.limits = self.model.jnt_actfrcrange[self.joints]
        self.default = np.array(self.interface['default_joint_pos'])
        self.scale = np.array(self.interface['action_scale'])
        self.kp = np.array(self.interface['joint_stiffness'])
        self.kd = np.array(self.interface['joint_damping'])
        self.clip = np.array(self.contract['action_clip_per_joint'])
        self.torso = self.model.body('torso_link').id
        self.ball = self.model.body('ball').id
        self.bqa = self.model.joint('ball_free').qposadr[0]
        self.bva = self.model.joint('ball_free').dofadr[0]
        self.planner = CommandPlanner(self.motion)
        self.reset()

    def reset(self):
        self.mj.mj_resetData(self.model, self.data)
        d, motion = self.data, self.motion
        d.qpos[:3] = motion['body_pos_w'][0, 0]
        d.qpos[3:7] = motion['body_quat_w'][0, 0]
        d.qpos[self.qa] = motion['joint_pos'][0]
        d.qvel[:3] = motion['body_lin_vel_w'][0, 0]
        d.qvel[3:6] = rotation(d.qpos[3:7]).T @ motion['body_ang_vel_w'][0, 0]
        d.qvel[self.va] = motion['joint_vel'][0]
        d.qpos[self.bqa:self.bqa+3] = [.2761269808, 1.1975132227, .12]
        self.target = np.array([2.3534703255, 6.3141903877, .12])
        self.mj.mj_forward(self.model, d)
        self.tick = 0
        self.planner.reset()
        self.detector = BallDetection()
        self.history = {}
        self.last_action = np.zeros(29)
        self.fall_time = None
        self.minimum_height = float(d.qpos[2])
        self.max_ball_speed = 0.
        self.trace = []

    def append(self, name, value):
        if name not in self.history:
            self.history[name] = np.repeat(np.asarray(value)[None], HISTORY_LENGTH, axis=0)
        else:
            self.history[name] = np.roll(self.history[name], -1, axis=0)
            self.history[name][-1] = value
        return self.history[name].reshape(-1)

    def step(self):
        d, m = self.data, self.model
        root_r = rotation(d.qpos[3:7])
        anchor = d.xpos[self.torso].copy()
        anchor_r = d.xmat[self.torso].reshape(3, 3).copy()
        predicted = self.detector.update(self.tick, d.xpos[self.ball], d.qpos[:3], root_r)
        self.history['ball'] = self.detector.history
        velocity = np.zeros(6)
        self.mj.mj_objectVelocity(m, d, self.mj.mjtObj.mjOBJ_BODY, self.torso, velocity, 0)
        adapted, adapted_r = self.planner.update(
            tick=self.tick, predicted=predicted, ball_velocity=self.detector.velocity,
            anchor=anchor, anchor_r=anchor_r, anchor_velocity=velocity[3:])
        obs = self.build_observation(root_r, anchor, anchor_r, adapted, adapted_r)
        self.apply_policy(obs)
        self.record_step()

    @property
    def frame(self):
        return self.planner.frame

    def build_observation(self, root_r, anchor, anchor_r, adapted, adapted_r):
        """547 float32 values in the package contract's exact order."""
        d = self.data
        obs = np.concatenate([
            self.motion['joint_pos'][self.frame], self.motion['joint_vel'][self.frame],
            anchor_r.T @ (adapted-anchor), (anchor_r.T @ adapted_r)[:, :2].reshape(-1),
            self.append('omega', d.qvel[3:6]),
            self.append('q', np.clip(d.qpos[self.qa]-self.default, -12.56, 12.56)),
            self.append('dq', np.clip(d.qvel[self.va], -12.56, 12.56)),
            self.append('action', np.clip(self.last_action, -6.28, 6.28)),
            self.history['ball'].reshape(-1), self.append('target', root_r.T @ (self.target-d.qpos[:3]))
        ]).astype(np.float32)
        assert obs.shape == (547,) and np.isfinite(obs).all()
        return obs

    def apply_policy(self, obs):
        """ONNX -> clipped joint target -> four torque-controlled physics steps."""
        d, m = self.data, self.model
        self.last_action = self.session.run(['actions'], {'obs': obs[None]})[0][0]
        assert np.isfinite(self.last_action).all()
        desired = np.clip(self.default+self.last_action*self.scale, self.clip[:, 0], self.clip[:, 1])
        for _ in range(PHYSICS_STEPS_PER_CONTROL):
            tau = self.kp*(desired-d.qpos[self.qa])-self.kd*d.qvel[self.va]
            d.ctrl[self.act] = np.clip(tau, self.limits[:, 0], self.limits[:, 1])
            self.mj.mj_step(m, d)
        self.mj.mj_forward(m, d)
        assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()

    def record_step(self):
        d = self.data
        self.tick += 1
        self.minimum_height = min(self.minimum_height, float(d.qpos[2]))
        self.max_ball_speed = max(self.max_ball_speed, float(np.linalg.norm(d.qvel[self.bva:self.bva+3])))
        if d.qpos[2] < .4 and self.fall_time is None:
            self.fall_time = round(self.tick*CONTROL_DT, 2)
        if self.tick % 25 == 0:
            self.trace.append({'t': round(self.tick*CONTROL_DT, 2), 'root': d.qpos[:3].tolist(), 'frame': self.frame})

    def report(self):
        return dict(package=str(self.package), mujoco_version=self.mj.__version__, control_steps=self.tick,
                    simulation_seconds=self.data.time, ball_detections=self.detector.count,
                    finite_state=True, minimum_root_height_m=self.minimum_height,
                    fall_time_s=self.fall_time, kick_trigger_time_s=self.planner.trigger_time,
                    peak_ball_speed_m_s=self.max_ball_speed, trace=self.trace,
                    scope='Single fixed-ball smoke trial in Deploy MJCF; not five-ball reproduction or transfer validation.')

    def serve(self):
        """Start another reference cycle without resetting robot or histories."""
        d = self.data
        r = rotation(d.qpos[3:7])
        forward = r[:2, 0].copy()
        forward /= max(np.linalg.norm(forward), 1e-6)
        right = np.array([forward[1], -forward[0]])
        d.qpos[self.bqa:self.bqa+3] = np.r_[d.qpos[:2]+1.2*forward+.1*right, .12]
        d.qpos[self.bqa+3:self.bqa+7] = [1, 0, 0, 0]
        d.qvel[self.bva:self.bva+6] = np.r_[-1.5*forward, 0., 0., 0., 0.]
        self.planner.reset()
        self.mj.mj_forward(self.model, d)
        print('Ball served; reference restarted.', flush=True)

