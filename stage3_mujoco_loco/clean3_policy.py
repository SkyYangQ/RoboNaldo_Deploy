"""Simulation-only Score policy occupying Deploy's FreeKick FSM slot (R1)."""

import json, hashlib
from pathlib import Path
import numpy as np
import onnxruntime as ort
from common.utils import FSMStateName
from policy.robonaldo.FreeKick import (
    FreeKick,
    ISAAC_JOINT_NAMES,
    MUJOCO_TO_ISAAC,
    ISAAC_TO_MUJOCO,
    _quat_to_matrix,
)
from .clean3_planner import Planner
from .colors import LOCOMOTION_RGBA, TRACKING_RGBA


class ScoreMultiMode(FreeKick):
    def __init__(self, state_cmd, policy_output, package, seed=42):
        self.state_cmd = state_cmd
        self.policy_output = policy_output
        self.package = Path(package).resolve()
        self.manifest = json.loads((self.package / "manifest.json").read_text())
        assert self.manifest["schema"] == "score_multimode_nomode_v1"
        assert (
            hashlib.sha256((self.package / "actor.onnx").read_bytes()).hexdigest()
            == self.manifest["actor_sha256"]
        )
        assert (
            hashlib.sha256((self.package / "motion.npz").read_bytes()).hexdigest()
            == self.manifest["motion_sha256"]
        )
        self.interface = self.manifest["interface"]
        assert self.interface["joint_names"] == ISAAC_JOINT_NAMES
        self.motion = np.load(self.package / "motion.npz")
        self.c = self.manifest["command"]
        self.rng = np.random.default_rng(seed)
        assert not self.c[
            "control_region_front_halfspace"
        ], "Front-halfspace mode is not supported by this adapter"
        self.planner = Planner(self.c, self.motion, self.rng)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.ort_session = ort.InferenceSession(
            str(self.package / "actor.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        assert self.ort_session.get_inputs()[0].shape == [
            1,
            547,
        ] and self.ort_session.get_outputs()[0].shape == [1, 29]
        self.name = FSMStateName.SKILL_FREEKICK
        self.name_str = "ScoreMultiMode " + self.package.name
        self.control_dt = 0.02
        self.control_horzion = 0.02
        self.runtime_mode = "sim"
        self.use_body_frame_ball = False
        self.default = np.array(self.interface["default_joint_pos"])
        self.scale = np.array(self.interface["action_scale"])
        self.clip = np.array(self.interface["action_clip"])
        self.kps = np.array(self.interface["kp"])[MUJOCO_TO_ISAAC]
        self.kds = np.array(self.interface["kd"])[MUJOCO_TO_ISAAC]
        self.model = self.data = None
        self.target_pos_w = np.array([0.0, 6.0, 0.12])
        self.reset_history()
        print(
            "[Score MultiMode] "
            + self.name_str
            + "; upright="
            + str(self.c["stabilization_upright_target"]),
            flush=True,
        )

    def reset_history(self):
        self.history = {}
        self.ball_history = None
        self.target_history = None
        self.ball_counter = 0
        self.last_action_il = np.zeros(29)
        self.time_step = 0
        self.last_obs = None

    def bind_sim(self, m, d):
        import mujoco

        self.mj = mujoco
        self.model = m
        self.data = d
        self.torso = m.body("torso_link").id
        self.ball = m.body("ball").id
        self.ball_q = m.jnt_qposadr[m.body_jntadr[self.ball]]
        self.ball_v = m.jnt_dofadr[m.body_jntadr[self.ball]]
        joint_ids = np.array([m.joint(n).id for n in ISAAC_JOINT_NAMES])
        dof_ids = m.jnt_dofadr[joint_ids]
        self.robot_dof_ids = dof_ids
        self.original_armature = m.dof_armature[dof_ids].copy()
        expected = [ISAAC_JOINT_NAMES[i] for i in MUJOCO_TO_ISAAC]
        assert [m.joint(int(j)).name for j in m.actuator_trnid[:, 0]] == expected
        # Preserve Deploy MJCF contact model. No claim of PhysX contact equivalence.
        self.robot_geoms = np.array(
            [
                i
                for i in range(m.ngeom)
                if m.geom_bodyid[i] != self.ball and m.geom_bodyid[i] > 0
            ]
        )
        self.original_colors = m.geom_rgba[self.robot_geoms].copy()
        self.refresh_sim()

    def refresh_sim(self):
        if self.model is None:
            raise RuntimeError(
                "Score MultiMode requires MuJoCo state; not a real-robot controller"
            )
        m, d = self.model, self.data
        s = self.state_cmd
        s.q = d.qpos[7:36].copy()
        s.dq = d.qvel[6:35].copy()
        s.ang_vel = d.qvel[3:6].copy()
        s.pelvis_pos_w = d.qpos[:3].copy()
        s.pelvis_quat_w = d.qpos[3:7].copy()
        s.torso_pos_w = d.xpos[self.torso].copy()
        s.torso_quat_w = d.xquat[self.torso].copy()
        s.ball_pos_w = d.xpos[self.ball].copy()
        s.ball_vel_w = d.qvel[self.ball_v : self.ball_v + 3].copy()
        v = np.zeros(6)
        self.mj.mj_objectVelocity(m, d, self.mj.mjtObj.mjOBJ_BODY, self.torso, v, 0)
        self.anchor_velocity = v[3:].copy()

    def enter(self):
        self.model.dof_armature[self.robot_dof_ids] = self.interface["armature"]
        self.refresh_sim()
        self.planner.reset()
        self.reset_history()
        self.planner.height = float(self.state_cmd.torso_pos_w[2])
        print(
            "[Score MultiMode] R1 active: automatic locomotion/kick; B selects separate Deploy LocoMode",
            flush=True,
        )

    def serve(self, initial=False):
        c = self.c
        d = self.data
        pos = np.array(self.manifest["ball_initial"]["pos"], dtype=float)
        pos += np.array(
            [
                self.rng.uniform(*c["ball_position_range_x"]),
                self.rng.uniform(*c["ball_position_range_y"]),
                self.rng.uniform(*c["ball_position_range_z"]) / 2,
            ]
        )
        if not initial:
            pos[:2] += d.xpos[self.torso, :2]
        vel = self.rng.uniform(*c["ball_velocity_range"], size=3)
        if self.rng.random() < c["static_ball_probability"]:
            vel[:] = 0
        vel[1] = -abs(vel[1])
        vel[2] = 0
        rewind = c["ball_spawn_rewind_time_range"]
        t = (
            self.rng.uniform(*rewind)
            if rewind
            else np.clip(self.rng.random(), 0.75, 2) + 0.2
        )
        pos[:2] -= t * vel[:2]
        # Match round sampling; walls/contact coefficients remain Deploy scene's.
        d.qpos[self.ball_q : self.ball_q + 3] = pos
        d.qpos[self.ball_q + 3 : self.ball_q + 7] = [1, 0, 0, 0]
        d.qvel[self.ball_v : self.ball_v + 6] = np.r_[vel, 0, 0, 0]
        self.mj.mj_forward(self.model, d)
        self.ball_history = None
        self.ball_counter = 0
        self.refresh_sim()
        return self.state_cmd.ball_pos_w.copy(), self.state_cmd.ball_vel_w.copy()

    def append(self, name, x):
        if name not in self.history:
            self.history[name] = np.repeat(x[None], 5, axis=0)
        else:
            self.history[name] = np.concatenate(
                [self.history[name][1:], x[None]], axis=0
            )
        return self.history[name].reshape(-1)

    def _build_obs(self):
        s = self.state_cmd
        r = _quat_to_matrix(s.torso_quat_w)
        a = s.torso_pos_w
        goal, ori = self.planner.update(
            s.ball_pos_w,
            s.ball_vel_w,
            a,
            r,
            self.anchor_velocity,
            self.target_pos_w,
            # Interactive deployment: only LB serves; no automatic ball reset.
        )
        ball = np.clip(r.T @ (s.ball_pos_w - a), -8, 8)
        target = np.clip(r.T @ (self.target_pos_w - a), -18, 18)
        if self.ball_history is None:
            self.ball_history = np.repeat(ball[None], 5, axis=0)
        if self.target_history is None:
            self.target_history = np.repeat(target[None], 5, axis=0)
        if self.ball_counter % 5 == 0:
            self.ball_history = np.concatenate([self.ball_history[1:], ball[None]])
        self.target_history = np.concatenate([self.target_history[1:], target[None]])
        self.ball_counter += 1
        tracking = self.planner.mode == "tracking"
        f = self.planner.frame
        command = (
            np.r_[self.motion["joint_pos"][f], self.motion["joint_vel"][f]]
            if tracking
            else np.zeros(58)
        )
        obs = np.concatenate(
            [
                command,
                r.T @ (goal - a),
                (r.T @ ori)[:, :2].reshape(-1),
                self.append("omega", s.ang_vel),
                self.append(
                    "q", np.clip(s.q[ISAAC_TO_MUJOCO] - self.default, -12.56, 12.56)
                ),
                self.append("dq", np.clip(s.dq[ISAAC_TO_MUJOCO], -12.56, 12.56)),
                self.append("action", np.clip(self.last_action_il, -6.28, 6.28)),
                self.ball_history.reshape(-1),
                self.target_history.reshape(-1) if tracking else np.zeros(15),
            ]
        ).astype(np.float32)
        assert obs.shape == (547,) and np.isfinite(obs).all()
        return obs

    def run(self):
        self.refresh_sim()
        self.last_obs = self._build_obs()
        raw = self.ort_session.run(["actions"], {"obs": self.last_obs[None]})[0][0]
        assert np.isfinite(raw).all()
        self.last_action_il = raw.copy()
        # Training clips processed joint targets, not the raw actor action.
        target = np.clip(
            self.default + self.scale * raw, self.clip[:, 0], self.clip[:, 1]
        )
        self.policy_output.actions = target[MUJOCO_TO_ISAAC]
        self.policy_output.kps = self.kps
        self.policy_output.kds = self.kds
        self.policy_output.ghost_qpos = None
        color = (
            np.array(TRACKING_RGBA)
            if self.planner.mode == "tracking"
            else np.array(LOCOMOTION_RGBA)
        )
        self.model.geom_rgba[self.robot_geoms] = color
        self.policy_output.viz_spheres = [
            {
                "pos": self.target_pos_w.copy(),
                "radius": 0.12,
                "rgba": np.array([1.0, 0.0, 0.2, 0.9]),
            },
            {
                "pos": self.planner.goal.copy(),
                "radius": 0.05,
                "rgba": np.array([0.0, 1.0, 0.0, 0.7]),
            },
        ]
        self.time_step += 1

    def exit(self):
        self.model.dof_armature[self.robot_dof_ids] = self.original_armature
        self.model.geom_rgba[self.robot_geoms] = self.original_colors
        self.reset_history()
        self.policy_output.ghost_qpos = None
        self.policy_output.viz_spheres = []
