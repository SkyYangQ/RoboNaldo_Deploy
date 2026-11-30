"""Numpy port of Score MultiMode + base booster, pinned by package source hashes."""

import numpy as np
from policy.robonaldo.FreeKick import _quat_to_matrix


def yaw_rotation(r):
    y = np.arctan2(r[1, 0], r[0, 0])
    c, s = np.cos(y), np.sin(y)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def circle(pos, vel, center, radius, horizon):
    dp = pos - center
    v2 = vel @ vel
    t = np.clip(-(dp @ vel) / max(v2, 1e-6), 0, horizon) if v2 > 1e-6 else 0.0
    return np.sqrt(max(v2 * t * t + 2 * (dp @ vel) * t + dp @ dp, 0)) < radius


class Planner:
    def __init__(self, cfg, motion, rng):
        self.c = cfg
        self.motion = motion
        self.rng = rng
        self.reset()

    def reset(self):
        self.mode = "locomotion"
        self.frame = 0
        self.cooldown = 0
        self.stabilizing = 0
        self.hold_after_kick = False
        self.stable_pos = None
        self.stable_ori = None
        self.height = None
        self.goal = None
        self.ori = None
        self.entered = False
        self.respawn = False
        self.triggers = 0

    @property
    def phase(self):
        return "stabilize" if self.stabilizing or self.hold_after_kick else self.mode

    def trigger(self, ball, vel, anchor, rot, anchor_vel):
        p = rot.T @ (ball - anchor)
        v = rot.T @ (vel - anchor_vel)
        return (
            ball[2] < 0.75
            and circle(
                p[:2],
                v[:2],
                np.array(self.c["anchor_xy_offset"]),
                self.c["threshold_r"],
                self.c["threshold_t"],
            )
            and (
                not self.c["control_region_front_halfspace"]
                or p[0] >= self.c["anchor_xy_offset"][0]
            )
        )

    def update(self, ball, vel, anchor, rot, anchor_vel, target, respawn=None):
        c = self.c
        cf = c["critic_frame_index"]
        end = min(c["planner_tracking_end_frame"], len(self.motion["joint_pos"]) - 1)
        self.entered = False
        self.respawn = False
        was_stable = self.stabilizing > 0
        if was_stable:
            self.stabilizing -= 1
            if self.stabilizing == 0 and respawn is not None:
                ball, vel = respawn()
                self.respawn = True
        trigger = self.trigger(ball, vel, anchor, rot, anchor_vel)
        cooling = self.cooldown > 0
        if cooling:
            self.cooldown -= 1
        next_tracking = (
            trigger
            and self.mode != "tracking"
            and not was_stable
            and not self.hold_after_kick
            and self.cooldown <= 0
        ) or (self.mode == "tracking" and self.frame < end)
        if next_tracking and self.mode != "tracking":
            self.frame = 0
            self.stable_pos = self.stable_ori = None
            self.entered = True
            self.triggers += 1
        if not next_tracking and self.mode == "tracking":
            self.frame = 0
            self.cooldown = c["planner_cooldown_steps"]
            self.goal = (
                self.stable_pos if self.stable_pos is not None else anchor
            ).copy()
            self.ori = (self.stable_ori if self.stable_ori is not None else rot).copy()
            self.height = self.goal[2]
            self.hold_after_kick = respawn is None
            self.stabilizing = max(c["planner_ball_respawn_frame"] - end, 0)
            if self.stabilizing == 0 and respawn is not None:
                ball, vel = respawn()
                self.respawn = True
        self.mode = "tracking" if next_tracking else "locomotion"
        # The base booster uses world XY, distinct from the Planner's body XY trigger.
        incoming = circle(
            ball[:2],
            (vel - anchor_vel)[:2],
            anchor[:2] + (rot @ np.r_[c["anchor_xy_offset"], 0])[:2],
            c["threshold_r"],
            c["threshold_t"],
        )
        old = self.frame
        advanced = old
        if (
            old < cf
            and incoming
            and ball[2] < 0.75
            and (
                not c["control_region_front_halfspace"]
                or (rot.T @ (ball - anchor))[0] >= c["anchor_xy_offset"][0]
            )
        ):
            self.stable_pos = anchor.copy()
            self.stable_ori = (
                yaw_rotation(rot) if c["stabilization_upright_target"] else rot.copy()
            )
            width = (
                c["critical_frame_sampling_window"]
                if c["critical_frame_adaptive_sampling"]
                else 0
            )
            advanced = cf + int(
                self.rng.integers(
                    0, min(width, len(self.motion["joint_pos"]) - 1 - cf) + 1
                )
            )
        if old >= cf - 1:
            advanced += 1
        # MultiMode freezes motion phase in locomotion after the base update.
        self.frame = (
            min(advanced, len(self.motion["joint_pos"]) - 1) if next_tracking else old
        )
        if next_tracking:
            rp = self.motion["body_pos_w"][self.frame, 9]
            rr = _quat_to_matrix(self.motion["body_quat_w"][self.frame, 9])
            stable = self.frame > cf + 50
            if stable and self.stable_ori is None:
                self.stable_ori = (
                    yaw_rotation(rot)
                    if c["stabilization_upright_target"]
                    else rr.copy()
                )
            cmd = self.stable_pos if stable and self.stable_pos is not None else ball
            delta = cmd - anchor
            delta = delta.copy()
            delta[2] = rp[2] - anchor[2]
            self.goal = rp.copy()
            self.goal[:2] = anchor[:2] + c["lambda_factor"] * 0.5 * np.clip(
                np.linalg.norm(delta[:2]), 0.1, 2
            ) * delta[:2] / (np.linalg.norm(delta) + 1e-6)
            direction = ball - anchor
            direction = direction.copy()
            direction[2] = rp[2] - anchor[2]
            direction /= np.linalg.norm(direction) + 1e-6
            q = np.r_[1 + direction[0], 0.0, -direction[2], direction[1]]
            norm = np.linalg.norm(q) + 1e-6
            self.ori = rr if norm < 1e-5 else _quat_to_matrix(q / norm)
            if stable:
                if self.stable_pos is not None:
                    self.goal = self.stable_pos.copy()
                self.ori = self.stable_ori.copy()
        elif not self.stabilizing and not self.hold_after_kick:
            self.goal = ball.copy()
            vec = target[:2] - self.goal[:2]
            vec /= max(np.linalg.norm(vec), 1e-6)
            self.goal[:2] -= c["locomotion_goal_ball_backoff"] * vec
            if self.height is None:
                self.height = anchor[2]
            self.goal[2] = self.height
            delta = self.goal - anchor
            y = np.arctan2(delta[1], delta[0])
            co, si = np.cos(y), np.sin(y)
            self.ori = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1.0]])
        return self.goal, self.ori
