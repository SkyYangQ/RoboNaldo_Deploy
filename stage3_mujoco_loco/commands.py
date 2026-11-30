"""Reference position adaptation and kick timing, independent of MuJoCo.

APPROACH holds reference frame 0 while moving the anchor toward the ball.
KICK jumps to frame 250, then advances once per control step.
STABILIZE begins after frame 300 and holds the recorded support position.
These labels describe planner state; they are NOT extra actor inputs.

Compatibility note: the training booster subtracts anchor velocity twice.
This module deliberately preserves that behavior for the existing weights.
"""
import numpy as np
from .geometry import rotation
from .settings import CONTROL_DT, PlannerSettings


class CommandPlanner:
    def __init__(self, motion, settings=None):
        self.motion = motion
        self.settings = settings or PlannerSettings()
        self.reset()

    def reset(self):
        self.frame = 0
        self.stable_pos = self.stable_ori = None
        self.trigger_time = None

    @property
    def phase(self):
        if self.frame < self.settings.kick_frame:
            return 'approach'
        return 'stabilize' if self.frame > self.stable_frame else 'kick'

    @property
    def stable_frame(self):
        return self.settings.kick_frame + self.settings.stable_delay_frames

    def update(self, *, tick, predicted, ball_velocity, anchor, anchor_r, anchor_velocity):
        """Return adapted anchor position and rotation in world coordinates.

        anchor_velocity is the torso linear velocity in world coordinates.
        predicted is the ball's age-extrapolated world position, not actor history.
        """
        self.update_timing(tick, predicted, ball_velocity, anchor, anchor_r, anchor_velocity)
        return self.adapt_anchor(predicted, anchor)

    def update_timing(self, tick, predicted, ball_velocity, anchor, anchor_r, anchor_velocity):
        """Advance kick reference or trigger it using predicted closest approach."""
        cfg = self.settings
        center = anchor[:2] + (anchor_r @ np.array(cfg.anchor_offset))[:2]
        # Preserve reference _update_command + _ball_circle_min_distance semantics:
        # the supplied relative velocity has anchor velocity subtracted again.
        dv = ball_velocity[:2] - 2*anchor_velocity[:2]
        dp = predicted[:2] - center
        closest = np.clip(-dp.dot(dv)/max(dv.dot(dv), 1e-6), 0, cfg.prediction_horizon_s)
        incoming = np.linalg.norm(dp+closest*dv) < cfg.trigger_radius_m
        if self.frame >= cfg.kick_frame-1:
            self.frame = min(self.frame+1, len(self.motion['joint_pos'])-1)
        elif incoming and predicted[2] < cfg.maximum_ball_height_m:
            self.frame = cfg.kick_frame
            self.stable_pos = anchor.copy()
            self.trigger_time = tick*CONTROL_DT
            print(f'Kick triggered at {self.trigger_time:.2f}s', flush=True)

    def adapt_anchor(self, predicted, anchor):
        """Generate adapted position and orientation, latching the support pose after kicking."""
        cfg = self.settings
        ref_pos = self.motion['body_pos_w'][self.frame, cfg.torso_motion_index]
        ref_quat = self.motion['body_quat_w'][self.frame, cfg.torso_motion_index]
        stable = self.frame > self.stable_frame and self.stable_pos is not None
        if stable and self.stable_ori is None:
            self.stable_ori = rotation(ref_quat)
        cmd = (self.stable_pos if stable else predicted).copy()
        delta = cmd-anchor
        delta[2] = ref_pos[2]-anchor[2]
        adapted = ref_pos.copy()
        adapted[:2] = anchor[:2] + (cfg.lambda_factor * .5)*np.clip(np.linalg.norm(delta[:2]), 0, 2)*delta[:2]/(np.linalg.norm(delta)+1e-6)
        direction = predicted-anchor
        direction[2] = ref_pos[2]-anchor[2]
        direction /= np.linalg.norm(direction)+1e-6
        q = np.r_[1+direction[0], 0., -direction[2], direction[1]]
        qnorm = np.linalg.norm(q)+1e-6
        adapted_r = rotation(q/qnorm) if qnorm >= 1e-5 else rotation(ref_quat)
        if stable:
            adapted, adapted_r = self.stable_pos, self.stable_ori
        return adapted, adapted_r
