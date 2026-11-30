"""10 Hz sampled ball position, five detection history slots, 50 Hz extrapolation.

Samples are transformed into the pelvis frame AT detection time. Between
samples the complete actor history is held; only the planner position advances.
"""
import numpy as np
from .settings import BALL_SAMPLE_STRIDE, CONTROL_DT, HISTORY_LENGTH


class BallDetection:
    def __init__(self):
        self.count = 0
        self.history = None
        self.measured = None
        self.velocity = np.zeros(3)

    def update(self, tick, ball_position, root_position, root_rotation):
        if tick % BALL_SAMPLE_STRIDE == 0:
            measured = ball_position.copy()
            if tick:
                self.velocity = (measured-self.measured)/(BALL_SAMPLE_STRIDE*CONTROL_DT)
            self.measured = measured
            sample = np.clip(root_rotation.T @ (measured-root_position), -10, 10)
            if self.history is None:
                self.history = np.repeat(sample[None], HISTORY_LENGTH, axis=0)
            else:
                self.history = np.roll(self.history, -1, axis=0)
                self.history[-1] = sample
            self.count += 1
        return self.measured + self.velocity * ((tick % BALL_SAMPLE_STRIDE)*CONTROL_DT)
