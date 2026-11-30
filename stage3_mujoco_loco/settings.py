"""Timing and planner parameters for the supplied model_2000 protocol.

Changing these values changes the policy's input distribution. Defaults match
this package; the adapter is not a generic loader for arbitrary model contracts.
"""
from dataclasses import dataclass

CONTROL_DT = 0.02
PHYSICS_DT = 0.005
PHYSICS_STEPS_PER_CONTROL = 4
BALL_SAMPLE_STRIDE = 5
HISTORY_LENGTH = 5


@dataclass(frozen=True)
class PlannerSettings:
    kick_frame: int = 250
    stable_delay_frames: int = 50
    torso_motion_index: int = 9
    trigger_radius_m: float = 0.25
    prediction_horizon_s: float = 0.46
    maximum_ball_height_m: float = 0.75
    anchor_offset: tuple = (0.1, -0.1, 0.0)
    lambda_factor: float = 0.5
