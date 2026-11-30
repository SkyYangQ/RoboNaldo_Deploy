"""Behavioral boundaries of perception and reference-phase control."""
import unittest
import numpy as np
from stage3_mujoco_loco.perception import BallDetection
from stage3_mujoco_loco.commands import CommandPlanner


class ProtocolTests(unittest.TestCase):
    def test_detector_holds_history_but_extrapolates_planner(self):
        sensor = BallDetection()
        sensor.update(0, np.array([1., 0., 0.]), np.zeros(3), np.eye(3))
        initial = sensor.history.copy()
        for tick in range(1, 5):
            sensor.update(tick, np.array([20., 0., 0.]), np.zeros(3), np.eye(3))
            np.testing.assert_array_equal(sensor.history, initial)
        sensor.update(5, np.array([1.1, 0., 0.]), np.zeros(3), np.eye(3))
        history = sensor.history.copy()
        predicted = sensor.update(9, np.array([20., 0., 0.]), np.zeros(3), np.eye(3))
        np.testing.assert_allclose(sensor.velocity, [1., 0., 0.])
        np.testing.assert_allclose(predicted, [1.18, 0., 0.])
        np.testing.assert_array_equal(sensor.history, history)
        self.assertEqual(sensor.count, 2)

    def test_old_detections_remain_in_their_sampled_root_frame(self):
        sensor = BallDetection()
        sensor.update(0, np.array([1., 0., 0.]), np.zeros(3), np.eye(3))
        sensor.update(5, np.array([1., 0., 0.]), np.array([.5, 0., 0.]), np.eye(3))
        np.testing.assert_allclose(sensor.history[:, 0], [1., 1., 1., 1., .5])

    def planner(self):
        motion = {'joint_pos': np.zeros((612, 29)),
                  'body_pos_w': np.zeros((612, 30, 3)),
                  'body_quat_w': np.tile([1., 0., 0., 0.], (612, 30, 1))}
        motion['body_pos_w'][:, :, 2] = .8
        return CommandPlanner(motion)

    def update(self, planner, ball, tick=0):
        return planner.update(tick=tick, predicted=np.array(ball), ball_velocity=np.zeros(3),
                              anchor=np.array([0., 0., .8]), anchor_r=np.eye(3),
                              anchor_velocity=np.zeros(3))

    def test_height_gate_phase_transition_and_support_latch(self):
        planner = self.planner()
        self.update(planner, [.1, -.1, .9])
        self.assertEqual(planner.phase, 'approach')
        self.assertEqual(planner.frame, 0)
        self.update(planner, [.1, -.1, .12])
        self.assertEqual(planner.frame, 250)
        for tick in range(1, 51):
            self.update(planner, [5., 0., .12], tick)
        self.assertEqual(planner.frame, 300)
        self.assertEqual(planner.phase, 'kick')
        pos, rotation = self.update(planner, [5., 0., .12], 51)
        self.assertEqual(planner.phase, 'stabilize')
        np.testing.assert_allclose(pos, [0., 0., .8])
        np.testing.assert_array_equal(rotation, np.eye(3))
        planner.reset()
        self.assertEqual(planner.phase, 'approach')
        self.assertIsNone(planner.stable_pos)

    def test_motion_index_never_exceeds_last_frame(self):
        planner = self.planner()
        self.update(planner, [.1, -.1, .12])
        for tick in range(700):
            self.update(planner, [5., 0., .12], tick)
        self.assertEqual(planner.frame, 611)


if __name__ == '__main__':
    unittest.main()
