"""Tests for parsing, validating, and resampling waypoint CSV files."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from humanoid_retargeting_with_expression.tools.reference import HW_JOINTS
from humanoid_retargeting_with_expression.tools.robot import DEFAULT_ANGLES
from humanoid_retargeting_with_expression.tools.waypoints import load_waypoints


class LoadWaypointsTests(unittest.TestCase):
    def setUp(self):
        # Create an isolated temporary CSV path and default valid header for each test.
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "waypoints.csv"
        self.columns = [
            "frame",
            "root_x",
            "root_y",
            "root_z",
            "quat_w",
            "quat_x",
            "quat_y",
            "quat_z",
            *(f"joint_{name}" for name in HW_JOINTS),
        ]

    def write_rows(self, start_frame=0, quaternion=(1, 0, 0, 0)):
        # Write a minimal two-waypoint clip sweeping left_shoulder_pitch from
        # 0.2 to 1.0 rad over 20 frames, omitting any columns removed by a test.
        with self.path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(self.columns)
            for frame, shoulder in ((start_frame, 0.2), (start_frame + 20, 1.0)):
                joints = DEFAULT_ANGLES.copy()
                joints[HW_JOINTS.index("left_shoulder_pitch")] = shoulder
                joint_values = [
                    joints[i] for i, name in enumerate(HW_JOINTS) if f"joint_{name}" in self.columns
                ]
                writer.writerow([frame, 0, 0, 0.8, *quaternion, *joint_values])

    def test_interpolates_waypoints_into_50_hz_reference(self):
        # Verify midpoint linear interpolation, preserved identity quaternion,
        # and zero-filled default hands when hand columns are omitted.
        self.write_rows()

        reference = load_waypoints(self.path)

        self.assertEqual(reference.n_frames, 21)
        shoulder = HW_JOINTS.index("left_shoulder_pitch")
        self.assertAlmostEqual(reference.joint_pos[10, shoulder], 0.6)
        np.testing.assert_array_equal(reference.root_quat[10], [1, 0, 0, 0])
        np.testing.assert_array_equal(reference.hands, np.zeros((21, 14)))

    def test_rejects_waypoint_files_not_starting_at_frame_zero(self):
        self.write_rows(start_frame=1)

        with self.assertRaisesRegex(ValueError, "start at 0"):
            load_waypoints(self.path)

    def test_rejects_missing_joint_columns(self):
        self.columns.remove("joint_left_knee")
        self.write_rows()

        with self.assertRaisesRegex(ValueError, "missing columns"):
            load_waypoints(self.path)

    def test_rejects_non_unit_waypoint_quaternions(self):
        self.write_rows(quaternion=(2, 0, 0, 0))

        with self.assertRaisesRegex(ValueError, "unit length"):
            load_waypoints(self.path)


if __name__ == "__main__":
    unittest.main()
