"""Represent a sampled G1 motion at 50 Hz.

Whether a motion starts as sparse waypoints, a recording, or motion capture, it
passes through ``Reference`` so every downstream stage works with the same
validated 50 Hz trajectory.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

# All motions share a 50 Hz control rate, 14 optional hand joints, and a
# 15-frame floor so downstream Savitzky-Golay filters have a full window.
CONTROL_HZ = 50

N_HANDS = 14

MIN_FRAMES = 15

# Canonical 29-joint hardware ordering used throughout the repository: left leg,
# right leg, waist, left arm, and right arm.
HW_JOINTS = [
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
]


@dataclasses.dataclass
class Reference:
    """Store a validated motion and its per-frame joint and root data.

    Attributes:
        joint_pos: Joint angles with shape ``(T, 29)`` in radians and HW_JOINTS
            order.
        root_pos: Pelvis positions with shape ``(T, 3)`` in metres.
        root_quat: Pelvis orientations with shape ``(T, 4)`` as unit wxyz
            quaternions.
        hands: Optional hand angles with shape ``(T, 14)`` in model order.
        joint_vel: Optional joint velocities with shape ``(T, 29)`` in
            radians per second.

    Raises:
        ValueError: If the motion is too short or its arrays have invalid
            shapes, values, or quaternions.
    """

    joint_pos: np.ndarray

    root_pos: np.ndarray

    root_quat: np.ndarray

    hands: np.ndarray | None = None

    joint_vel: np.ndarray | None = None

    def __post_init__(self):
        """Fill optional arrays and validate all motion data."""
        # First make sure the clip is long enough for the smoothing windows used
        # later in the CoM planner and velocity estimators.
        n = len(self.joint_pos)

        if n < MIN_FRAMES:
            raise ValueError(f"a reference needs at least {MIN_FRAMES} frames, got {n}")

        # Next, fill in any omitted optional tracks: unspecified hands stay open
        # at zero, and missing joint velocities are differentiated from a cubic
        # spline over the 50 Hz timeline.
        if self.hands is None:
            self.hands = np.zeros((n, N_HANDS))

        if self.joint_vel is None:
            self.joint_vel = CubicSpline(np.arange(n) / CONTROL_HZ, self.joint_pos)(np.arange(n) / CONTROL_HZ, 1)

        # With every field populated, cast each array to float and confirm that
        # all tracks share the same frame count, expected width, and finite values.
        shapes = {
            "joint_pos": len(HW_JOINTS),
            "root_pos": 3,
            "root_quat": 4,
            "hands": N_HANDS,
            "joint_vel": len(HW_JOINTS),
        }

        for name, width in shapes.items():
            value = np.asarray(getattr(self, name), dtype=float)

            if value.shape != (n, width):
                raise ValueError(f"{name} has shape {value.shape}, expected {(n, width)}")

            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains NaN or infinity")

            setattr(self, name, value)

        # Finally, ensure every pelvis orientation is a unit quaternion before
        # handing the trajectory to kinematics or the controller.
        if not np.allclose(np.linalg.norm(self.root_quat, axis=1), 1.0, atol=1e-3):
            raise ValueError("root_quat must hold unit quaternions")

    @property
    def n_frames(self) -> int:
        """Return the number of frames in the motion.

        Returns:
            Frame count.
        """
        return len(self.joint_pos)

    def save(self, path: str | Path) -> None:
        """Save the motion arrays as a compressed NPZ archive.

        Args:
            path: Destination file path.
        """
        np.savez_compressed(path, **dataclasses.asdict(self))

    @staticmethod
    def load(path: str | Path) -> Reference:
        """Load a Reference from an NPZ archive.

        Args:
            path: Source file path.

        Returns:
            The validated motion stored in the archive.
        """
        with np.load(path) as saved:
            return Reference(**{f.name: saved[f.name] for f in dataclasses.fields(Reference) if f.name in saved})
