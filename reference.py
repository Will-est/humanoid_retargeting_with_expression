"""The motion format everything in this folder reads and writes: a G1 motion at 50 Hz.

How a Reference gets made (from waypoints, a recording, motion capture...) is the caller's business.
"""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
import dataclasses
from pathlib import Path

# Installed packages.
import numpy as np
from scipy.interpolate import CubicSpline

# Frames per second.
CONTROL_HZ = 50

# Seven finger joints per hand.
N_HANDS = 14

# The filters in the retargeting need at least this many.
MIN_FRAMES = 15

# Hardware joint order: the order of the Unitree SDK and of SONIC's motor commands.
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
    """T frames of motion. Shapes: joint_pos (T, 29) rad in HW_JOINTS order, root_pos (T, 3) m, root_quat (T, 4) with
    w first, hands (T, 14) rad in the G1 model's joint order, joint_vel (T, 29) rad/s."""

    # The body joints.
    joint_pos: np.ndarray

    # Where the pelvis is.
    root_pos: np.ndarray

    # Which way the pelvis faces.
    root_quat: np.ndarray

    # The finger joints.
    hands: np.ndarray | None = None

    # The speed of the body joints.
    joint_vel: np.ndarray | None = None

    # Complete the motion and check it, right after it is made.
    def __post_init__(self):
        # The number of frames.
        n = len(self.joint_pos)

        # A motion this short cannot be smoothed.
        if n < MIN_FRAMES:
            # Say what is wrong.
            raise ValueError(f"a reference needs at least {MIN_FRAMES} frames, got {n}")

        # Fill in what the caller left out: open hands, and velocities from a spline through the positions.

        # The hands are optional.
        if self.hands is None:
            # Zero is an open hand.
            self.hands = np.zeros((n, N_HANDS))

        # The speeds are optional too.
        if self.joint_vel is None:
            # The slope of the spline at every frame.
            self.joint_vel = CubicSpline(np.arange(n) / CONTROL_HZ, self.joint_pos)(np.arange(n) / CONTROL_HZ, 1)

        # Catch a wrong shape, joint order or quaternion convention here instead of as a fall in simulation.

        # The number of columns each part must have.
        shapes = {
            "joint_pos": len(HW_JOINTS),
            "root_pos": 3,
            "root_quat": 4,
            "hands": N_HANDS,
            "joint_vel": len(HW_JOINTS),
        }

        # Check them one by one.
        for name, width in shapes.items():
            # Lists and whole numbers are welcome too.
            value = np.asarray(getattr(self, name), dtype=float)

            # One row per frame.
            if value.shape != (n, width):
                # Say which part is wrong.
                raise ValueError(f"{name} has shape {value.shape}, expected {(n, width)}")

            # One bad number would spread through the whole motion.
            if not np.isfinite(value).all():
                # Say which part is wrong.
                raise ValueError(f"{name} contains NaN or infinity")

            # Keep the converted version.
            setattr(self, name, value)

        # A rotation has length 1.
        if not np.allclose(np.linalg.norm(self.root_quat, axis=1), 1.0, atol=1e-3):
            # Euler angles or a mix-up of columns usually end up here.
            raise ValueError("root_quat must hold unit quaternions")

    # The length of the motion in frames.
    @property
    def n_frames(self) -> int:
        # Every part has the same length.
        return len(self.joint_pos)

    # Write everything to one compressed .npz file.
    def save(self, path: str | Path) -> None:
        # Each part becomes an array of the same name.
        np.savez_compressed(path, **dataclasses.asdict(self))

    # Read a file that `save` wrote, or any file with the same names.
    @staticmethod
    def load(path: str | Path) -> Reference:
        # Close the file again afterwards.
        with np.load(path) as saved:
            # Optional parts may be missing.
            return Reference(**{f.name: saved[f.name] for f in dataclasses.fields(Reference) if f.name in saved})
