"""Facts about the real G1: its motors, its standing pose, and what its sensors report."""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
import dataclasses

# Installed packages.
import numpy as np

# Our own code.
from .reference import HW_JOINTS

# The number of body joints: 29.
N = len(HW_JOINTS)

# Servo gains come from each motor's inertia: a 10 Hz spring with damping ratio 2. The ankles and the waist roll/pitch
# joints are driven by two motors each, so their gains double.

# 10 Hz in radians per second.
_W = 10 * 2.0 * np.pi

# The inertia of each type of motor (kg m^2). The names are model numbers.
_INERTIA = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}

# The strongest torque each type can give (Nm).
_EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}

# The motors of one leg, from the hip to the ankle.
_LEG = ["7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020"]

# The motors of one arm, from the shoulder to the wrist.
_ARM = ["5020"] * 5 + ["4010"] * 2

# The motors of the whole body, in hardware order: legs, waist, arms.
_MOTOR = _LEG * 2 + ["7520_14", "5020", "5020"] + _ARM * 2

# The ankles, and the waist's roll and pitch.
_TWO_MOTORS = {4, 5, 10, 11, 13, 14}

# The factor for each joint.
_GAIN = [2.0 if i in _TWO_MOTORS else 1.0 for i in range(N)]

# Stiffness: how hard a motor pulls toward its target (Nm/rad).
KP = np.array([_INERTIA[m] * _W**2 * g for m, g in zip(_MOTOR, _GAIN)])

# Damping: how hard it brakes (Nm s/rad).
KD = np.array([2.0 * 2.0 * _INERTIA[m] * _W * g for m, g in zip(_MOTOR, _GAIN)])

# How far a network output of 1 moves the target (rad). Strong, light motors move further.
ACTION_SCALE = np.array([0.25 * _EFFORT[m] / (_INERTIA[m] * _W**2) for m in _MOTOR])

# The limits in SONIC's own simulation (Nm).
TORQUE_LIMIT = np.array([88, 88, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25, 25, 25, 25, 25, 5, 5] * 2, dtype=float)

# The standing pose that network outputs are relative to.

# The knees are slightly bent.
_LEG_POSE = [-0.312, 0, 0, 0.669, -0.363, 0]

# Two legs, a straight waist, then the left and right arm.
DEFAULT_ANGLES = np.array(_LEG_POSE * 2 + [0, 0, 0] + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0])

# Which joints are legs, and which are waist and arms.

# The first twelve.
LEG_IDX = np.arange(12)

# All the others.
UPPER_IDX = np.arange(12, N)


@dataclasses.dataclass
class RobotState:
    """What the real robot's sensors give: pelvis orientation and angular velocity, joint angles and speeds."""

    # Which way the pelvis faces, w first.
    base_quat: np.ndarray

    # How fast it turns, as its own gyroscope measures it (rad/s).
    base_ang_vel: np.ndarray

    # The angles of the body joints (rad), in hardware order.
    q: np.ndarray

    # Their speeds (rad/s).
    dq: np.ndarray
