"""G1 motor properties, standing pose, and sensor-state representation.

Each joint's PD gains are derived from its motor inertia to behave like a 10 Hz
spring with a damping ratio of 2, doubling the gains wherever two parallel
motors drive the same degree of freedom.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .reference import HW_JOINTS

N = len(HW_JOINTS)

# Start from the target natural frequency (10 Hz in rad/s) and the reflected
# inertia and peak effort for each Unitree motor model used on the G1.
_W = 10 * 2.0 * np.pi

_INERTIA = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}

_EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}

# Map those motor models onto the 29 joints in HW_JOINTS order (both legs, the
# 3-DOF waist, and both arms).
_LEG = ["7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020"]

_ARM = ["5020"] * 5 + ["4010"] * 2

_MOTOR = _LEG * 2 + ["7520_14", "5020", "5020"] + _ARM * 2

# The ankles and waist roll/pitch are each driven by a pair of motors in
# parallel, so they carry twice the stiffness and damping of a single actuator.
_TWO_MOTORS = {4, 5, 10, 11, 13, 14}

_GAIN = [2.0 if i in _TWO_MOTORS else 1.0 for i in range(N)]

# From each joint's motor inertia and multiplier, compute the PD servo gains,
# the action scale that converts normalized SONIC outputs into radians, and the
# hardware torque limits enforced in simulation.
KP = np.array([_INERTIA[m] * _W**2 * g for m, g in zip(_MOTOR, _GAIN)])

KD = np.array([2.0 * 2.0 * _INERTIA[m] * _W * g for m, g in zip(_MOTOR, _GAIN)])

ACTION_SCALE = np.array([0.25 * _EFFORT[m] / (_INERTIA[m] * _W**2) for m in _MOTOR])

TORQUE_LIMIT = np.array([88, 88, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25, 25, 25, 25, 25, 5, 5] * 2, dtype=float)

# Define the neutral standing posture (slightly bent knees and relaxed arms)
# that SONIC's policy outputs add onto and that exported motions ramp from.
_LEG_POSE = [-0.312, 0, 0, 0.669, -0.363, 0]

DEFAULT_ANGLES = np.array(_LEG_POSE * 2 + [0, 0, 0] + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0])

# Convenience index slices separating the 12 leg joints from the 17 upper-body joints.
LEG_IDX = np.arange(12)

UPPER_IDX = np.arange(12, N)


@dataclasses.dataclass
class RobotState:
    """Represent the G1 sensor readings used by the controller.

    Attributes:
        base_quat: Pelvis orientation as a wxyz quaternion.
        base_ang_vel: Pelvis angular velocity in radians per second.
        q: Body joint angles in hardware order and radians.
        dq: Body joint velocities in hardware order and radians per second.
    """

    base_quat: np.ndarray

    base_ang_vel: np.ndarray

    q: np.ndarray

    dq: np.ndarray
