"""Rotation helpers. Quaternions have w first."""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Installed packages.
import numpy as np


# Two rotations in one: first b, then a.
def quat_mul(a, b):
    # The parts of the first.
    aw, ax, ay, az = a

    # The parts of the second.
    bw, bx, by, bz = b

    # The standard formula for the product.
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


# The rotation the other way round.
def quat_conj(q):
    # The same angle about the opposite axis.
    return np.array([q[0], -q[1], -q[2], -q[3]])


def heading_quat(q):
    """The yaw part of a rotation, by the C++ code's approximation: keep w and z, renormalise."""

    # Dropping x and y removes the tilt.
    h = np.array([q[0], 0.0, 0.0, q[3]])

    # Back to length 1. The tiny minimum avoids dividing by zero.
    return h / max(np.linalg.norm(h), 1e-9)


# A rotation as a 3 x 3 matrix.
def quat_to_mat(q):
    # Make sure the length is 1.
    w, x, y, z = q / np.linalg.norm(q)

    # The standard formula.
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


# Which way is down, as seen from the body. An upright body sees (0, 0, -1).
def gravity_in_body(q):
    # The transposed matrix turns world directions into body directions.
    return quat_to_mat(q).T @ np.array([0.0, 0.0, -1.0])
