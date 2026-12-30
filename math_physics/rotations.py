"""Quaternion and rotation helpers using MuJoCo's wxyz quaternion convention."""

from __future__ import annotations

import numpy as np


def quat_mul(a, b):
    """Compose two quaternions, applying ``b`` before ``a``.

    Args:
        a: First quaternion in wxyz order.
        b: Second quaternion in wxyz order.

    Returns:
        The composed quaternion in wxyz order.
    """
    # Unpack both wxyz quaternions and compute their Hamilton product.
    aw, ax, ay, az = a

    bw, bx, by, bz = b

    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_conj(q):
    """Return the conjugate (inverse for unit quaternions) of a quaternion.

    Args:
        q: Quaternion in wxyz order.

    Returns:
        The conjugated quaternion.
    """
    return np.array([q[0], -q[1], -q[2], -q[3]])


def heading_quat(q):
    """Extract a yaw-only heading quaternion by keeping and normalizing w and z.

    Args:
        q: Orientation quaternion in wxyz order.

    Returns:
        A normalized quaternion with its x and y components set to zero.
    """
    # Dropping the x and y components removes pitch and roll, leaving only yaw
    # around the vertical axis once the remaining vector is renormalized.
    h = np.array([q[0], 0.0, 0.0, q[3]])

    return h / max(np.linalg.norm(h), 1e-9)


def quat_to_mat(q):
    """Convert a quaternion to a 3-by-3 rotation matrix.

    Args:
        q: Quaternion in wxyz order.

    Returns:
        The corresponding rotation matrix.
    """
    # Normalize first so small floating-point drift does not introduce scaling
    # or shear into the resulting rotation matrix.
    w, x, y, z = q / np.linalg.norm(q)

    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def gravity_in_body(q):
    """Express world-down gravity in the body's coordinate frame.

    Args:
        q: Body orientation quaternion in wxyz order.

    Returns:
        A three-element gravity direction vector.
    """
    # Because quat_to_mat(q) rotates vectors from the body frame into the world,
    # its transpose maps the world-down gravity vector back into the body frame.
    return quat_to_mat(q).T @ np.array([0.0, 0.0, -1.0])
