"""Stage 2: preserve upper-body expression while following the planned CoM."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from ..math_physics.kinematics import Kinematics, rotation_error
from ..tools.reference import HW_JOINTS


# Prioritize grounded foot placement and CoM tracking first, while giving
# swinging feet, torso/pelvis orientation, and step damping lower weights so
# balance adjustments flow naturally through the lower body.
W_FOOT_CONTACT, W_FOOT_AIR, W_IK_COM = 100.0, 3.0, 100.0

W_TORSO, W_PELVIS, DAMPING = 10.0, 1.0, 0.05

# Weight upper-body joints noticeably higher than legs and ankles so gestures
# stay faithful to the reference while the lower body absorbs CoM shifts.
JOINT_WEIGHT = {
    "waist": 5.0,
    "shoulder": 5.0,
    "elbow": 5.0,
    "wrist": 5.0,
    "hip_pitch": 1.0,
    "knee": 1.0,
    "hip_roll": 1.0,
    "hip_yaw": 1.0,
    "ankle": 0.1,
}

# Gauss-Newton iteration cap per frame and safety margin inset from joint stops.
IK_ITERS, JOINT_MARGIN = 4, 0.02

# In hinge mode, lower hip-pitch cost and free the pelvis orientation so torso
# lean comes from hinging at the hips rather than bending the waist.
HINGE_WAIST_PITCH, HINGE_HIP_PITCH, HINGE_PELVIS = 2.0, 0.3, 0.0

WAIST_PITCH = HW_JOINTS.index("waist_pitch")

HIP_PITCH = [HW_JOINTS.index("left_hip_pitch"), HW_JOINTS.index("right_hip_pitch")]


def solve_ik(
    kin: Kinematics, poses: np.ndarray, com_target: np.ndarray, foot_targets: list, contact: np.ndarray, hinge: bool
) -> np.ndarray:
    """Solve whole-body inverse kinematics for each reference frame.

    Bounded weighted least squares balances foot placement and CoM goals while
    preserving torso, pelvis, and joint poses.

    Args:
        kin: Robot kinematics model.
        poses: Input MuJoCo poses, one per frame.
        com_target: Planned CoM positions with shape ``(T, 3)``.
        foot_targets: Per-frame left/right foot position and rotation goals.
        contact: Per-frame left/right contact flags.
        hinge: If true, produce torso pitch at the hips rather than the waist.

    Returns:
        Retargeted MuJoCo poses, one per frame.
    """
    sim = kin.sim

    # Expand the per-region posture weights across all 29 hardware joints, then
    # adjust waist, hip pitch, and pelvis weights if hinge mode is enabled.
    w_joint = np.array([next(w for part, w in JOINT_WEIGHT.items() if part in j) for j in HW_JOINTS])

    w_pelvis = W_PELVIS

    if hinge:
        w_joint[WAIST_PITCH], w_joint[HIP_PITCH], w_pelvis = HINGE_WAIST_PITCH, HINGE_HIP_PITCH, HINGE_PELVIS

    # Pull joint limits slightly inward so solved poses stay away from hard stops,
    # and prebuild the constant joint-regularization block of the Jacobian.
    lowest, highest = sim.joint_range[:, 0] + JOINT_MARGIN, sim.joint_range[:, 1] - JOINT_MARGIN

    n = len(kin.cols)

    J_joints = np.hstack([np.zeros((29, 6)), np.diag(w_joint)])

    out = np.zeros_like(poses)

    # Carry the running pose `q` from one frame into the next so each frame
    # warm-starts near the previous solution for smooth temporal continuity.
    q = poses[0].copy()

    for k, reference in enumerate(poses):
        # Extract the target torso/pelvis rotations and posture angles from the
        # reference pose, keeping hand angles untouched and zeroing waist pitch
        # in hinge mode so the hips carry the forward lean.
        kin.set_pose(reference)

        torso_goal, pelvis_goal = kin.rotation(kin.torso), kin.rotation(kin.pelvis)

        joint_goal = reference[sim.qadr].copy()

        if hinge:
            joint_goal[WAIST_PITCH] = 0.0

        q[sim.hand_qadr] = reference[sim.hand_qadr]

        # Refine `q` with a few iterations of bounded, damped Gauss-Newton IK.
        for _ in range(IK_ITERS):
            kin.set_pose(q)

            J, e = [], []

            # Stack each task's weighted Jacobian and residual in priority order:
            # foot positions/orientations, 3D CoM target, torso/pelvis headings,
            # joint posture preservation, and small Tikhonov step damping.
            for i, foot in enumerate(kin.feet):
                w = W_FOOT_CONTACT if contact[k, i] else W_FOOT_AIR

                p_goal, R_goal = foot_targets[k][i]

                J_pos, J_rot = kin.body_jacobian(foot)

                J += [w * J_pos, w * J_rot]

                e += [w * (p_goal - kin.d.xpos[foot]), w * rotation_error(R_goal, kin.rotation(foot))]

            J.append(W_IK_COM * kin.com_jacobian())

            e.append(W_IK_COM * (com_target[k] - kin.com()))

            for body, goal, w in ((kin.torso, torso_goal, W_TORSO), (kin.pelvis, pelvis_goal, w_pelvis)):
                J.append(w * kin.body_jacobian(body)[1])

                e.append(w * rotation_error(goal, kin.rotation(body)))

            joints = q[sim.qadr]

            J += [J_joints, DAMPING * np.eye(n)]

            e += [w_joint * (joint_goal - joints), np.zeros(n)]

            # Bound each joint step so it stays within the inset limits while
            # leaving the 6 free-base DOFs unconstrained, then solve the QP step.
            bounds = (
                np.r_[np.full(6, -np.inf), np.minimum(lowest - joints, 0.0)],
                np.r_[np.full(6, np.inf), np.maximum(highest - joints, 0.0)],
            )

            step = lsq_linear(np.vstack(J), np.concatenate(e), bounds=bounds, method="bvls").x

            # Scatter the active step back into MuJoCo's full tangent space and
            # integrate it so the free-base quaternion is updated cleanly.
            dq = np.zeros(kin.m.nv)

            dq[kin.cols] = step

            mujoco.mj_integratePos(kin.m, q, dq, 1.0)

            if np.abs(step).max() < 1e-4:
                break

        out[k] = q

    return out
