"""Stage 2 of retargeting: poses that follow the planned centre of mass and keep the expression."""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Installed packages.
import mujoco
import numpy as np
from scipy.optimize import lsq_linear

# Our own code.
from .kinematics import Kinematics, rotation_error
from .reference import HW_JOINTS

# IK weights: feet and CoM nearly fixed, then the torso and arms, then the legs, with the ankles free to adapt.

# For a foot on the floor, a foot in the air, and the CoM.
W_FOOT_CONTACT, W_FOOT_AIR, W_IK_COM = 100.0, 3.0, 100.0

# For the two rotations, and for keeping each step small.
W_TORSO, W_PELVIS, DAMPING = 10.0, 1.0, 0.05

# How firmly each joint holds on to the reference. The names are parts of joint names.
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

# Steps per frame, and the distance to keep from the joint limits (rad).
IK_ITERS, JOINT_MARGIN = 4, 0.02

# Hinge: produce forward/back lean by pitching the pelvis at the hips instead of bending at the waist. The waist pitch
# is pulled to zero, and the hip pitch and pelvis are freed.

# The weights that replace the normal ones.
HINGE_WAIST_PITCH, HINGE_HIP_PITCH, HINGE_PELVIS = 2.0, 0.3, 0.0

# Where the waist pitch is in the joint list.
WAIST_PITCH = HW_JOINTS.index("waist_pitch")

# Where the hip pitch is, for both legs.
HIP_PITCH = [HW_JOINTS.index("left_hip_pitch"), HW_JOINTS.index("right_hip_pitch")]


def solve_ik(
    kin: Kinematics, poses: np.ndarray, com_target: np.ndarray, foot_targets: list, contact: np.ndarray, hinge: bool
) -> np.ndarray:
    """For each frame, the pose that best meets the foot, CoM, torso and joint goals within joint limits."""

    # The robot and its limits.
    sim = kin.sim

    # Look up the weight of every joint by its name.
    w_joint = np.array([next(w for part, w in JOINT_WEIGHT.items() if part in j) for j in HW_JOINTS])

    # It may change below.
    w_pelvis = W_PELVIS

    # Lean from the hips.
    if hinge:
        # Let the hips and pelvis move, so that the waist does not have to.
        w_joint[WAIST_PITCH], w_joint[HIP_PITCH], w_pelvis = HINGE_WAIST_PITCH, HINGE_HIP_PITCH, HINGE_PELVIS

    # Stay a little inside the real limits.
    lowest, highest = sim.joint_range[:, 0] + JOINT_MARGIN, sim.joint_range[:, 1] - JOINT_MARGIN

    # The joint goal reads the 29 joints straight out of the unknowns, after the 6 of the floating base.

    # The unknowns: 6 for the base, and one per joint.
    n = len(kin.cols)

    # This part is the same in every step, so make it once.
    J_joints = np.hstack([np.zeros((29, 6)), np.diag(w_joint)])

    # Each frame starts from the previous frame's answer, so the motion stays continuous.

    # The answers.
    out = np.zeros_like(poses)

    # The first frame starts from the reference.
    q = poses[0].copy()

    # One frame at a time.
    for k, reference in enumerate(poses):
        # Take the pose of the reference to read the goals from it.
        kin.set_pose(reference)

        # The torso and pelvis should face the same way.
        torso_goal, pelvis_goal = kin.rotation(kin.torso), kin.rotation(kin.pelvis)

        # The joints should stay close to these angles.
        joint_goal = reference[sim.qadr].copy()

        # Lean from the hips.
        if hinge:
            # Keep the waist straight.
            joint_goal[WAIST_PITCH] = 0.0

        # The hands do not affect balance, so copy them.
        q[sim.hand_qadr] = reference[sim.hand_qadr]

        # Gauss-Newton: linearise every goal around the current pose, solve for a small step, repeat.

        # A few steps are enough, because each frame starts close to its answer.
        for _ in range(IK_ITERS):
            # Look at the current pose.
            kin.set_pose(q)

            # For every goal: how the unknowns change it, and how far off it is.
            J, e = [], []

            # First the left foot, then the right.
            for i, foot in enumerate(kin.feet):
                # A foot on the floor must not slip. In the air it matters less.
                w = W_FOOT_CONTACT if contact[k, i] else W_FOOT_AIR

                # Where stage 1 wants it.
                p_goal, R_goal = foot_targets[k][i]

                # How the unknowns move and turn it.
                J_pos, J_rot = kin.body_jacobian(foot)

                # One part for position, one for rotation.
                J += [w * J_pos, w * J_rot]

                # How far off each of them is.
                e += [w * (p_goal - kin.d.xpos[foot]), w * rotation_error(R_goal, kin.rotation(foot))]

            # The CoM should follow the plan.
            J.append(W_IK_COM * kin.com_jacobian())

            # How far off it is.
            e.append(W_IK_COM * (com_target[k] - kin.com()))

            # The torso carries the gesture, so it counts more than the pelvis.
            for body, goal, w in ((kin.torso, torso_goal, W_TORSO), (kin.pelvis, pelvis_goal, w_pelvis)):
                # Only the rotation matters, not the position.
                J.append(w * kin.body_jacobian(body)[1])

                # How far off it is.
                e.append(w * rotation_error(goal, kin.rotation(body)))

            # The current joint angles.
            joints = q[sim.qadr]

            # Hold on to the reference, and avoid large steps.
            J += [J_joints, DAMPING * np.eye(n)]

            # How far off the joints are. The ideal step has size zero.
            e += [w_joint * (joint_goal - joints), np.zeros(n)]

            # The base moves freely; each joint may only step as far as its limits.

            # The lowest and highest allowed step.
            bounds = (
                np.r_[np.full(6, -np.inf), np.minimum(lowest - joints, 0.0)],
                np.r_[np.full(6, np.inf), np.maximum(highest - joints, 0.0)],
            )

            # The step that brings all goals closest, weighted.
            step = lsq_linear(np.vstack(J), np.concatenate(e), bounds=bounds, method="bvls").x

            # MuJoCo wants a value for every joint, fingers included.
            dq = np.zeros(kin.m.nv)

            # Fill in the ones we solved for.
            dq[kin.cols] = step

            # Take the step. This handles the base's quaternion correctly.
            mujoco.mj_integratePos(kin.m, q, dq, 1.0)

            # The step was too small to matter.
            if np.abs(step).max() < 1e-4:
                # This frame is done.
                break

        # Keep the answer. The next frame starts from it.
        out[k] = q

    # One pose per frame.
    return out
