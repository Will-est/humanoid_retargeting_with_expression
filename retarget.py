"""Reshape a reference so the robot can balance it, while keeping the expression in its torso and arms.

A reference may lean the torso further than the feet can support. SONIC survives that by flattening the lean, which
loses the gesture. Retargeting moves the hips and legs instead, before SONIC sees the motion:

1. Centre-of-mass plan (com_plan.py). Find the CoM path closest to the reference's whose zero moment point (ZMP) stays
   inside the feet's support polygon. The CoM height is taken from the reference, which keeps this a QP. The whole
   motion is known in advance, so it is solved once over the full horizon.
2. Whole-body inverse kinematics (ik.py). For each frame, find the pose that puts the CoM on that path with the
   feet where they were, changing the torso and arms as little as possible.
"""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
import dataclasses

# Installed packages.
import numpy as np
from scipy.signal import savgol_filter

# Our own code.
from .com_plan import DT, find_supports, plan_com, zmp
from .ik import solve_ik
from .kinematics import Kinematics, full_poses
from .physics_sim import FreeG1Sim
from .reference import Reference


@dataclasses.dataclass
class RetargetResult:
    """`reference` is the answer. The rest shows the work: full poses, and the CoM (T, 3) and ZMP (T, 2) of the input
    (`_ref`), of the plan (`_target`) and of the output (`_out`)."""

    # The retargeted motion.
    reference: Reference

    # The output as full poses.
    qpos: np.ndarray

    # The input as full poses.
    ref_qpos: np.ndarray

    # The CoM of the input.
    com_ref: np.ndarray

    # The CoM that stage 1 planned.
    com_target: np.ndarray

    # The CoM that stage 2 reached.
    com_out: np.ndarray

    # The ZMP of the input.
    zmp_ref: np.ndarray

    # The ZMP of the plan.
    zmp_target: np.ndarray

    # The ZMP of the output.
    zmp_out: np.ndarray

    # Per frame: the support polygon as (A, b), with A @ p <= b inside, and which feet are down (left, right).

    # For checking points against the feet.
    polys: list

    # One row per frame, two columns.
    contact: np.ndarray

    def violation(self, points: np.ndarray) -> np.ndarray:
        """How far (m) each frame's point lies outside the support polygon; 0 inside."""

        # The distance to the edge it is furthest outside of.
        return np.array([max(0.0, float(np.max(A @ p - b))) for (A, b), p in zip(self.polys, points)])


def retarget(ref: Reference, hinge: bool = True, mpc: bool = True) -> RetargetResult:
    """`hinge=False` bends at the waist as the reference does. `mpc=False` skips stage 1. Both exist for ablations."""

    # The robot, for its model and its limits.
    sim = FreeG1Sim()

    # For finding out where its bodies are.
    kin = Kinematics(sim)

    # The input, in the form both stages use.
    ref_qpos = full_poses(ref, sim)

    # Stage 1: plan a centre of mass that the feet can support.

    # Find out where the feet are, and what they can support.
    contact, foot_targets, polys, com_ref, h = find_supports(kin, ref_qpos)

    # Move the CoM as little as needed, or not at all.
    com_xy = plan_com(com_ref[:, :2], h, polys) if mpc else com_ref[:, :2].copy()

    # Its height stays as it was.
    com_target = np.c_[com_xy, com_ref[:, 2]]

    # Stage 2: find poses that follow it.
    qpos = solve_ik(kin, ref_qpos, com_target, foot_targets, contact, hinge)

    # Where the CoM really ended up, to compare with the plan.

    # One position per frame.
    com_out = np.zeros_like(com_ref)

    # Look at every pose.
    for k, q in enumerate(qpos):
        # Put the robot in it.
        kin.set_pose(q)

        # Read off its CoM.
        com_out[k] = kin.com()

    # Its height above the same floor.
    h_out = com_out[:, 2] - (com_ref[:, 2] - h)

    # Smooth joint speeds, because SONIC reads them.

    # The body joints out of the full poses.
    joint_pos = qpos[:, sim.qadr]

    # Fit a curve through 7 frames at a time, and take its slope.
    joint_vel = savgol_filter(joint_pos, 7, 3, deriv=1, delta=DT, axis=0)

    # The same format as the input, with the hands unchanged.
    reference = Reference(joint_pos, qpos[:, :3].copy(), qpos[:, 3:7].copy(), ref.hands.copy(), joint_vel)

    # The answer, and all the work.
    return RetargetResult(
        reference,
        qpos,
        ref_qpos,
        com_ref,
        com_target,
        com_out,
        zmp(com_ref[:, :2], h),
        zmp(com_xy, h),
        zmp(com_out[:, :2], h_out),
        polys,
        contact,
    )
