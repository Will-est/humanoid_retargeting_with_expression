"""Reshape a reference so the robot can balance it without losing expression.

When a reference leans farther than the feet can support, SONIC protects
balance by flattening the lean and erasing the gesture. Retargeting reshapes
the hips and legs ahead of time in two stages:

1. The CoM planner finds a horizontal trajectory close to the reference whose
   zero-moment point (ZMP) stays inside the feet's support polygon, keeping the
   reference CoM height so the full-horizon plan stays a quadratic program.
2. Whole-body inverse kinematics then solves poses that follow the planned CoM
   while holding grounded feet steady and changing the torso and arms as little
   as possible.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.signal import savgol_filter

from .com_plan import DT, find_supports, plan_com, zmp
from .ik import solve_ik
from ..math_physics.kinematics import Kinematics, full_poses
from ..math_physics.physics_sim import FreeG1Sim
from ..tools.reference import Reference


@dataclasses.dataclass
class RetargetResult:
    """Retargeted motion and diagnostics from both planning stages.

    Attributes:
        reference: Retargeted motion in Reference format.
        qpos: Retargeted full MuJoCo poses, one per frame.
        ref_qpos: Input full MuJoCo poses.
        com_ref: Input centre-of-mass path.
        com_target: Planned centre-of-mass path.
        com_out: Centre-of-mass path achieved by inverse kinematics.
        zmp_ref: Input zero-moment-point path.
        zmp_target: Planned zero-moment-point path.
        zmp_out: Output zero-moment-point path.
        polys: Per-frame support polygons as ``(A, b)`` pairs.
        contact: Per-frame left/right foot contact flags.
    """

    reference: Reference

    qpos: np.ndarray

    ref_qpos: np.ndarray

    com_ref: np.ndarray

    com_target: np.ndarray

    com_out: np.ndarray

    zmp_ref: np.ndarray

    zmp_target: np.ndarray

    zmp_out: np.ndarray

    polys: list

    contact: np.ndarray

    def violation(self, points: np.ndarray) -> np.ndarray:
        """Measure each point's distance outside its support polygon.

        Args:
            points: One 2D point per frame.

        Returns:
            Nonnegative distances in metres; zero indicates an inside point.
        """
        # Each polygon is stored as half-planes A @ p <= b, so the maximum
        # positive excess across edges is the point's distance outside the hull.
        return np.array([max(0.0, float(np.max(A @ p - b))) for (A, b), p in zip(self.polys, points)])


def retarget(ref: Reference, hinge: bool = True, mpc: bool = True) -> RetargetResult:
    """Adjust a reference so its centre of mass remains supportable.

    Args:
        ref: Validated motion to retarget.
        hinge: If true, create torso lean at the hips rather than the waist.
        mpc: If true, plan a supportable centre-of-mass path.

    Returns:
        Retargeted motion and intermediate planning diagnostics.
    """
    # Set up the kinematics workspace and expand the input Reference into full
    # MuJoCo position vectors so every link and sole can be queried.
    sim = FreeG1Sim()

    kin = Kinematics(sim)

    ref_qpos = full_poses(ref, sim)

    # Stage 1: identify grounded feet and support polygons on every frame, then
    # plan a ZMP-feasible horizontal CoM trajectory while keeping the original height.
    contact, foot_targets, polys, com_ref, h = find_supports(kin, ref_qpos)

    com_xy = plan_com(com_ref[:, :2], h, polys) if mpc else com_ref[:, :2].copy()

    com_target = np.c_[com_xy, com_ref[:, 2]]

    # Stage 2: solve whole-body IK to track the planned CoM and grounded feet
    # while preserving upper-body expression.
    qpos = solve_ik(kin, ref_qpos, com_target, foot_targets, contact, hinge)

    # Rather than assuming IK matched com_target exactly, evaluate the actual
    # CoM and height achieved by the retargeted poses for accurate diagnostics.
    com_out = np.zeros_like(com_ref)

    for k, q in enumerate(qpos):
        kin.set_pose(q)

        com_out[k] = kin.com()

    h_out = com_out[:, 2] - (com_ref[:, 2] - h)

    # Finally, extract the retargeted body joints, differentiate them smoothly
    # for downstream velocity inputs, and bundle the new Reference with diagnostics.
    joint_pos = qpos[:, sim.qadr]

    joint_vel = savgol_filter(joint_pos, 7, 3, deriv=1, delta=DT, axis=0)

    reference = Reference(joint_pos, qpos[:, :3].copy(), qpos[:, 3:7].copy(), ref.hands.copy(), joint_vel)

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
