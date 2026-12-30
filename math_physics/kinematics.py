"""Purely geometric queries for the G1's body poses, CoM, and Jacobians."""

from __future__ import annotations

import mujoco
import numpy as np

from ..tools.reference import Reference
from .physics_sim import FOOT_BODIES, FreeG1Sim


class Kinematics:
    """Compute G1 body poses and Jacobians without advancing simulation time.

    Call ``set_pose`` before querying pose-dependent values.
    """

    def __init__(self, sim: FreeG1Sim):
        """Create a kinematics workspace for a simulation model.

        Args:
            sim: Simulation providing the robot model and joint indices.
        """
        m = self.m = sim.model

        # Allocate a dedicated MjData workspace so geometric queries never
        # overwrite the live physics state owned by FreeG1Sim.
        self.d = mujoco.MjData(m)

        self.sim = sim

        # Locate both foot bodies and group their collidable sole geoms under
        # each foot so the CoM planner can project contact corners into the world.
        self.feet = [m.body(b).id for b in FOOT_BODIES]

        self.soles = {
            f: [g for g in sim.foot_geoms if m.geom_bodyid[g] == f] for f in self.feet
        }

        # Cache each sole geom's offset in its parent foot frame; later, rotating
        # these offsets by the foot's world orientation gives the support hull.
        self.sole_offset = {
            f: np.array([m.geom_pos[g] for g in self.soles[f]]) for f in self.feet
        }

        self.torso, self.pelvis = m.body("torso_link").id, sim.pelvis

        # Restrict IK Jacobians to the 6 free-base DOFs followed by the 29 body
        # joints, leaving the hand joints fixed during whole-body retargeting.
        self.cols = np.r_[np.arange(6), sim.vadr]

        # Preallocate scratch buffers reused by MuJoCo's Jacobian routines.
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def set_pose(self, qpos: np.ndarray):
        """Set the pose used by subsequent kinematics queries.

        Args:
            qpos: Full MuJoCo position vector.
        """
        # Write the pose and refresh both body transforms and subtree CoMs so
        # every downstream query sees a consistent geometric snapshot.
        self.d.qpos[:] = qpos

        mujoco.mj_kinematics(self.m, self.d)

        mujoco.mj_comPos(self.m, self.d)

    def com(self) -> np.ndarray:
        """Return the robot's centre of mass in world coordinates.

        Returns:
            Three-element position vector in metres.
        """
        return self.d.subtree_com[self.pelvis].copy()

    def rotation(self, body: int) -> np.ndarray:
        """Return a body's world rotation matrix.

        Args:
            body: MuJoCo body identifier.

        Returns:
            A 3-by-3 rotation matrix.
        """
        return self.d.xmat[body].reshape(3, 3).copy()

    def body_jacobian(self, body: int) -> tuple[np.ndarray, np.ndarray]:
        """Return position and rotation Jacobians for active variables.

        Args:
            body: MuJoCo body identifier.

        Returns:
            Position and rotation Jacobians for the free base and body joints.
        """
        # Evaluate the full MuJoCo Jacobian into the scratch arrays, then slice
        # out only the active base and body columns used by IK.
        mujoco.mj_jacBody(self.m, self.d, self._jp, self._jr, body)

        return self._jp[:, self.cols].copy(), self._jr[:, self.cols].copy()

    def com_jacobian(self) -> np.ndarray:
        """Return the centre-of-mass Jacobian for active variables.

        Returns:
            Jacobian restricted to the free base and body joints.
        """
        # Likewise, restrict the whole-body CoM Jacobian to the active IK DOFs.
        mujoco.mj_jacSubtreeCom(self.m, self.d, self._jp, self.pelvis)

        return self._jp[:, self.cols].copy()


def full_poses(ref: Reference, sim: FreeG1Sim) -> np.ndarray:
    """Convert a Reference into full MuJoCo position vectors.

    Args:
        ref: Motion to convert.
        sim: Simulation model defining the joint addresses.

    Returns:
        A ``(T, nq)`` array of MuJoCo position vectors.
    """
    # MuJoCo packs the free-floating base translation and quaternion into the
    # first seven entries, followed by body and hand joints at their model addresses.
    q = np.zeros((ref.n_frames, sim.model.nq))

    q[:, :3] = ref.root_pos

    q[:, 3:7] = ref.root_quat

    q[:, sim.qadr] = ref.joint_pos

    q[:, sim.hand_qadr] = ref.hands

    return q


def yaw_only(R: np.ndarray) -> np.ndarray:
    """Extract a rotation's heading and discard its tilt.

    Args:
        R: 3-by-3 rotation matrix.

    Returns:
        Rotation matrix containing only yaw.
    """
    # Project the body's x-axis onto the horizontal plane to measure heading,
    # then rebuild a flat rotation around world z with zero roll and pitch.
    yaw = np.arctan2(R[1, 0], R[0, 0])

    c, s = np.cos(yaw), np.sin(yaw)

    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotation_error(target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Compute the world-frame rotation vector from ``R`` to ``target``.

    Args:
        target: Desired 3-by-3 rotation matrix.
        R: Current 3-by-3 rotation matrix.

    Returns:
        Three-element world-frame rotation error.
    """
    # Convert both orientations to quaternions and ask MuJoCo for the shortest
    # axis-angle step from R to target.
    qt, qc, v = np.zeros(4), np.zeros(4), np.zeros(3)

    mujoco.mju_mat2Quat(qt, target.reshape(-1))

    mujoco.mju_mat2Quat(qc, R.reshape(-1))

    mujoco.mju_subQuat(v, qt, qc)

    # Because mju_subQuat returns that difference in the current body's local
    # frame, rotate it by R so it matches the world-frame rotational Jacobians.
    return R @ v
