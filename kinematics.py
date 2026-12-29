"""Where the G1's bodies are in a given pose, with no physics."""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Installed packages.
import mujoco
import numpy as np

# Our own code.
from .physics_sim import FOOT_BODIES, FreeG1Sim
from .reference import Reference


class Kinematics:
    """Positions, rotations and Jacobians of the bodies. Call `set_pose` first."""

    # Uses the simulation's model, but never its state.
    def __init__(self, sim: FreeG1Sim):
        # The fixed part: bodies and joints.
        m = self.m = sim.model

        # Our own positions, so the simulation is not disturbed.
        self.d = mujoco.MjData(m)

        # For the joint limits, and where joints are stored.
        self.sim = sim

        # The numbers of the two feet, left first.
        self.feet = [m.body(b).id for b in FOOT_BODIES]

        # The points under each foot that touch the floor.
        self.soles = {f: [g for g in sim.foot_geoms if m.geom_bodyid[g] == f] for f in self.feet}

        # Where those points are, seen from the foot.
        self.sole_offset = {f: np.array([m.geom_pos[g] for g in self.soles[f]]) for f in self.feet}

        # The two other bodies with goals.
        self.torso, self.pelvis = m.body("torso_link").id, sim.pelvis

        # The IK moves the floating base and the 29 body joints, never the hands.

        # These are their columns in MuJoCo's Jacobians.
        self.cols = np.r_[np.arange(6), sim.vadr]

        # Space for MuJoCo to write Jacobians in, reused to save time.
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    # Put the robot in a pose and update everything the other methods read.
    def set_pose(self, qpos: np.ndarray):
        # The pose itself.
        self.d.qpos[:] = qpos

        # Where every body is.
        mujoco.mj_kinematics(self.m, self.d)

        # The centre of mass, which the Jacobians need too.
        mujoco.mj_comPos(self.m, self.d)

    # The centre of mass of the whole robot.
    def com(self) -> np.ndarray:
        # A copy, because the next pose overwrites it.
        return self.d.subtree_com[self.pelvis].copy()

    # Which way a body faces, as a matrix.
    def rotation(self, body: int) -> np.ndarray:
        # MuJoCo stores it as nine numbers in a row.
        return self.d.xmat[body].reshape(3, 3).copy()

    # How a body moves and turns when each unknown changes a little.
    def body_jacobian(self, body: int) -> tuple[np.ndarray, np.ndarray]:
        # MuJoCo fills in both parts.
        mujoco.mj_jacBody(self.m, self.d, self._jp, self._jr, body)

        # Keep only the unknowns of the IK.
        return self._jp[:, self.cols].copy(), self._jr[:, self.cols].copy()

    # The same for the centre of mass, which only moves.
    def com_jacobian(self) -> np.ndarray:
        # The pelvis carries everything else, so this covers the whole robot.
        mujoco.mj_jacSubtreeCom(self.m, self.d, self._jp, self.pelvis)

        # Keep only the unknowns of the IK.
        return self._jp[:, self.cols].copy()


def full_poses(ref: Reference, sim: FreeG1Sim) -> np.ndarray:
    """The reference as MuJoCo qpos, one row per frame."""

    # One row per frame.
    q = np.zeros((ref.n_frames, sim.model.nq))

    # Where the pelvis is.
    q[:, :3] = ref.root_pos

    # Which way it faces.
    q[:, 3:7] = ref.root_quat

    # The body joints, wherever the model stores them.
    q[:, sim.qadr] = ref.joint_pos

    # The finger joints.
    q[:, sim.hand_qadr] = ref.hands

    # Ready for `set_pose`.
    return q


# The heading of a rotation, without any tilt.
def yaw_only(R: np.ndarray) -> np.ndarray:
    # The direction its x axis points in, seen from above.
    yaw = np.arctan2(R[1, 0], R[0, 0])

    # The two numbers that make up the matrix.
    c, s = np.cos(yaw), np.sin(yaw)

    # A rotation about the vertical axis.
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotation_error(target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """The world-frame rotation vector that takes R to the target."""

    # Space for the two quaternions and the answer.
    qt, qc, v = np.zeros(4), np.zeros(4), np.zeros(3)

    # The target as a quaternion.
    mujoco.mju_mat2Quat(qt, target.reshape(-1))

    # The current rotation as a quaternion.
    mujoco.mju_mat2Quat(qc, R.reshape(-1))

    # The difference, as seen from the body.
    mujoco.mju_subQuat(v, qt, qc)

    # Turned into world directions.
    return R @ v
