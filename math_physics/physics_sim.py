"""Simulate a free-standing G1 in MuJoCo.

Because nothing constrains the pelvis, an unbalanced motion will cause the
robot to tip over just as it would on hardware.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..tools.reference import HW_JOINTS
from ..tools.robot import KD, KP, TORQUE_LIMIT, RobotState

# Location of the downloaded Menagerie G1 scene and the 500 Hz physics step.
SCENE = Path(__file__).resolve().parent.parent / "g1_model" / "scene_with_hands.xml"

PHYSICS_DT = 0.002

# Bodies whose collision geoms contact the floor, plus the pelvis height and
# tilt thresholds that classify the robot as having fallen.
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")

FALLEN_HEIGHT = 0.45

FALLEN_TILT = np.deg2rad(60)


def build_model(render_size: tuple[int, int]) -> mujoco.MjModel:
    """Load the G1 scene and configure render dimensions and camera.

    Args:
        render_size: Requested ``(height, width)`` in pixels.

    Returns:
        A compiled MuJoCo model.

    Raises:
        FileNotFoundError: If the downloaded G1 scene is not present.
    """
    if not SCENE.exists():
        raise FileNotFoundError(
            f"{SCENE} is missing; run `python -m humanoid_retargeting_with_expression.scripts.download`"
        )

    height, width = render_size

    # Load the XML into an MjSpec so we can enlarge the offscreen framebuffer
    # if needed and attach the tracking camera and lighting before compiling.
    spec = mujoco.MjSpec.from_file(str(SCENE))

    spec.visual.global_.offwidth = max(width, 640)

    spec.visual.global_.offheight = max(height, 480)

    spec.worldbody.add_camera(
        name="audience", mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="pelvis", pos=[2.8, -1.0, 1.25]
    )

    spec.worldbody.add_light(pos=[2, -1, 3], dir=[-0.5, 0.3, -1], diffuse=[0.5, 0.5, 0.5])

    return spec.compile()


class FreeG1Sim:
    """Run the G1 physics model and expose its state and motor controls.

    ``servos="sonic"`` uses the softer gains SONIC was trained with, while
    ``servos="original"`` retains the gains bundled in the downloaded model.
    """

    def __init__(self, render_size: tuple[int, int] = (480, 640), servos: str = "sonic"):
        """Initialize the model, state, joint indices, and servo configuration.

        Args:
            render_size: Requested renderer dimensions as ``(height, width)``.
            servos: ``"sonic"`` to apply SONIC gains, otherwise preserve model
                servo settings.
        """
        # Compile the scene, lock in the 2 ms physics timestep, and allocate
        # the live simulation state.
        m = self.model = build_model(render_size)

        m.opt.timestep = PHYSICS_DT

        self.data = mujoco.MjData(m)

        self.t = 0.0

        # Resolve our canonical hardware joint order into MuJoCo's internal
        # joint, position, velocity, actuator, and joint-limit tables.
        names = [f"{j}_joint" for j in HW_JOINTS]

        self.jid = np.array([m.joint(n).id for n in names])

        self.qadr = m.jnt_qposadr[self.jid]

        self.vadr = m.jnt_dofadr[self.jid]

        self.act = np.array([m.actuator(n).id for n in names])

        self.joint_range = m.jnt_range[self.jid].copy()

        # Track the hand joints separately because SONIC only controls the 29
        # body joints while hand poses are played back directly.
        hand_names = [m.joint(j).name for j in range(m.njnt) if "_hand_" in m.joint(j).name]

        self.hand_act = np.array([m.actuator(n).id for n in hand_names])

        self.hand_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in hand_names])

        # Finally, cache the pelvis body and every collidable foot geom so we
        # can align the soles to the floor on reset and monitor balance.
        self.pelvis = m.body("pelvis").id

        self.foot_geoms = [
            g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in FOOT_BODIES and m.geom_contype[g]
        ]

        if servos == "sonic":
            self._use_sonic_servos()

    def _use_sonic_servos(self):
        """Apply SONIC's gains, torque limits, damping, and friction."""
        m = self.model

        # Replace each body actuator's stock parameters with a PD position servo
        # matching SONIC's training environment: unclipped position commands,
        # hardware torque clamps, light joint damping, and wrist/body friction.
        for i, a in enumerate(self.act):
            m.actuator_gainprm[a, 0] = KP[i]

            m.actuator_biasprm[a, :3] = [0.0, -KP[i], -KD[i]]

            m.actuator_ctrllimited[a] = 0

            m.actuator_forcelimited[a] = 1

            m.actuator_forcerange[a] = [-TORQUE_LIMIT[i], TORQUE_LIMIT[i]]

            m.dof_damping[self.vadr[i]] = 0.05

            m.dof_frictionloss[self.vadr[i]] = 0.1 if "wrist" in HW_JOINTS[i] else 0.2

    def reset_to(self, joint_pos: np.ndarray, root_quat: np.ndarray, hand_pos: np.ndarray | None = None):
        """Place the robot in a pose with its soles just above the floor.

        Args:
            joint_pos: Body joint angles in hardware order.
            root_quat: Pelvis orientation as a wxyz quaternion.
            hand_pos: Optional hand joint angles in model order.
        """
        m, d = self.model, self.data

        # Clear velocities and contacts, then apply the requested pelvis
        # orientation and joint configuration.
        mujoco.mj_resetData(m, d)

        d.qpos[3:7] = root_quat

        d.qpos[self.qadr] = joint_pos

        if hand_pos is not None:
            d.qpos[self.hand_qadr] = hand_pos

        # Suspend the pelvis at 1 m so forward kinematics can measure the lowest
        # foot geom without floor penetration, then shift the robot down until
        # the soles hover 1 mm above z = 0.
        d.qpos[2] = 1.0

        mujoco.mj_kinematics(m, d)

        lowest = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in self.foot_geoms)

        d.qpos[2] -= lowest - 0.001

        # Match motor targets to the starting pose and run mj_forward so all
        # derived sensor and body quantities are ready at t = 0.
        self.set_targets(joint_pos, hand_pos)

        mujoco.mj_forward(m, d)

        self.t = 0.0

    def set_targets(self, joint_pos: np.ndarray, hand_pos: np.ndarray | None = None):
        """Set body and optional hand motor targets.

        Args:
            joint_pos: Body joint targets in hardware order.
            hand_pos: Optional hand targets in model order.
        """
        self.data.ctrl[self.act] = joint_pos

        if hand_pos is not None:
            self.data.ctrl[self.hand_act] = hand_pos

    def advance(self, seconds: float):
        """Advance physics by the requested duration.

        Args:
            seconds: Simulation time to advance.
        """
        # Control ticks (typically 20 ms at 50 Hz) span multiple 2 ms physics
        # sub-steps, so integrate them back-to-back while holding targets constant.
        for _ in range(int(round(seconds / PHYSICS_DT))):
            mujoco.mj_step(self.model, self.data)

        self.t += seconds

    def state(self) -> RobotState:
        """Return a copy of the current sensor-like robot state.

        Returns:
            Pelvis orientation, angular velocity, joint angles, and joint
            velocities.
        """
        d = self.data

        return RobotState(
            base_quat=d.qpos[3:7].copy(),
            base_ang_vel=d.qvel[3:6].copy(),
            q=d.qpos[self.qadr].copy(),
            dq=d.qvel[self.vadr].copy(),
        )

    def joint_torques(self) -> np.ndarray:
        """Return body motor torques in hardware order.

        Returns:
            Motor torques in newton-metres.
        """
        return self.data.actuator_force[self.act].copy()

    def pelvis_height(self) -> float:
        """Return the pelvis height above the floor.

        Returns:
            Height in metres.
        """
        return float(self.data.qpos[2])

    def tilt(self) -> float:
        """Return the angle between the pelvis and vertical.

        Returns:
            Tilt in radians.
        """
        # The (2, 2) entry of the pelvis rotation matrix is the cosine of the
        # angle between the pelvis up-axis and world vertical.
        up = self.data.xmat[self.pelvis].reshape(3, 3)[2, 2]

        return float(np.arccos(np.clip(up, -1, 1)))

    def com_margin(self) -> float:
        """Return horizontal CoM distance to the midpoint between the feet.

        Returns:
            Distance in metres; smaller values indicate a more centered CoM.
        """
        # Compare the whole-body CoM projection on the floor against the
        # midpoint of the two ankle bodies.
        d = self.data

        feet = np.mean([d.xpos[self.model.body(b).id][:2] for b in FOOT_BODIES], axis=0)

        return float(np.linalg.norm(d.subtree_com[self.pelvis][:2] - feet))

    def fallen(self) -> bool:
        """Check whether the pelvis is too low or beyond the tilt limit.

        Returns:
            ``True`` if the simulation meets either fall condition.
        """
        return self.pelvis_height() < FALLEN_HEIGHT or self.tilt() > FALLEN_TILT
