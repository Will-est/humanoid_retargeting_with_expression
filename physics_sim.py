"""A free-standing G1 in MuJoCo: nothing holds the pelvis up, so the robot falls if a motion unbalances it."""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
from pathlib import Path

# Installed packages.
import mujoco
import numpy as np

# Our own code.
from .reference import HW_JOINTS
from .robot import KD, KP, TORQUE_LIMIT, RobotState

# The robot with hands, standing in a simple scene.
SCENE = Path(__file__).resolve().parent / "g1_model" / "scene_with_hands.xml"

# The time of one physics step (s).
PHYSICS_DT = 0.002

# The bodies that carry the soles.
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")

# With the pelvis lower than this (m), it has fallen.
FALLEN_HEIGHT = 0.45

# Leaning further than this, it has fallen too.
FALLEN_TILT = np.deg2rad(60)


# The robot's model, with a camera and a light.
def build_model(render_size: tuple[int, int]) -> mujoco.MjModel:
    # The model is too big to be part of the repo.
    if not SCENE.exists():
        # Say how to get it.
        raise FileNotFoundError(f"{SCENE} is missing; run `python -m retargeting.download`")

    # In pixels.
    height, width = render_size

    # Load it in a form that can still be edited.
    spec = mujoco.MjSpec.from_file(str(SCENE))

    # Rendering needs a buffer at least as large as the picture.
    spec.visual.global_.offwidth = max(width, 640)

    # The same for the height.
    spec.visual.global_.offheight = max(height, 480)

    # One camera that follows the robot from the audience's side, and a light to see it by.

    # It keeps the robot in the middle of the picture.
    spec.worldbody.add_camera(
        name="audience", mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="pelvis", pos=[2.8, -1.0, 1.25]
    )

    # Light from the audience's side.
    spec.worldbody.add_light(pos=[2, -1, 3], dir=[-0.5, 0.3, -1], diffuse=[0.5, 0.5, 0.5])

    # Turn the edited description into a model that can run.
    return spec.compile()


class FreeG1Sim:
    """`servos="sonic"` uses the soft gains SONIC was trained with, which cannot hold a stance without a balance
    controller. `servos="original"` keeps the model's own stiff position servos."""

    # The size only matters for rendering.
    def __init__(self, render_size: tuple[int, int] = (480, 640), servos: str = "sonic"):
        # The fixed part: bodies, joints and motors.
        m = self.model = build_model(render_size)

        # Small steps, because contacts with the floor are stiff.
        m.opt.timestep = PHYSICS_DT

        # The changing part: positions and forces.
        self.data = mujoco.MjData(m)

        # Time since the last reset (s).
        self.t = 0.0

        # Where each body joint, hand joint and foot lives in MuJoCo's arrays.

        # The model's names for the body joints, in hardware order.
        names = [f"{j}_joint" for j in HW_JOINTS]

        # Their numbers in the model.
        self.jid = np.array([m.joint(n).id for n in names])

        # Where their angles are stored.
        self.qadr = m.jnt_qposadr[self.jid]

        # Where their speeds are stored.
        self.vadr = m.jnt_dofadr[self.jid]

        # The motors that drive them.
        self.act = np.array([m.actuator(n).id for n in names])

        # How far they can turn.
        self.joint_range = m.jnt_range[self.jid].copy()

        # The finger joints, in the model's own order.
        hand_names = [m.joint(j).name for j in range(m.njnt) if "_hand_" in m.joint(j).name]

        # Their motors.
        self.hand_act = np.array([m.actuator(n).id for n in hand_names])

        # Where their angles are stored.
        self.hand_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in hand_names])

        # The body everything hangs from.
        self.pelvis = m.body("pelvis").id

        # The points under the feet that touch the floor.
        self.foot_geoms = [
            g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in FOOT_BODIES and m.geom_contype[g]
        ]

        # SONIC only works with the gains it knows.
        if servos == "sonic":
            # Replace the model's own.
            self._use_sonic_servos()

    def _use_sonic_servos(self):
        """SONIC's gains, torque limits, joint damping and friction, as in its own MuJoCo model."""

        # A shorthand.
        m = self.model

        # Joint by joint.
        for i, a in enumerate(self.act):
            # How strongly the motor pulls toward its target.
            m.actuator_gainprm[a, 0] = KP[i]

            # It pulls back in proportion to the angle, and brakes in proportion to the speed.
            m.actuator_biasprm[a, :3] = [0.0, -KP[i], -KD[i]]

            # The target may lie outside the joint's range, which is how SONIC pushes hard.
            m.actuator_ctrllimited[a] = 0

            # The force is limited instead...
            m.actuator_forcelimited[a] = 1

            # ...to what the real motor can do.
            m.actuator_forcerange[a] = [-TORQUE_LIMIT[i], TORQUE_LIMIT[i]]

            # A little drag in the joint.
            m.dof_damping[self.vadr[i]] = 0.05

            # A little friction, with less in the small wrist joints.
            m.dof_frictionloss[self.vadr[i]] = 0.1 if "wrist" in HW_JOINTS[i] else 0.2

    def reset_to(self, joint_pos: np.ndarray, root_quat: np.ndarray, hand_pos: np.ndarray | None = None):
        """Place the robot in a pose with its soles on the floor."""

        # Shorthands.
        m, d = self.model, self.data

        # Forget all earlier motion.
        mujoco.mj_resetData(m, d)

        # Which way the pelvis faces.
        d.qpos[3:7] = root_quat

        # The body joints.
        d.qpos[self.qadr] = joint_pos

        # Without a hand pose the hands stay open.
        if hand_pos is not None:
            # The finger joints.
            d.qpos[self.hand_qadr] = hand_pos

        # Start above the floor, measure the lowest sole point, and drop the robot by that much.

        # High enough for any pose.
        d.qpos[2] = 1.0

        # Compute where the feet are.
        mujoco.mj_kinematics(m, d)

        # The sole points are small spheres, so subtract their radius.
        lowest = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in self.foot_geoms)

        # Stop a millimetre above the floor.
        d.qpos[2] -= lowest - 0.001

        # The motors should hold the pose, not pull away from it.
        self.set_targets(joint_pos, hand_pos)

        # Update everything that depends on the pose.
        mujoco.mj_forward(m, d)

        # Start the clock.
        self.t = 0.0

    # Tell the motors where to go.
    def set_targets(self, joint_pos: np.ndarray, hand_pos: np.ndarray | None = None):
        # The body joints, in hardware order.
        self.data.ctrl[self.act] = joint_pos

        # Without a hand pose the hands stay as they are.
        if hand_pos is not None:
            # The finger joints.
            self.data.ctrl[self.hand_act] = hand_pos

    # Let the physics run.
    def advance(self, seconds: float):
        # As many steps as fit in the time.
        for _ in range(int(round(seconds / PHYSICS_DT))):
            # One physics step.
            mujoco.mj_step(self.model, self.data)

        # Our own clock.
        self.t += seconds

    # What the robot's sensors would report now.
    def state(self) -> RobotState:
        # A shorthand.
        d = self.data

        # Copies, because the simulation overwrites its own arrays.
        return RobotState(
            base_quat=d.qpos[3:7].copy(),
            base_ang_vel=d.qvel[3:6].copy(),
            q=d.qpos[self.qadr].copy(),
            dq=d.qvel[self.vadr].copy(),
        )

    # What each motor delivers (Nm).
    def joint_torques(self) -> np.ndarray:
        # In hardware order.
        return self.data.actuator_force[self.act].copy()

    # Height of the pelvis above the floor (m).
    def pelvis_height(self) -> float:
        # The third number of the pose.
        return float(self.data.qpos[2])

    def tilt(self) -> float:
        """Angle between the pelvis and vertical (rad)."""

        # How much of the pelvis's own up direction points up.
        up = self.data.xmat[self.pelvis].reshape(3, 3)[2, 2]

        # Clipped, because rounding can push it just past 1.
        return float(np.arccos(np.clip(up, -1, 1)))

    def com_margin(self) -> float:
        """Horizontal distance (m) from the centre of mass to the middle of the feet; small means well balanced."""

        # A shorthand.
        d = self.data

        # The point halfway between the feet, seen from above.
        feet = np.mean([d.xpos[self.model.body(b).id][:2] for b in FOOT_BODIES], axis=0)

        # How far the CoM is from it.
        return float(np.linalg.norm(d.subtree_com[self.pelvis][:2] - feet))

    # Is it down?
    def fallen(self) -> bool:
        # Either too low or too far over.
        return self.pelvis_height() < FALLEN_HEIGHT or self.tilt() > FALLEN_TILT
