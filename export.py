"""Write a Reference as a motion folder for the real G1, in the format NVIDIA's SONIC deployer reads.

On the robot, give the deployer the folder that holds the exports:

    ./deploy.sh --input-type keyboard --motion-data <folder> real

then `]` starts control, `N`/`P` pick a motion, `T` plays it and `O` stops. The Dex3 hands are not exported, because
the deployer's keyboard mode has no channel for them.
"""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
from pathlib import Path

# Installed packages.
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# Our own code.
from .physics_sim import FreeG1Sim
from .reference import CONTROL_HZ, Reference
from .robot import DEFAULT_ANGLES, N
from .rotations import heading_quat
from .sonic import HW_OF_ISAAC

# The deployer starts from SONIC's standing pose, so every export holds it, eases into the motion, and eases back.
HOLD_S, RAMP_S = 0.5, 2.0

# The 14 bodies in NVIDIA's example files, by IsaacLab body index: 0 is the pelvis, i is the child of joint i-1.
BODIES = [0, 4, 10, 18, 5, 11, 19, 9, 16, 22, 28, 17, 23, 29]


def _slerp(times: np.ndarray, quats: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Interpolate w-first quaternions (scipy wants w last)."""

    # Change the order, interpolate, and change it back.
    return Slerp(times, Rotation.from_quat(quats[:, [1, 2, 3, 0]]))(at).as_quat()[:, [3, 0, 1, 2]]


def slow_down(ref: Reference, speed: float) -> Reference:
    """The same motion at `speed` times real time (0.5 = half speed), still at 50 Hz."""

    # The frame numbers of the motion.
    old = np.arange(ref.n_frames, dtype=float)

    # Where to read it. Steps below 1 give more frames, so it lasts longer.
    new = np.arange(0.0, ref.n_frames - 1 + 1e-9, speed)

    # Read every column at the new places.
    def resample(values):
        # Straight lines between the frames.
        return np.stack([np.interp(new, old, column) for column in values.T], axis=1)

    # The rotation needs its own interpolation. Joint speeds drop along with the playback speed.
    return Reference(
        resample(ref.joint_pos),
        resample(ref.root_pos),
        _slerp(old, ref.root_quat, new),
        resample(ref.hands),
        resample(ref.joint_vel) * speed,
    )


def add_ramps(ref: Reference) -> Reference:
    """Standing pose -> the motion -> standing pose. The hands stay as they are in the first and last frame."""

    # Needed only to measure the standing height.
    sim = FreeG1Sim()

    # Stand it on the floor.
    sim.reset_to(DEFAULT_ANGLES, np.array([1.0, 0, 0, 0]))

    # How high the pelvis is then.
    height = sim.pelvis_height()

    def lead_in(end: int):
        """Hold the standing pose at the motion's first (0) or last (-1) frame, then ease into that frame."""

        # The frame of the motion to connect to.
        joints, pos, quat = ref.joint_pos[end], ref.root_pos[end], ref.root_quat[end]

        # Stand at the same spot, facing the same way.
        stand_pos, stand_quat = np.r_[pos[:2], height], heading_quat(quat)

        # u goes from 0 (standing) to 1 (the motion), or back.

        # The length of the ramp, and the frames of standing still.
        ramp_ticks, still = round(RAMP_S * CONTROL_HZ), np.zeros(round(HOLD_S * CONTROL_HZ))

        # A straight line from 0 up to 1.
        u = np.arange(ramp_ticks) / ramp_ticks

        # At the start, stand and then ramp up. At the end, ramp down and then stand.
        u = np.r_[still, u] if end == 0 else np.r_[1 - u, still]

        # Smoothstep, and its slope for the joint speeds.

        # It starts and stops gently.
        ease = (u * u * (3 - 2 * u))[:, None]

        # Going back, the joints turn the other way.
        speed = (6 * u * (1 - u))[:, None] / RAMP_S * (1 if end == 0 else -1)

        # The five parts of a Reference, blended. The hands hold still.
        return (
            DEFAULT_ANGLES + ease * (joints - DEFAULT_ANGLES),
            stand_pos + ease * (pos - stand_pos),
            _slerp(np.array([0.0, 1.0]), np.array([stand_quat, quat]), ease[:, 0]),
            np.tile(ref.hands[end], (len(u), 1)),
            speed * (joints - DEFAULT_ANGLES),
        )

    # The same five parts of the motion itself.
    motion = (ref.joint_pos, ref.root_pos, ref.root_quat, ref.hands, ref.joint_vel)

    # Join the three pieces, part by part.
    return Reference(*(np.concatenate(parts) for parts in zip(lead_in(0), motion, lead_in(-1))))


def _body_motion(ref: Reference):
    """World position, orientation and velocities of the 14 bodies, from forward kinematics."""

    # Only used for posing.
    sim = FreeG1Sim()

    # Shorthands.
    m, d = sim.model, sim.data

    # The model's number for each of the 14 bodies.
    ids = [sim.pelvis] + [int(m.jnt_bodyid[sim.jid[HW_OF_ISAAC[i - 1]]]) for i in BODIES[1:]]

    # The number of frames.
    T = ref.n_frames

    # One row per frame, one column per body.
    pos, quat = np.zeros((T, len(ids), 3)), np.zeros((T, len(ids), 4))

    # Frame by frame.
    for k in range(T):
        # Put the robot in the pose of the reference.
        d.qpos[:3], d.qpos[3:7], d.qpos[sim.qadr] = ref.root_pos[k], ref.root_quat[k], ref.joint_pos[k]

        # Compute where its bodies are.
        mujoco.mj_kinematics(m, d)

        # Read off the 14 we need.
        pos[k], quat[k] = d.xpos[ids], d.xquat[ids]

    # The same finite differences as NVIDIA's code: central for positions, one frame back for rotations.

    # The frames on either side. At the ends, use the frame itself.
    before, after = np.maximum(np.arange(T) - 1, 0), np.minimum(np.arange(T) + 1, T - 1)

    # The distance travelled, divided by the time it took.
    linear = (pos[after] - pos[before]) * CONTROL_HZ / np.maximum(1, after - before)[:, None, None]

    # The rotations of all bodies in the next frame and the one before it, in scipy's order.
    q1, q0 = (Rotation.from_quat(quat[k].reshape(-1, 4)[:, [1, 2, 3, 0]]) for k in (after, np.maximum(0, after - 1)))

    # The turn between them, per second.
    angular = ((q1 * q0.inv()).as_rotvec() * CONTROL_HZ).reshape(T, len(ids), 3)

    # NVIDIA's files keep w positive.

    # A quaternion and its negative are the same rotation, so this changes nothing else.
    quat *= np.where(quat[..., :1] < 0, -1.0, 1.0)

    # In the order they are written.
    return pos, quat, linear, angular


# Write a table with a heading.
def _write_csv(path: Path, names: list[str], rows: np.ndarray) -> None:
    # One line per frame, and all numbers of a frame side by side.
    np.savetxt(
        path,
        rows.reshape(len(rows), -1),
        fmt="%.6f",
        delimiter=",",
        header=",".join(names),
        comments="",
        encoding="utf-8",
    )


def export(ref: Reference, folder: Path) -> Reference:
    """Write the motion, with its ramps, and return exactly what was written."""

    # The folder may exist already.
    folder.mkdir(parents=True, exist_ok=True)

    # Start and end standing.
    ref = add_ramps(ref)

    # The deployer also wants to know where the bodies are.
    pos, quat, linear, angular = _body_motion(ref)

    # The deployer copies joint rows straight into the encoder, so they must already be in IsaacLab order.

    # The joint angles.
    _write_csv(folder / "joint_pos.csv", [f"joint_{i}" for i in range(N)], ref.joint_pos[:, HW_OF_ISAAC])

    # The joint speeds.
    _write_csv(folder / "joint_vel.csv", [f"joint_vel_{i}" for i in range(N)], ref.joint_vel[:, HW_OF_ISAAC])

    # The four files about the bodies: name, prefix of the headings, values, and axes.
    for name, column, values, axes in (
        ("body_pos", "", pos, "xyz"),
        ("body_quat", "", quat, "wxyz"),
        ("body_lin_vel", "vel_", linear, "xyz"),
        ("body_ang_vel", "angvel_", angular, "xyz"),
    ):
        # A heading for every body and axis.
        names = [f"body_{b}_{column}{axis}" for b in range(len(BODIES)) for axis in axes]

        # Write it.
        _write_csv(folder / f"{name}.csv", names, values)

    # Spaced like NVIDIA's own files.
    indexes = " ".join(f"{i:2d}" for i in BODIES)

    # The deployer reads the body numbers from here.
    (folder / "metadata.txt").write_text(
        f"Metadata for: {folder.name}\n{'=' * (14 + len(folder.name))}\n\nBody part indexes:\n[{indexes}]\n\n"
        f"Total timesteps: {ref.n_frames}\n\nJoint order: IsaacLab. 50 Hz.\n",
        encoding="utf-8",
    )

    # With the ramps, unlike the reference that came in.
    return ref
