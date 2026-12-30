"""Export a Reference in the motion-folder format for the SONIC G1 deployer.

On the robot, pass the output folder to the deployer:

    ./deploy.sh --input-type keyboard --motion-data <folder> real

Press ``]`` to start control, ``N``/``P`` to select a motion, ``T`` to play,
and ``O`` to stop. Hand joints are omitted because keyboard mode has no hand
command channel.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..math_physics.physics_sim import FreeG1Sim
from ..tools.reference import CONTROL_HZ, Reference
from ..tools.robot import DEFAULT_ANGLES, N
from ..math_physics.rotations import heading_quat
from ..retarget.sonic import HW_OF_ISAAC

# Durations (in seconds) of the standing hold and smooth transition ramp added
# before and after every exported motion.
HOLD_S, RAMP_S = 0.5, 2.0

# The 14 IsaacLab body indices expected by the deployer: the pelvis (0)
# followed by each exported joint's child body.
BODIES = [0, 4, 10, 18, 5, 11, 19, 9, 16, 22, 28, 17, 23, 29]


def _slerp(times: np.ndarray, quats: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Interpolate wxyz quaternions at requested times.

    Args:
        times: Sample times corresponding to the input quaternions.
        quats: Input quaternions in wxyz order.
        at: Times at which to interpolate.

    Returns:
        Interpolated quaternions in wxyz order.
    """
    # Convert from our wxyz convention to SciPy's xyzw order for SLERP, then
    # convert the interpolated orientations back to wxyz.
    return Slerp(times, Rotation.from_quat(quats[:, [1, 2, 3, 0]]))(at).as_quat()[:, [3, 0, 1, 2]]


def slow_down(ref: Reference, speed: float) -> Reference:
    """Resample a motion at a slower playback rate while retaining 50 Hz.

    Args:
        ref: Motion to resample.
        speed: Playback rate; ``0.5`` produces half-speed playback.

    Returns:
        Resampled motion with joint velocities scaled to the playback rate.
    """
    # Step along the original frame axis in increments of `speed` so the output
    # stays at 50 Hz while taking longer to traverse the same motion, scaling
    # joint velocities by the same factor to remain physically consistent.
    old = np.arange(ref.n_frames, dtype=float)

    new = np.arange(0.0, ref.n_frames - 1 + 1e-9, speed)

    def resample(values):
        return np.stack([np.interp(new, old, column) for column in values.T], axis=1)

    return Reference(
        resample(ref.joint_pos),
        resample(ref.root_pos),
        _slerp(old, ref.root_quat, new),
        resample(ref.hands),
        resample(ref.joint_vel) * speed,
    )


def add_ramps(ref: Reference) -> Reference:
    """Add standing holds and smooth transitions before and after the motion.

    Args:
        ref: Motion to wrap with standing-pose transitions.

    Returns:
        Motion with a standing hold, eased start and end, and a final standing
        hold. Hand poses remain fixed to the first and last input frames.
    """
    # Measure the robot's natural standing pelvis height once so both the lead-in
    # and lead-out stand cleanly on the floor.
    sim = FreeG1Sim()

    sim.reset_to(DEFAULT_ANGLES, np.array([1.0, 0, 0, 0]))

    height = sim.pelvis_height()

    def lead_in(end: int):
        """Build the hold and transition at one end of the motion.

        Args:
            end: ``0`` for the start or ``-1`` for the end.

        Returns:
            Joint positions, root positions and rotations, hands, and joint
            velocities for this transition.
        """
        # Stand upright at this endpoint's horizontal position and yaw heading,
        # discarding any pitch or roll tilt from the motion itself.
        joints, pos, quat = ref.joint_pos[end], ref.root_pos[end], ref.root_quat[end]

        stand_pos, stand_quat = np.r_[pos[:2], height], heading_quat(quat)

        # Build the normalized progress parameter `u` covering the static hold
        # and the ramp, running 0 -> 1 at the start and 1 -> 0 at the end.
        ramp_ticks, still = round(RAMP_S * CONTROL_HZ), np.zeros(round(HOLD_S * CONTROL_HZ))

        u = np.arange(ramp_ticks) / ramp_ticks

        u = np.r_[still, u] if end == 0 else np.r_[1 - u, still]

        # Shape `u` with a cubic smoothstep curve and its analytic derivative so
        # joint velocities start and finish at zero without a sudden jerk.
        ease = (u * u * (3 - 2 * u))[:, None]

        speed = (6 * u * (1 - u))[:, None] / RAMP_S * (1 if end == 0 else -1)

        return (
            DEFAULT_ANGLES + ease * (joints - DEFAULT_ANGLES),
            stand_pos + ease * (pos - stand_pos),
            _slerp(np.array([0.0, 1.0]), np.array([stand_quat, quat]), ease[:, 0]),
            np.tile(ref.hands[end], (len(u), 1)),
            speed * (joints - DEFAULT_ANGLES),
        )

    # Concatenate the opening hold/ramp, the motion itself, and the closing ramp/hold.
    motion = (ref.joint_pos, ref.root_pos, ref.root_quat, ref.hands, ref.joint_vel)

    return Reference(*(np.concatenate(parts) for parts in zip(lead_in(0), motion, lead_in(-1))))


def _body_motion(ref: Reference):
    """Compute world poses and velocities for the deployer's 14 bodies.

    Args:
        ref: Motion used to pose the simulated robot.

    Returns:
        Position, quaternion, linear-velocity, and angular-velocity arrays.
    """
    sim = FreeG1Sim()

    m, d = sim.model, sim.data

    # Map the deployer's IsaacLab body indices into MuJoCo body IDs: the pelvis
    # first, then each selected joint's child body via the hardware-to-IsaacLab map.
    ids = [sim.pelvis] + [int(m.jnt_bodyid[sim.jid[HW_OF_ISAAC[i - 1]]]) for i in BODIES[1:]]

    T = ref.n_frames

    pos, quat = np.zeros((T, len(ids), 3)), np.zeros((T, len(ids), 4))

    # Replay every frame through forward kinematics to record world positions
    # and orientations for all 14 bodies.
    for k in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[sim.qadr] = ref.root_pos[k], ref.root_quat[k], ref.joint_pos[k]

        mujoco.mj_kinematics(m, d)

        pos[k], quat[k] = d.xpos[ids], d.xquat[ids]

    # From those per-frame poses, estimate world linear velocities via central
    # differences and angular velocities from consecutive quaternion steps.
    before, after = np.maximum(np.arange(T) - 1, 0), np.minimum(np.arange(T) + 1, T - 1)

    linear = (pos[after] - pos[before]) * CONTROL_HZ / np.maximum(1, after - before)[:, None, None]

    q1, q0 = (
        Rotation.from_quat(quat[k].reshape(-1, 4)[:, [1, 2, 3, 0]])
        for k in (after, np.maximum(0, after - 1))
    )

    angular = ((q1 * q0.inv()).as_rotvec() * CONTROL_HZ).reshape(T, len(ids), 3)

    # Flip any quaternion with a negative scalar part into the w >= 0 hemisphere
    # expected by the deployer (q and -q represent the same rotation).
    quat *= np.where(quat[..., :1] < 0, -1.0, 1.0)

    return pos, quat, linear, angular


def _write_csv(path: Path, names: list[str], rows: np.ndarray) -> None:
    """Write flattened frame data with a CSV header.

    Args:
        path: Destination CSV path.
        names: Header names for each output column.
        rows: Frame data whose trailing dimensions are flattened.
    """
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
    """Write SONIC motion files and return the ramped Reference.

    Args:
        ref: Motion to export.
        folder: Destination motion folder.

    Returns:
        The ramped motion represented by the exported files.
    """
    folder.mkdir(parents=True, exist_ok=True)

    # First wrap the motion with standing lead-in and lead-out ramps, then
    # compute the 14-body world kinematics needed alongside the joint tracks.
    ref = add_ramps(ref)

    pos, quat, linear, angular = _body_motion(ref)

    # Write joint positions and velocities reordered into IsaacLab joint order,
    # followed by the four per-body position, orientation, and velocity tables.
    _write_csv(
        folder / "joint_pos.csv",
        [f"joint_{i}" for i in range(N)],
        ref.joint_pos[:, HW_OF_ISAAC],
    )

    _write_csv(
        folder / "joint_vel.csv",
        [f"joint_vel_{i}" for i in range(N)],
        ref.joint_vel[:, HW_OF_ISAAC],
    )

    for name, column, values, axes in (
        ("body_pos", "", pos, "xyz"),
        ("body_quat", "", quat, "wxyz"),
        ("body_lin_vel", "vel_", linear, "xyz"),
        ("body_ang_vel", "angvel_", angular, "xyz"),
    ):
        names = [f"body_{b}_{column}{axis}" for b in range(len(BODIES)) for axis in axes]

        _write_csv(folder / f"{name}.csv", names, values)

    # Finish by writing the metadata summary that the deployer inspects on load.
    indexes = " ".join(f"{i:2d}" for i in BODIES)

    (folder / "metadata.txt").write_text(
        f"Metadata for: {folder.name}\n{'=' * (14 + len(folder.name))}\n\nBody part indexes:\n[{indexes}]\n\n"
        f"Total timesteps: {ref.n_frames}\n\nJoint order: IsaacLab. 50 Hz.\n",
        encoding="utf-8",
    )

    return ref
