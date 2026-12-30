"""Simulate SONIC tracking a Reference with a free-standing G1."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from ..math_physics.physics_sim import FreeG1Sim
from ..tools.reference import CONTROL_HZ, Reference
from .sonic import SonicController

# Control period (20 ms at 50 Hz) and initial settling hold before playback.
DT = 1.0 / CONTROL_HZ

HOLD_S = 1.0


@dataclasses.dataclass
class TrackResult:
    """Store per-tick simulation results.

    Attributes:
        t: Elapsed motion time in seconds.
        qpos: Full MuJoCo pose at each tick.
        target: SONIC's body joint targets in radians.
        ref_frame: Reference frame followed at each tick.
        tilt: Pelvis tilt in radians.
        fall_time: First fall time in seconds, or ``None`` if upright.
    """

    t: np.ndarray

    qpos: np.ndarray

    target: np.ndarray

    ref_frame: np.ndarray

    tilt: np.ndarray

    fall_time: float | None

    def save(self, path: str | Path) -> None:
        """Save the recorded arrays as a compressed NPZ archive.

        Args:
            path: Destination file path.
        """
        np.savez_compressed(path, **{k: v for k, v in dataclasses.asdict(self).items() if v is not None})


def track(ref: Reference) -> TrackResult:
    """Simulate SONIC tracking a reference motion.

    The simulation continues through the full motion even after a fall so the
    caller can inspect or render the entire trajectory.

    Args:
        ref: Motion to perform.

    Returns:
        Per-tick poses, targets, tilt, and fall time.
    """
    # Place the free-standing robot in the opening pose and instantiate SONIC
    # paused on frame 0 so the robot can settle before motion begins.
    sim = FreeG1Sim()

    sim.reset_to(ref.joint_pos[0], ref.root_quat[0], ref.hands[0])

    controller = SonicController(ref)

    # Hold the starting pose for HOLD_S seconds so the controller stabilizes
    # contact forces and builds a clean history window before advancing.
    for _ in range(int(HOLD_S * CONTROL_HZ)):
        sim.set_targets(controller.act(sim.state()), ref.hands[0])

        sim.advance(DT)

    # Now align the reference heading to the settled robot, mark t = 0, and
    # step through the rest of the clip while logging kinematics and balance.
    controller.start(sim.state())

    start = sim.t

    log = {name: [] for name in ("t", "qpos", "target", "ref_frame", "tilt")}

    fall_time = None

    for k in range(1, ref.n_frames):
        target = controller.act(sim.state())

        sim.set_targets(target, ref.hands[k])

        sim.advance(DT)

        for name, value in (
            ("t", sim.t - start),
            ("qpos", sim.data.qpos.copy()),
            ("target", target),
            ("ref_frame", controller.frame),
            ("tilt", sim.tilt()),
        ):
            log[name].append(value)

        # Timestamp the first fall if the robot loses balance, but keep stepping
        # through the clip so the recorded trajectory stays full length.
        if fall_time is None and sim.fallen():
            fall_time = sim.t - start

    return TrackResult(**{name: np.array(values) for name, values in log.items()}, fall_time=fall_time)
