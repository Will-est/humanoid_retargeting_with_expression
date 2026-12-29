"""Perform a Reference in simulation: SONIC drives the free-standing G1 through it."""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
import dataclasses
from pathlib import Path

# Installed packages.
import numpy as np

# Our own code.
from .physics_sim import FreeG1Sim
from .reference import CONTROL_HZ, Reference
from .sonic import SonicController

# The time between two control steps (s).
DT = 1.0 / CONTROL_HZ

# How long it stands in the first pose before the motion starts (s).
HOLD_S = 1.0


@dataclasses.dataclass
class TrackResult:
    """What the robot did, one row per control tick. `ref_frame` is the reference frame it was following."""

    # Time since the motion started (s).
    t: np.ndarray

    # The full pose, as MuJoCo stores it.
    qpos: np.ndarray

    # What SONIC asked the 29 body joints to do (rad).
    target: np.ndarray

    # To compare the robot with the reference.
    ref_frame: np.ndarray

    # How far the pelvis leans (rad).
    tilt: np.ndarray

    # When it fell (s), or None if it stayed up.
    fall_time: float | None

    # Write everything to one compressed .npz file.
    def save(self, path: str | Path) -> None:
        # Each field becomes an array. Leave out a fall that never happened.
        np.savez_compressed(path, **{k: v for k, v in dataclasses.asdict(self).items() if v is not None})


# Simulate the whole motion, including anything after a fall.
def track(ref: Reference) -> TrackResult:
    # A robot that can fall.
    sim = FreeG1Sim()

    # Begin in the first pose of the motion.
    sim.reset_to(ref.joint_pos[0], ref.root_quat[0], ref.hands[0])

    # SONIC, paused on that pose.
    controller = SonicController(ref)

    # Let SONIC settle in the first pose before the performance starts.

    # For one second.
    for _ in range(int(HOLD_S * CONTROL_HZ)):
        # SONIC balances the robot, and the hands are already in place.
        sim.set_targets(controller.act(sim.state()), ref.hands[0])

        # Let the physics run for one tick.
        sim.advance(DT)

    # Start the motion, facing the way the robot faces now.
    controller.start(sim.state())

    # Count time from here.
    start = sim.t

    # Follow the reference tick by tick, noting the first moment it falls.

    # A list for each quantity.
    log = {name: [] for name in ("t", "qpos", "target", "ref_frame", "tilt")}

    # Not fallen yet.
    fall_time = None

    # One round per frame.
    for k in range(1, ref.n_frames):
        # Ask SONIC what to do.
        target = controller.act(sim.state())

        # The body follows SONIC, and the hands follow the reference.
        sim.set_targets(target, ref.hands[k])

        # Let the physics run for one tick.
        sim.advance(DT)

        # What to remember of this tick.
        for name, value in (
            ("t", sim.t - start),
            ("qpos", sim.data.qpos.copy()),
            ("target", target),
            ("ref_frame", controller.frame),
            ("tilt", sim.tilt()),
        ):
            # Add it to its list.
            log[name].append(value)

        # Only the first time counts.
        if fall_time is None and sim.fallen():
            # Note when it happened.
            fall_time = sim.t - start

    # One array per quantity.
    return TrackResult(**{name: np.array(values) for name, values in log.items()}, fall_time=fall_time)
