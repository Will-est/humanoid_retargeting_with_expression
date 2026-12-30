"""Rehearse exported motions in simulation under the deployer's safety limits."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..math_physics.physics_sim import FreeG1Sim
from ..tools.reference import CONTROL_HZ, Reference
from ..tools.robot import ACTION_SCALE, DEFAULT_ANGLES
from ..retarget.sonic import HW_OF_ISAAC, ISAAC_OF_HW, SonicController

# Control period and safety limits mirroring the real robot deployer: raw policy
# action clipping, per-tick joint target slew limiting, sustained tilt and joint
# velocity trip thresholds, and the pre-playback settling pause.
DT = 1.0 / CONTROL_HZ

ACTION_CLIP = 6.0

TARGET_SLEW = 0.25

MAX_TILT = np.deg2rad(60)

MAX_TILT_TICKS = 10

MAX_JOINT_SPEED = 35.0

PAUSE_S = 2.0


def check_export(folder: Path) -> dict:
    """Rehearse an exported motion in simulation with configured limits.

    Args:
        folder: Directory containing the exported CSV files.

    Returns:
        A dictionary with fall, trip, tilt, clipping, and target-slew results.
    """
    # Read the exported CSVs straight from disk just as the hardware deployer
    # does, then map joint positions and velocities from IsaacLab order back
    # into hardware order to reconstruct a Reference.
    joint_pos, joint_vel, quat, pos = (
        np.loadtxt(folder / f"{name}.csv", delimiter=",", skiprows=1)
        for name in ("joint_pos", "joint_vel", "body_quat", "body_pos")
    )

    ref = Reference(
        joint_pos[:, ISAAC_OF_HW],
        pos[:, :3],
        quat[:, :4],
        joint_vel=joint_vel[:, ISAAC_OF_HW],
    )

    # Start the robot in the neutral standing pose aligned to the motion's
    # opening orientation, with SONIC paused until the pre-play hold finishes.
    sim = FreeG1Sim()

    sim.reset_to(DEFAULT_ANGLES, ref.root_quat[0])

    controller = SonicController(ref)

    result = {
        "fell": False,
        "trip": None,
        "max_tilt_deg": 0.0,
        "clipped": 0,
        "slowed": 0,
    }

    last, tilted = None, 0

    pause = round(PAUSE_S * CONTROL_HZ)

    # Run through the initial hold followed by the entire exported motion,
    # unpausing SONIC once the hold elapses just like pressing play on hardware.
    for tick in range(pause + ref.n_frames - 1):
        if tick == pause:
            controller.start(sim.state())

        state = sim.state()

        # Monitor the deployer's safety trips: excessive joint speed or a
        # pelvis tilt that persists past MAX_TILT_TICKS consecutive ticks.
        tilted = tilted + 1 if sim.tilt() > MAX_TILT else 0

        if np.abs(state.dq).max() > MAX_JOINT_SPEED:
            result["trip"] = result["trip"] or "joint speed"

        if tilted >= MAX_TILT_TICKS:
            result["trip"] = result["trip"] or "tilt"

        # Query SONIC, then apply the deployer's action clip and per-tick joint
        # slew limit while counting how often either safeguard intervenes.
        controller.act(state)

        action = np.clip(controller.last_action, -ACTION_CLIP, ACTION_CLIP)

        result["clipped"] += int((action != controller.last_action).sum())

        wanted = DEFAULT_ANGLES + action[ISAAC_OF_HW] * ACTION_SCALE

        target = (
            wanted
            if last is None
            else np.clip(wanted, last - TARGET_SLEW, last + TARGET_SLEW)
        )

        result["slowed"] += int((target != wanted).sum())

        last = target

        # Write the actually applied, limited action back into controller
        # history so the next decoder tick sees what the actuators really got.
        controller.last_action = ((target - DEFAULT_ANGLES) / ACTION_SCALE)[HW_OF_ISAAC]

        # Advance physics by one control step and update peak tilt and fall status.
        sim.set_targets(target)

        sim.advance(DT)

        result["max_tilt_deg"] = max(
            result["max_tilt_deg"], float(np.degrees(sim.tilt()))
        )

        result["fell"] = result["fell"] or sim.fallen()

    return result
