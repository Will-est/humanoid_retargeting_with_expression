"""Rehearse an exported motion in simulation, under the limits the real robot runs with."""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
from pathlib import Path

# Installed packages.
import numpy as np

# Our own code.
from .physics_sim import FreeG1Sim
from .reference import CONTROL_HZ, Reference
from .robot import ACTION_SCALE, DEFAULT_ANGLES
from .sonic import HW_OF_ISAAC, ISAAC_OF_HW, SonicController

# The time between two control steps (s).
DT = 1.0 / CONTROL_HZ

# Limits of our lab's safety patch for the deployer (humanoid-vip-lab, sonic/patches/0001).

# The largest network output that is passed on.
ACTION_CLIP = 6.0

# How far a joint target may move in one tick (rad).
TARGET_SLEW = 0.25

# Leaning further than this counts as falling.
MAX_TILT = np.deg2rad(60)

# For this many ticks in a row, it cuts the power.
MAX_TILT_TICKS = 10

# A joint this fast (rad/s) cuts the power at once.
MAX_JOINT_SPEED = 35.0

# How long the robot waits on the first frame before the motion starts (s).
PAUSE_S = 2.0


def check_export(folder: Path) -> dict:
    """Play the written files in simulation the way the robot would: paused on frame 0, then through the motion, with
    the safety patch's limits between SONIC and the motors. `trip` is why the real robot would have stopped."""

    # Read the files back, skipping the headings.
    joint_pos, joint_vel, quat, pos = (
        np.loadtxt(folder / f"{name}.csv", delimiter=",", skiprows=1)
        for name in ("joint_pos", "joint_vel", "body_quat", "body_pos")
    )

    # Undo the export: back to hardware joint order, and only the pelvis out of the 14 bodies.
    ref = Reference(joint_pos[:, ISAAC_OF_HW], pos[:, :3], quat[:, :4], joint_vel=joint_vel[:, ISAAC_OF_HW])

    # A robot that can fall.
    sim = FreeG1Sim()

    # It stands ready, facing the way the motion starts.
    sim.reset_to(DEFAULT_ANGLES, ref.root_quat[0])

    # The same controller as on the robot.
    controller = SonicController(ref)

    # What gets reported. The last two count how often a limit was needed.
    result = {"fell": False, "trip": None, "max_tilt_deg": 0.0, "clipped": 0, "slowed": 0}

    # The last joint targets, and for how many ticks it has leaned too far.
    last, tilted = None, 0

    # The wait in ticks.
    pause = round(PAUSE_S * CONTROL_HZ)

    # The wait, then the motion.
    for tick in range(pause + ref.n_frames - 1):
        # The wait is over.
        if tick == pause:
            # The operator presses play.
            controller.start(sim.state())

        # What the sensors say.
        state = sim.state()

        # The two conditions that make the patch cut power.

        # Count the ticks in a row.
        tilted = tilted + 1 if sim.tilt() > MAX_TILT else 0

        # Any joint counts.
        if np.abs(state.dq).max() > MAX_JOINT_SPEED:
            # Keep the first reason.
            result["trip"] = result["trip"] or "joint speed"

        # A short wobble is allowed.
        if tilted >= MAX_TILT_TICKS:
            # Keep the first reason.
            result["trip"] = result["trip"] or "tilt"

        # Clip the network's output, then limit how far each joint target moves in one tick.

        # Ask SONIC what to do. Its raw output is read below.
        controller.act(state)

        # Limit the raw output.
        action = np.clip(controller.last_action, -ACTION_CLIP, ACTION_CLIP)

        # Count the joints that were limited.
        result["clipped"] += int((action != controller.last_action).sum())

        # Turn the output into joint angles, in hardware order.
        wanted = DEFAULT_ANGLES + action[ISAAC_OF_HW] * ACTION_SCALE

        # Limit how fast the targets move. The first tick has nothing to compare with.
        target = wanted if last is None else np.clip(wanted, last - TARGET_SLEW, last + TARGET_SLEW)

        # Count the joints that were slowed.
        result["slowed"] += int((target != wanted).sum())

        # Remember for the next tick.
        last = target

        # The patch tells the decoder what was really applied.

        # Turn the limited targets back into a network output, in the network's joint order.
        controller.last_action = ((target - DEFAULT_ANGLES) / ACTION_SCALE)[HW_OF_ISAAC]

        # Send them to the motors.
        sim.set_targets(target)

        # Let the physics run for one tick.
        sim.advance(DT)

        # The worst lean so far.
        result["max_tilt_deg"] = max(result["max_tilt_deg"], float(np.degrees(sim.tilt())))

        # Once it has fallen, that stays true.
        result["fell"] = result["fell"] or sim.fallen()

    # What happened, for the caller to judge.
    return result
