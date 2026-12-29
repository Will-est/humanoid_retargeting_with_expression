"""Retarget one saved Reference, and optionally perform it in simulation or export it for the real robot.

    python -m retargeting motion.npz --out folder
    python -m retargeting motion.npz --out folder --track --video
    python -m retargeting motion.npz --out folder --export --speed 0.5

Everything is written to the --out folder.
"""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
import argparse
from pathlib import Path

# Our own code.
from .check_export import check_export
from .export import export, slow_down
from .kinematics import full_poses
from .physics_sim import FreeG1Sim
from .reference import Reference
from .retarget import retarget
from .track import track
from .video import write_video


# Read the options and do each thing they ask for.
def main():
    # The text at the top of this file doubles as the help.
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # The motion to work on.
    p.add_argument("reference", type=Path, help="a file written by Reference.save()")

    # There is no default, so nothing gets written by surprise.
    p.add_argument("--out", type=Path, required=True, help="folder for everything that gets written")

    # For comparisons.
    p.add_argument("--as-is", action="store_true", help="skip retargeting, to compare against the original motion")

    # Slower, because it simulates the robot.
    p.add_argument("--track", action="store_true", help="perform it with SONIC in simulation")

    # Can be used with or without --track.
    p.add_argument("--video", action="store_true", help="film the motion (what SONIC did, with --track)")

    # The files are tested right after they are written.
    p.add_argument("--export", action="store_true", help="write the real robot's files, and test them in simulation")

    # A slower motion is safer on the real robot.
    p.add_argument("--speed", type=float, default=1.0, help="playback speed of the export, 0.1 to 1")

    # Read them.
    a = p.parse_args()

    # Never faster than real time, and not so slow that it stops being the same motion.
    if not 0.1 <= a.speed <= 1.0:
        # Stop with a message about the option.
        p.error("--speed must be between 0.1 and 1")

    # The folder may exist already.
    a.out.mkdir(parents=True, exist_ok=True)

    # The motion to use: retargeted unless asked otherwise.

    # The input.
    ref = Reference.load(a.reference)

    # This is the normal case.
    if not a.as_is:
        # Make it balanceable.
        ref = retarget(ref).reference

        # Keep the result, so it can be used elsewhere.
        ref.save(a.out / "retargeted.npz")

        # Say where it is.
        print(f"wrote {a.out / 'retargeted.npz'}")

    # Perform it.
    if a.track:
        # Simulate it.
        result = track(ref)

        # Keep what the robot did.
        result.save(a.out / "tracked.npz")

        # The most important result.
        print("stayed up" if result.fall_time is None else f"fell at {result.fall_time:.1f} s")

    # Film what SONIC did, or the motion itself.
    if a.video:
        # Without SONIC there is no physics, so the robot simply takes each pose.
        write_video(result.qpos if a.track else full_poses(ref, FreeG1Sim()), a.out / "motion.mp4")

        # Say where it is.
        print(f"wrote {a.out / 'motion.mp4'}")

    # Write the robot's files, and rehearse them.
    if a.export:
        # Named after the input, because the deployer shows folder names.
        folder = a.out / "robot" / a.reference.stem

        # Slow it down only if asked.
        export(ref if a.speed == 1.0 else slow_down(ref, a.speed), folder)

        # Test the files themselves, not the motion in memory.
        print(f"wrote {folder}: {check_export(folder)}")


# Only when run as a program, not when imported.
if __name__ == "__main__":
    # Start.
    main()
