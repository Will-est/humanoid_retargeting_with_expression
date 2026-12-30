"""Retarget and process G1 reference motions.

Run with a waypoint CSV or a saved Reference NPZ:

    humanoid-retarget waypoints.csv --out output
    humanoid-retarget motion.npz --out output
    humanoid-retarget motion.npz --out output --apply-sim --video
    humanoid-retarget motion.npz --out out --export

All generated files are written under the required ``--out`` directory.

"""

from __future__ import annotations

import argparse
from pathlib import Path

from .math_physics.kinematics import full_poses
from .math_physics.physics_sim import FreeG1Sim
from .retarget.retarget import retarget
from .retarget.track import track as apply_sim
from .scripts.check_export import check_export
from .scripts.export import export, slow_down
from .scripts.video import write_video
from .tools.reference import Reference
from .tools.waypoints import load_waypoints


def main():
    """Parse command-line options and run the requested motion operations."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("reference", type=Path, help="a waypoint .csv or a Reference .npz file")

    p.add_argument("--out", type=Path, required=True, help="folder for everything that gets written")

    p.add_argument("--as-is", action="store_true", help="skip retargeting, to compare against the original motion")

    p.add_argument(
        "--apply-sim",
        action="store_true",
        help="run SONIC with the motion in MuJoCo physics simulation",
    )

    p.add_argument("--video", action="store_true", help="render the motion to a video")

    p.add_argument("--export", action="store_true", help="write the real robot's files, and test them in simulation")

    p.add_argument("--speed", type=float, default=1.0, help="playback speed of the export, 0.1 to 1")

    a = p.parse_args()

    if not 0.1 <= a.speed <= 1.0:
        p.error("--speed must be between 0.1 and 1")

    a.out.mkdir(parents=True, exist_ok=True)

    # First, normalize whichever input format the caller provided into the same
    # validated 50 Hz Reference so every downstream stage works identically.
    if a.reference.suffix.lower() == ".csv":
        ref = load_waypoints(a.reference)
    elif a.reference.suffix.lower() == ".npz":
        ref = Reference.load(a.reference)
    else:
        p.error("the input must be a waypoint .csv or a Reference .npz file")

    # Next, retarget the motion unless --as-is was passed for comparison, saving
    # the result and carrying it forward into every remaining step.
    if not a.as_is:
        ref = retarget(ref).reference

        ref.save(a.out / "retargeted.npz")

        print(f"wrote {a.out / 'retargeted.npz'}")

    # Optionally run SONIC in closed-loop MuJoCo physics to test whether the
    # motion stays upright on a free-standing robot.
    if a.apply_sim:
        result = apply_sim(ref)

        result.save(a.out / "tracked.npz")

        print("stayed up" if result.fall_time is None else f"fell at {result.fall_time:.1f} s")

    # If video output was requested, render the simulated rollout when available;
    # otherwise render the kinematic poses directly from the Reference.
    if a.video:
        qpos = result.qpos if a.apply_sim else full_poses(ref, FreeG1Sim())
        write_video(qpos, a.out / "motion.mp4")

        print(f"wrote {a.out / 'motion.mp4'}")

    # Finally, when exporting for hardware, optionally slow down the clip, write
    # the deployer folder, and rehearse those exact files in simulation.
    if a.export:
        folder = a.out / "robot" / a.reference.stem

        export(ref if a.speed == 1.0 else slow_down(ref, a.speed), folder)

        print(f"wrote {folder}: {check_export(folder)}")


if __name__ == "__main__":
    main()
