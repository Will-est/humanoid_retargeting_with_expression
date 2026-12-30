"""Generate matching example waypoint CSV and Reference NPZ files."""

import csv
from pathlib import Path

from humanoid_retargeting_with_expression.tools.reference import HW_JOINTS
from humanoid_retargeting_with_expression.tools.robot import DEFAULT_ANGLES
from humanoid_retargeting_with_expression.tools.waypoints import load_waypoints


def main() -> None:
    """Write a small left-arm motion in CSV and NPZ formats."""
    examples_dir = Path(__file__).resolve().parent
    csv_path = examples_dir / "example_waypoints.csv"
    npz_path = examples_dir / "example_reference.npz"

    # Build the standard header expected by load_waypoints: frame index, pelvis
    # position and wxyz orientation, and every named hardware joint.
    columns = [
        "frame",
        "root_x",
        "root_y",
        "root_z",
        "quat_w",
        "quat_x",
        "quat_y",
        "quat_z",
        *(f"joint_{name}" for name in HW_JOINTS),
    ]

    # Write three keyframes spanning one second at 50 Hz that raise and lower
    # the left shoulder from the neutral standing pose.
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for frame, shoulder_pitch in ((0, 0.2), (25, -0.5), (49, 0.2)):
            joints = DEFAULT_ANGLES.copy()
            joints[HW_JOINTS.index("left_shoulder_pitch")] = shoulder_pitch
            writer.writerow(
                [frame, 0, 0, 0.8, 1, 0, 0, 0, *joints]
            )

    # Parse the CSV back through the same loader the CLI uses so the companion
    # NPZ file holds the exact 50 Hz sampled trajectory.
    reference = load_waypoints(csv_path)
    reference.save(npz_path)
    print(f"Wrote {csv_path}")
    print(f"Wrote {npz_path}")


if __name__ == "__main__":
    main()
