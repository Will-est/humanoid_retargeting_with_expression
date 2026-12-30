"""Read named G1 joint-pose waypoints from a CSV and sample them at 50 Hz."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .reference import HW_JOINTS, MIN_FRAMES, N_HANDS, Reference

# Define the expected CSV header groups so columns can be matched by name and
# reordered into the canonical hardware layout regardless of how the CSV was authored.
_ROOT_POS = ("root_x", "root_y", "root_z")
_ROOT_QUAT = ("quat_w", "quat_x", "quat_y", "quat_z")
_JOINTS = tuple(f"joint_{name}" for name in HW_JOINTS)
_HANDS = tuple(f"hand_{i}" for i in range(N_HANDS))
_REQUIRED = ("frame", *_ROOT_POS, *_ROOT_QUAT, *_JOINTS)


def load_waypoints(path: str | Path) -> Reference:
    """Load a waypoint CSV and sample it at the control frequency.

    Positions and joint angles are linearly interpolated while root rotations
    use spherical linear interpolation across the 50 Hz frame timeline.

    Args:
        path: CSV file with required root and named joint columns. Hand columns
            may be omitted or supplied as a complete set.

    Returns:
        A validated Reference sampled at 50 Hz.

    Raises:
        ValueError: If the CSV columns, rows, frame indices, or values are
            invalid.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as file:
        # Start by validating the header: reject duplicate names, missing
        # required columns, unexpected columns, or partial hand column sets.
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: waypoint CSV has duplicate column names")

        missing = set(_REQUIRED) - set(fields)
        hand_fields = set(_HANDS) & set(fields)
        unexpected = set(fields) - set(_REQUIRED) - set(_HANDS)
        if missing or unexpected or hand_fields not in (set(), set(_HANDS)):
            details = []
            if missing:
                details.append(f"missing columns: {', '.join(sorted(missing))}")
            if unexpected:
                details.append(f"unexpected columns: {', '.join(sorted(unexpected))}")
            if hand_fields and hand_fields != set(_HANDS):
                details.append("include all hand_0 through hand_13 columns, or none")
            raise ValueError(f"{path}: invalid waypoint columns ({'; '.join(details)})")

        # Next, read every non-empty row and parse the named columns into lists
        # ordered by HW_JOINTS so downstream code does not depend on CSV order.
        frames, root_pos, root_quat, joint_pos, hands = [], [], [], [], []
        for row in reader:
            if row is None or all(value is None or not value.strip() for value in row.values()):
                continue
            if None in row or any(value is None or not value.strip() for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: every waypoint field must have a value")
            try:
                frames.append(float(row["frame"]))
                root_pos.append([float(row[name]) for name in _ROOT_POS])
                root_quat.append([float(row[name]) for name in _ROOT_QUAT])
                joint_pos.append([float(row[name]) for name in _JOINTS])
                if hand_fields:
                    hands.append([float(row[name]) for name in _HANDS])
            except ValueError as error:
                raise ValueError(f"{path}:{reader.line_num}: waypoint fields must be numeric") from error

    # Once the rows are loaded, check that the frame timeline starts at 0,
    # advances in strictly increasing whole frames, and spans at least MIN_FRAMES.
    if not frames:
        raise ValueError(f"{path}: waypoint CSV has no data rows")

    frames = np.asarray(frames)
    if not np.isfinite(frames).all() or not np.equal(frames, np.floor(frames)).all():
        raise ValueError(f"{path}: frame values must be finite whole numbers")
    frames = frames.astype(int)
    if frames[0] != 0 or np.any(np.diff(frames) <= 0):
        raise ValueError(f"{path}: frames must start at 0 and increase strictly")
    if frames[-1] + 1 < MIN_FRAMES:
        raise ValueError(f"{path}: waypoints must span at least {MIN_FRAMES} frames")

    # Verify that every waypoint pose is finite and every pelvis quaternion is
    # normalized before interpolating between them.
    root_pos = np.asarray(root_pos)
    root_quat = np.asarray(root_quat)
    joint_pos = np.asarray(joint_pos)
    if not all(np.isfinite(values).all() for values in (root_pos, root_quat, joint_pos)):
        raise ValueError(f"{path}: waypoint values must be finite")
    if not np.allclose(np.linalg.norm(root_quat, axis=1), 1.0, atol=1e-3):
        raise ValueError(f"{path}: each root quaternion must have unit length")

    # Finally, expand the sparse keyframes onto every 50 Hz frame through the
    # final waypoint: linearly interpolate positions, joints, and hands, and
    # use SLERP for root orientations (converting to SciPy's xyzw order and back).
    sampled_frames = np.arange(frames[-1] + 1)

    def interpolate(values: np.ndarray) -> np.ndarray:
        return np.stack(
            [np.interp(sampled_frames, frames, values[:, column]) for column in range(values.shape[1])],
            axis=1,
        )

    rotations = Rotation.from_quat(root_quat[:, [1, 2, 3, 0]])
    sampled_quat = Slerp(frames, rotations)(sampled_frames).as_quat()[:, [3, 0, 1, 2]]
    sampled_hands = interpolate(np.asarray(hands)) if hands else np.zeros((len(sampled_frames), N_HANDS))
    return Reference(
        interpolate(joint_pos),
        interpolate(root_pos),
        sampled_quat,
        sampled_hands,
    )
