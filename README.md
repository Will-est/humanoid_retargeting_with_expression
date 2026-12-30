# Humanoid Retargeting with Expression

This is my personal repo to translate reference full-body trajectories into feasible full-body actions. 

## Set up and run

### Installation
From the repository directory, create an environment and install the project:

```powershell
# env/package setup stuff
py -m venv .venv                
.\.venv\Scripts\Activate.ps1
python -m pip install -e .

# installing the larger mujuco and SONIC software
python -m humanoid_retargeting_with_expression.scripts.download
```

The download command places the model and network files in this repository's `g1_model` and `weights` folders.

### Running
To run, pass either a waypoint CSV (described below) or a `Reference` `.npz` file
([`reference.py`](tools/reference.py)) describing your full-body action:

```powershell
# retargeting a csv
python -m humanoid_retargeting_with_expression waypoints.csv --out output --export

# retargeting an npz
python -m humanoid_retargeting_with_expression motion.npz --out output --apply-sim --video
```

- `--export` writes the csv's that get deployed on the robot and checks in simulation if any issues popped up.
- `--apply-sim` runs the motion with SONIC and MuJoCo physics, and saves the result as `tracked.npz`.
- `--video` renders an MP4. Without `--apply-sim`, it renders the reference poses directly without physics or SONIC.
- With both options, the video shows the simulated SONIC performance.
- `--as-is` to skip retargeting 
- `--speed 0.n` slows down the motion to n% of the original motion. Note: please put a valid float there

SONIC's weights are under NVIDIA's Open Model License.

## Waypoint CSV input

The CSV contains **key poses**, not one row per simulation frame. Put one complete pose on each row. The importer
interpolates positions and joint angles linearly, interpolates the root rotation with spherical interpolation, and
samples the result at 50 Hz.

Required column names are:

```text
frame,root_x,root_y,root_z,quat_w,quat_x,quat_y,quat_z,
joint_<HW_JOINTS name> for each of the 29 joints
```

The joint headers are literal names prefixed with `joint_`, such as `joint_left_hip_pitch`,
`joint_left_knee`, and `joint_right_wrist_yaw`. Every row must provide every required column. Column order does not
matter. `HW_JOINTS` in [`reference.py`](tools/reference.py) is the authoritative list and order.

| Columns | Values |
|---|---|
| `frame` | Whole-number frame index at 50 Hz. The first waypoint must be frame `0`; later frames must increase strictly. The last frame must be at least `14` (15 samples total). |
| `root_x`, `root_y`, `root_z` | Pelvis position in world coordinates, metres. |
| `quat_w`, `quat_x`, `quat_y`, `quat_z` | Unit quaternion for pelvis orientation, **wxyz** order. |
| `joint_<name>` | One joint angle per G1 body joint, in radians. All 29 named columns are required; names follow `HW_JOINTS` in [`reference.py`](tools/reference.py), not a guessed numeric order. |
| `hand_0` through `hand_13` | Optional hand-joint angles in radians and G1 model order. Include all 14 columns on every row or omit all of them (omitted hands are open). |

All cells must be finite numbers. The complete example CSV, including all
required joint columns, is linked in the example-input section below.

## Reference NPZ input

The `.npz` input stores one array sample per frame at 50 Hz. It must include:

| Array | Shape | Values |
|---|---|---|
| `joint_pos` | `(T, 29)` | Joint angles in radians, ordered by `HW_JOINTS` in [`reference.py`](tools/reference.py). |
| `root_pos` | `(T, 3)` | Pelvis position in world coordinates, in metres. |
| `root_quat` | `(T, 4)` | Unit pelvis quaternions in **wxyz** order. |

`T` must be at least 15. Optional `hands` `(T, 14)` contains hand angles in
radians and model order. Optional `joint_vel` `(T, 29)` contains joint
velocities in radians per second. If omitted, hands are open and joint
velocities are computed when the [`Reference`](tools/reference.py) is loaded.

The example archive linked in the
[example-input section](#generating-example-inputs) contains all five arrays.
Its first frame includes:

```text
root_pos[0] = [0.0, 0.0, 0.8]
root_quat[0] = [1.0, 0.0, 0.0, 0.0]  # wxyz
joint_pos[0, HW_JOINTS.index("left_hip_pitch")] = -0.312
hands[0] = 14 zeros (open hands)
```

## Generating example inputs

After installing the project, run this from the repository directory:

```powershell
python examples\generate_example_inputs.py
```

The [generator script](examples/generate_example_inputs.py) writes the
[example CSV](examples/example_waypoints.csv) and
[example NPZ](examples/example_reference.npz) alongside itself. It creates
the CSV waypoints, loads them through the same parser used by the CLI, then
saves the sampled motion as NPZ so both files describe the same motion. The
CSV's first waypoint has frame `0`, root position `[0.0, 0.0, 0.8]` metres,
identity root quaternion `[1.0, 0.0, 0.0, 0.0]` in wxyz order, and a left hip
pitch of `-0.312` radians.

## Modules

| File | Purpose |
|---|---|
| [`tools/`](tools/) | Reference motions, waypoint input, and robot definitions |
| [`math_physics/`](math_physics/) | Rotations, G1 kinematics, and MuJoCo simulation |
| [`retarget/`](retarget/) | Balance-aware retargeting, inverse kinematics, and SONIC tracking |
| [`scripts/`](scripts/) | Download, export, checking, and video utilities |

Python imports follow these folders, for example
`humanoid_retargeting_with_expression.tools.reference` and
`humanoid_retargeting_with_expression.retarget.retarget`. Reinstall the
editable project after updating an existing checkout:

```powershell
python -m pip install -e .
```

## Optional

### Linting

Install the optional development tools and check the Python files:

```powershell
# installs ruff
python -m pip install -e ".[dev]"

# runs checker
python -m ruff check .

# applys safe fixes. You will need to do manual changes for unsafe fixes
python -m ruff check . --fix
```

### Tests

The [`tests/`](tests/) folder checks repository behavior, including waypoint
validation and asset paths. It is for contributors and anyone verifying changes;
you do not need to put your own input files there.

After installation, run the tests from the repository directory:

```powershell
python -m unittest discover -s tests -v
```
