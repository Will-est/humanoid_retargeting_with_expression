# Humanoid Retargeting with Expression

Takes a G1 motion, makes it balanceable without losing its expression, and tracks it with NVIDIA's SONIC controller, in
simulation or on the real robot. It imports nothing from outside this folder.

```powershell
git clone https://github.com/Will-est/humanoid_retargeting_with_expression.git retargeting
python -m pip install -r retargeting\requirements.txt
python -m retargeting.download                                    # SONIC weights and the G1 model
python -m retargeting motion.npz --out folder --track --video     # retarget, perform with SONIC, film it
python -m retargeting motion.npz --out folder --export            # files for the real robot
```

Clone it into a folder called `retargeting`, because that is the name it is imported by, and run these from the folder that
contains it.

The input is a `Reference`: a motion at 50 Hz. How you get one is up to you.

```python
from retargeting.reference import Reference
from retargeting.retarget import retarget
from retargeting.track import track

ref = Reference(joint_pos, root_pos, root_quat)  # (T, 29), (T, 3), (T, 4) with w first
better = retarget(ref).reference
result = track(better)  # result.fall_time is None if it stayed up
```

| File | |
|---|---|
| `reference.py` | The motion format, with checks |
| `retarget.py` | The method, in two stages |
| `com_plan.py` | Stage 1: a centre-of-mass path that the feet can support |
| `ik.py` | Stage 2: whole-body inverse kinematics that follows that path |
| `kinematics.py` | Where the robot's bodies are in a given pose |
| `sonic.py` | The SONIC controller, ported from NVIDIA's C++ code |
| `robot.py` | The real robot's motor gains, limits, standing pose and sensor readings |
| `rotations.py` | Quaternion helpers |
| `physics_sim.py` | A free-standing G1 that can fall |
| `track.py` | SONIC performing a reference in simulation |
| `video.py` | Films a motion |
| `export.py` | Motion folders for the real robot |
| `check_export.py` | Rehearses an export in simulation, under our lab's safety limits |
| `download.py` | Fetches SONIC's weights and the G1 model |

By default the torso leans from the hips (`hinge`). SONIC tracks joints and orientation but not position, so motions
that glide across the floor stay roughly in place. SONIC's weights are under NVIDIA's Open Model License.
