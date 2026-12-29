"""NVIDIA GEAR-SONIC, the controller that keeps the G1 on its feet while it follows a Reference.

A Python + onnxruntime port of NVIDIA's C++ deploy code (github.com/NVlabs/GR00T-WholeBodyControl,
gear_sonic_deploy/src/g1/g1_deploy_onnx_ref, 2026-10-26). It runs at 50 Hz with two networks:

* encoder (1762 -> 64): the next second of the reference, as ten frames 0.1 s apart -> a "motion token".
* decoder (994 -> 29): the token and the last ten robot states -> a target for each joint.

Only the encoder's "g1" mode is implemented. The inputs of the other modes stay zero, as in the C++ code.
"""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
from collections import deque
from pathlib import Path

# Installed packages.
import numpy as np

# Our own code.
from .reference import Reference
from .robot import ACTION_SCALE, DEFAULT_ANGLES, N, RobotState
from .rotations import gravity_in_body, heading_quat, quat_conj, quat_mul, quat_to_mat

# Where the two networks are.
WEIGHTS = Path(__file__).resolve().parent / "weights"

# The networks use IsaacLab's joint order. ISAAC_OF_HW[hardware index] = isaac index; HW_OF_ISAAC is the reverse.

# For each hardware joint, its place in the network's order.
ISAAC_OF_HW = np.array(
    [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28]
)

# For each place in the network's order, the hardware joint.
HW_OF_ISAAC = np.argsort(ISAAC_OF_HW)

# Encoder look-ahead (ten frames, five ticks apart) and decoder history (ten ticks).

# Five ticks are 0.1 s.
REF_STEP = 5

# How many frames the encoder sees.
N_FUTURE = 10

# How many ticks the decoder remembers.
N_HIST = 10


class SonicController:
    """Call `act(state)` every 1/50 s. Until `start(state)` is called it holds the reference's first frame."""

    # Load the networks, and wait at the start of the reference.
    def __init__(self, reference: Reference, weights: Path = WEIGHTS):
        # Reads the reference.
        self.encoder = self._load(weights / "model_encoder.onnx")

        # Decides what the joints do.
        self.decoder = self._load(weights / "model_decoder.onnx")

        # The motion to follow.
        self.ref = reference

        # Paused until `start` is called.
        self.play = False

        # Position in the reference. `phase` is fractional so that playback can run slower than real time.
        self.frame, self.phase, self.rate = 0, 0.0, 1.0

        # Raw network output (IsaacLab order), fed back to the decoder as part of the history.

        # Nothing was done yet.
        self.last_action = np.zeros(N)

        # The oldest entry drops out by itself.
        self.hist: deque = deque(maxlen=N_HIST)

        # The turn from the reference's heading to the robot's. This is no turn at all.
        self.heading_offset = np.array([1.0, 0, 0, 0])

    # Open one network.
    @staticmethod
    def _load(path: Path):
        # Imported here, because loading it is slow and not everything needs SONIC.
        import onnxruntime as ort

        # The weights are too big to be part of the repo.
        if not path.exists():
            # Say how to get them.
            raise FileNotFoundError(f"{path} is missing; run `python -m retargeting.download`")

        # The networks are small, so more threads would not help.
        options = ort.SessionOptions()

        # Threads within one calculation.
        options.intra_op_num_threads = 2

        # One calculation at a time.
        options.inter_op_num_threads = 1

        # The processor is fast enough for 50 Hz.
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def start(self, s: RobotState):
        """Begin playback, turning the reference to the direction the robot faces now."""

        # No longer paused.
        self.play = True

        # From the first frame.
        self.frame, self.phase = 0, 0.0

        # The robot's heading, with the reference's own heading taken off.
        self.heading_offset = quat_mul(heading_quat(s.base_quat), quat_conj(heading_quat(self.ref.root_quat[0])))

    def _remember(self, s: RobotState):
        """Add the current state, with the previous action, to the history. The first state fills all of it."""

        # Everything the decoder wants to know, in its joint order and in the order it reads them.
        entry = (
            s.base_ang_vel.copy(),
            (s.q - DEFAULT_ANGLES)[HW_OF_ISAAC],
            s.dq[HW_OF_ISAAC].copy(),
            self.last_action.copy(),
            gravity_in_body(s.base_quat),
        )

        # A new entry at the end. An empty history is filled with copies.
        self.hist.extend([entry] * (1 if self.hist else N_HIST))

    # The encoder's input. The numbers are positions that NVIDIA fixed.
    def _encoder_obs(self, s: RobotState) -> np.ndarray:
        # The next ten reference frames, 0.1 s of robot time apart. While paused they are all the current frame.

        # How many frames ahead to look.
        ahead = [k * REF_STEP * self.rate if self.play else 0 for k in range(N_FUTURE)]

        # Round to whole frames, and stay on the last one at the end.
        frames = [min(int(round(self.phase + a)), self.ref.n_frames - 1) for a in ahead]

        # Reference pelvis orientation relative to the robot's, as the first two columns of the rotation matrix.
        turn = [quat_mul(quat_conj(s.base_quat), quat_mul(self.heading_offset, self.ref.root_quat[f])) for f in frames]

        # The slots left at zero belong to encoder modes that are not used here.

        # Start with zeros everywhere.
        obs = np.zeros(1762, dtype=np.float32)

        # The joint angles of the ten frames, one after the other.
        obs[4:294] = self.ref.joint_pos[frames][:, HW_OF_ISAAC].reshape(-1)

        # A paused motion has no speed.
        if self.play:
            # Slower playback means slower joints.
            obs[294:584] = self.ref.joint_vel[frames][:, HW_OF_ISAAC].reshape(-1) * self.rate

        # Six numbers per frame.
        obs[601:661] = np.concatenate([quat_to_mat(q)[:, :2].reshape(-1) for q in turn])

        # Ready for the network.
        return obs

    def _decoder_obs(self, token: np.ndarray) -> np.ndarray:
        """The token, then each kind of measurement over the whole history, oldest first."""

        # Group by kind instead of by tick, because the decoder reads it that way.
        return np.concatenate([token, *(np.concatenate(kind) for kind in zip(*self.hist))]).astype(np.float32)

    def act(self, s: RobotState, rate: float = 1.0) -> np.ndarray:
        """One control step: returns joint targets (hardware order). `rate` < 1 plays the reference more slowly."""

        # The encoder needs it to look ahead.
        self.rate = rate

        # The history must include this moment.
        self._remember(s)

        # Reference window -> token -> action.

        # Sum up the reference in 64 numbers.
        token = self.encoder.run(None, {"obs_dict": self._encoder_obs(s)[None]})[0][0]

        # Decide what to do, given the reference and the recent past.
        self.last_action = self.decoder.run(None, {"obs_dict": self._decoder_obs(token)[None]})[0][0].astype(float)

        # While paused, the reference stands still.
        if self.play:
            # Move on, and stop at the end.
            self.phase = min(self.phase + rate, self.ref.n_frames - 1)

            # The whole frame we are in.
            self.frame = int(self.phase)

        # The output is an offset from the standing pose. Put it in hardware order and scale it.
        return DEFAULT_ANGLES + self.last_action[ISAAC_OF_HW] * ACTION_SCALE
