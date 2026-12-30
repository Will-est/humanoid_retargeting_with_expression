"""Run the G1 SONIC controller with ONNX Runtime.

At each 50 Hz tick, the encoder compresses a 1-second lookahead window of the
reference motion into a 64-value motion token, and the decoder pairs that token
with the last ten robot states to output 29 normalized joint actions. Only
SONIC's ``g1`` encoder slice is populated; inputs for other modes stay zero.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from ..tools.reference import Reference
from ..tools.robot import ACTION_SCALE, DEFAULT_ANGLES, N, RobotState
from ..math_physics.rotations import (
    gravity_in_body,
    heading_quat,
    quat_conj,
    quat_mul,
    quat_to_mat,
)

WEIGHTS = Path(__file__).resolve().parent.parent / "weights"

# Because the ONNX policy was trained in IsaacLab's joint order rather than the
# G1's hardware order, these inverse permutations translate arrays both ways:
# indexing an IsaacLab vector by ISAAC_OF_HW puts it in hardware order, while
# indexing a hardware vector by HW_OF_ISAAC puts it in IsaacLab order.
ISAAC_OF_HW = np.array(
    [
        0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21,
        23, 25, 27, 12, 16, 20, 22, 24, 26, 28,
    ]
)
HW_OF_ISAAC = np.argsort(ISAAC_OF_HW)

# Lookahead and history window sizes expected by the trained models: 10 future
# reference frames sampled every 5 ticks (0.1 s apart) and 10 past states.
REF_STEP = 5
N_FUTURE = 10
N_HIST = 10


class SonicController:
    """Control a G1 using a reference motion and the SONIC ONNX models.

    Playback remains paused on the first reference frame until ``start`` is
    called. Call ``act`` once per 50 Hz control step.
    """

    def __init__(self, reference: Reference, weights: Path = WEIGHTS):
        """Load the controller models and initialize playback state.

        Args:
            reference: Validated motion to follow.
            weights: Directory containing ``model_encoder.onnx`` and
                ``model_decoder.onnx``.

        Raises:
            FileNotFoundError: If either model file is missing.
        """
        # Load the encoder and decoder ONNX graphs, then start paused at frame 0
        # with an empty history buffer and an identity heading offset.
        self.encoder = self._load(weights / "model_encoder.onnx")
        self.decoder = self._load(weights / "model_decoder.onnx")
        self.ref = reference

        self.play = False
        self.frame, self.phase, self.rate = 0, 0.0, 1.0
        self.last_action = np.zeros(N)
        self.hist: deque = deque(maxlen=N_HIST)
        self.heading_offset = np.array([1.0, 0, 0, 0])

    @staticmethod
    def _load(path: Path):
        """Create a CPU ONNX session for a model file.

        Args:
            path: Path to the ONNX model.

        Returns:
            An ONNX Runtime inference session.

        Raises:
            FileNotFoundError: If the model is absent. Run the package's
                ``download`` module to fetch it.
        """
        import onnxruntime as ort

        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; run "
                "`python -m humanoid_retargeting_with_expression.scripts.download`"
            )

        # Keep CPU threading modest since each 50 Hz tick runs a small network.
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        return ort.InferenceSession(
            str(path),
            options,
            providers=["CPUExecutionProvider"],
        )

    def start(self, s: RobotState):
        """Begin playback aligned to the robot's current heading.

        Args:
            s: Current robot state.
        """
        self.play = True
        self.frame, self.phase = 0, 0.0
        # Compute the yaw offset that rotates the reference's opening heading to
        # match whichever direction the robot is facing when playback begins.
        robot_heading = heading_quat(s.base_quat)
        reference_heading = heading_quat(self.ref.root_quat[0])
        self.heading_offset = quat_mul(
            robot_heading,
            quat_conj(reference_heading),
        )

    def _remember(self, s: RobotState):
        """Append a robot state and the previous action to decoder history.

        The first state fills the history buffer so inference can start
        immediately.

        Args:
            s: Current robot state.
        """
        # Reorder joint angles (relative to the neutral standing pose) and
        # velocities into IsaacLab order, and express gravity in the body frame.
        entry = (
            s.base_ang_vel.copy(),
            (s.q - DEFAULT_ANGLES)[HW_OF_ISAAC],
            s.dq[HW_OF_ISAAC].copy(),
            self.last_action.copy(),
            gravity_in_body(s.base_quat),
        )
        # On the very first tick, replicate this snapshot across the whole
        # history window so the decoder immediately receives a full buffer.
        self.hist.extend([entry] * (1 if self.hist else N_HIST))

    def _encoder_obs(self, s: RobotState) -> np.ndarray:
        """Build encoder input from future reference frames and robot heading.

        Args:
            s: Current robot state.

        Returns:
            A 1762-value encoder observation.
        """
        # Gather N_FUTURE lookahead indices spaced by REF_STEP * rate (clamped
        # at the end of the clip), or repeat the current frame while paused.
        ahead = [
            k * REF_STEP * self.rate if self.play else 0
            for k in range(N_FUTURE)
        ]
        frames = [
            min(int(round(self.phase + offset)), self.ref.n_frames - 1)
            for offset in ahead
        ]
        # Express each upcoming reference root orientation relative to the
        # robot's current base orientation after applying our initial yaw offset.
        turn = [
            quat_mul(
                quat_conj(s.base_quat),
                quat_mul(self.heading_offset, self.ref.root_quat[frame]),
            )
            for frame in frames
        ]

        # Populate SONIC's fixed g1 feature slots: IsaacLab-ordered joint angles,
        # rate-scaled joint velocities (while playing), and the first two columns
        # of each relative rotation matrix as a 6D orientation encoding.
        obs = np.zeros(1762, dtype=np.float32)
        obs[4:294] = self.ref.joint_pos[frames][:, HW_OF_ISAAC].reshape(-1)
        if self.play:
            obs[294:584] = (
                self.ref.joint_vel[frames][:, HW_OF_ISAAC].reshape(-1)
                * self.rate
            )
        obs[601:661] = np.concatenate(
            [quat_to_mat(q)[:, :2].reshape(-1) for q in turn]
        )
        return obs

    def _decoder_obs(self, token: np.ndarray) -> np.ndarray:
        """Combine the motion token with history grouped by measurement type.

        Args:
            token: Encoder output for the current reference window.

        Returns:
            A 994-value decoder observation.
        """
        # Transpose the time-major history deque into feature-major blocks
        # matching training, then prepend the encoder's motion token.
        history = [np.concatenate(kind) for kind in zip(*self.hist)]
        return np.concatenate([token, *history]).astype(np.float32)

    def act(self, s: RobotState, rate: float = 1.0) -> np.ndarray:
        """Compute joint targets for one control step.

        Args:
            s: Current robot state.
            rate: Reference playback rate; values below ``1`` slow playback.

        Returns:
            Joint targets in hardware order.
        """
        # Record the latest sensor reading first so the decoder sees up-to-date
        # history, then encode the future reference window and decode an action.
        self.rate = rate
        self._remember(s)

        token = self.encoder.run(
            None,
            {"obs_dict": self._encoder_obs(s)[None]},
        )[0][0]
        self.last_action = (
            self.decoder.run(
                None,
                {"obs_dict": self._decoder_obs(token)[None]},
            )[0][0].astype(float)
        )

        # Advance the reference cursor once playback has started, stopping at
        # the final frame.
        if self.play:
            self.phase = min(self.phase + rate, self.ref.n_frames - 1)
            self.frame = int(self.phase)

        # Finally, permute the normalized IsaacLab action back into hardware
        # joint order and scale it as an offset from the default standing pose.
        return DEFAULT_ANGLES + self.last_action[ISAAC_OF_HW] * ACTION_SCALE
