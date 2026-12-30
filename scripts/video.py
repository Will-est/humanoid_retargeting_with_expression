"""Render MuJoCo poses to a motion video."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from ..math_physics.physics_sim import FreeG1Sim
from ..tools.reference import CONTROL_HZ

VIDEO_FPS = 25


def write_video(qpos: np.ndarray, path: str | Path) -> None:
    """Render a 50 Hz motion from the audience's side.

    Args:
        qpos: Full MuJoCo position vector for each frame.
        path: Destination video path.
    """
    sim = FreeG1Sim()

    frames = []

    # Step through the 50 Hz poses at VIDEO_FPS (every second frame) so the
    # rendered video plays at real-time speed, updating the scene for each pose
    # and capturing it from the audience camera.
    with mujoco.Renderer(sim.model, 480, 640) as renderer:
        for q in qpos[:: CONTROL_HZ // VIDEO_FPS]:
            sim.data.qpos[:] = q

            mujoco.mj_forward(sim.model, sim.data)

            renderer.update_scene(sim.data, camera="audience")

            frames.append(renderer.render())

    # Encode the collected RGB frames into the destination video file.
    imageio.mimwrite(path, frames, fps=VIDEO_FPS, quality=8, macro_block_size=1)
