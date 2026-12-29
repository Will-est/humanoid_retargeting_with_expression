"""Film a motion."""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
from pathlib import Path

# Installed packages.
import imageio.v2 as imageio
import mujoco
import numpy as np

# Our own code.
from .physics_sim import FreeG1Sim
from .reference import CONTROL_HZ

# Half of the 50 frames per second are enough for the eye.
VIDEO_FPS = 25


def write_video(qpos: np.ndarray, path: str | Path) -> None:
    """Film a 50 Hz motion from the audience's side."""
    # Pose the robot in every frame; no physics is involved.

    # Only used for posing.
    sim = FreeG1Sim()

    # The pictures of the video.
    frames = []

    # Frees the graphics memory afterwards.
    with mujoco.Renderer(sim.model, 480, 640) as renderer:
        # Every second pose.
        for q in qpos[:: CONTROL_HZ // VIDEO_FPS]:
            # Put the robot in the pose.
            sim.data.qpos[:] = q

            # Update everything that depends on it.
            mujoco.mj_forward(sim.model, sim.data)

            # Point the camera.
            renderer.update_scene(sim.data, camera="audience")

            # Take the picture.
            frames.append(renderer.render())

    # Write them all to one file.
    imageio.mimwrite(path, frames, fps=VIDEO_FPS, quality=8, macro_block_size=1)
