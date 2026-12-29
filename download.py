"""Fetch the two things that are too big to commit: SONIC's weights and the MuJoCo G1 model.

    python -m retargeting.download

Anything already in place is left alone.
"""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Standard library.
import io
import tarfile
import urllib.request
from pathlib import Path

# This folder, where both downloads go.
HERE = Path(__file__).resolve().parent

# Both sources are pinned, so a later change upstream cannot change our results.

# The web address of the weights, up to the file name.
SONIC_URL = "https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/"

# The two networks.
SONIC_FILES = ["model_encoder.onnx", "model_decoder.onnx"]

# The version of MuJoCo Menagerie, a collection of robot models.
MENAGERIE_COMMIT = "4d038b3feae26ec82b46a4d586379114012a8ac7"

# The whole collection as one archive.
MENAGERIE_URL = f"https://codeload.github.com/google-deepmind/mujoco_menagerie/tar.gz/{MENAGERIE_COMMIT}"

# Where the G1 is inside the archive.
G1_FOLDER = f"mujoco_menagerie-{MENAGERIE_COMMIT}/unitree_g1/"


# The two networks of SONIC.
def download_weights(folder: Path = HERE / "weights") -> None:
    # The folder may exist already.
    folder.mkdir(exist_ok=True)

    # One by one.
    for name in SONIC_FILES:
        # Keep what is there.
        if not (folder / name).exists():
            # They are large, so say what is going on.
            print(f"downloading {name}", flush=True)

            # Download beside the target and rename, so an interrupted download is never mistaken for the real file.

            # A temporary name.
            partial = folder / f"{name}.part"

            # Fetch it.
            urllib.request.urlretrieve(SONIC_URL + name, partial)

            # Now it is complete.
            partial.replace(folder / name)


# The robot's model with its meshes.
def download_g1_model(folder: Path = HERE / "g1_model") -> None:
    # This file means it was downloaded before.
    if (folder / "scene_with_hands.xml").exists():
        # Nothing to do.
        return

    # It takes a moment.
    print("downloading the G1 model", flush=True)

    # Fetch the archive.
    with urllib.request.urlopen(MENAGERIE_URL) as response:
        # Open it from memory, without saving it first.
        archive = tarfile.open(fileobj=io.BytesIO(response.read()))

    # The archive holds every robot in the menagerie; keep only the G1's files.
    for member in archive.getmembers():
        # Skip the folders, and all other robots.
        if member.isfile() and member.name.startswith(G1_FOLDER):
            # The same place inside our own folder.
            target = folder / member.name.removeprefix(G1_FOLDER)

            # The meshes have a folder of their own.
            target.parent.mkdir(parents=True, exist_ok=True)

            # Unpack this file.
            target.write_bytes(archive.extractfile(member).read())


# Only when run as a script, not when imported.
if __name__ == "__main__":
    # For the controller.
    download_weights()

    # For the simulation.
    download_g1_model()
