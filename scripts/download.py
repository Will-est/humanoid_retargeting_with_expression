"""Download SONIC weights and the MuJoCo G1 model.

    python -m humanoid_retargeting_with_expression.scripts.download

Both upstream sources are pinned to fixed commits, and any files that are
already on disk are left untouched.
"""

from __future__ import annotations

import io
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

# Pin both the SONIC ONNX weights on Hugging Face and the Unitree G1 model in
# MuJoCo Menagerie to specific revisions for reproducible downloads.
SONIC_URL = "https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/"

SONIC_FILES = ["model_encoder.onnx", "model_decoder.onnx"]

MENAGERIE_COMMIT = "4d038b3feae26ec82b46a4d586379114012a8ac7"

MENAGERIE_URL = f"https://codeload.github.com/google-deepmind/mujoco_menagerie/tar.gz/{MENAGERIE_COMMIT}"

G1_FOLDER = f"mujoco_menagerie-{MENAGERIE_COMMIT}/unitree_g1/"


def download_weights(folder: Path = HERE / "weights") -> None:
    """Download SONIC's ONNX models into ``folder`` if they are missing.

    Args:
        folder: Destination directory for the two model files.
    """
    folder.mkdir(exist_ok=True)

    # Fetch each missing weight file to a temporary .part path first, then
    # rename it into place so an interrupted download never leaves a partial file.
    for name in SONIC_FILES:
        if not (folder / name).exists():
            print(f"downloading {name}", flush=True)

            partial = folder / f"{name}.part"

            urllib.request.urlretrieve(SONIC_URL + name, partial)

            partial.replace(folder / name)


def download_g1_model(folder: Path = HERE / "g1_model") -> None:
    """Download the pinned MuJoCo Menagerie G1 model into ``folder``.

    Args:
        folder: Destination directory for the G1 XML and mesh files.
    """
    # Skip the download entirely if the scene XML is already present.
    if (folder / "scene_with_hands.xml").exists():
        return

    print("downloading the G1 model", flush=True)

    # Stream the Menagerie repository archive into memory, then unpack only the
    # regular files under the unitree_g1 subtree while keeping their relative layout.
    with urllib.request.urlopen(MENAGERIE_URL) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()))

    for member in archive.getmembers():
        if member.isfile() and member.name.startswith(G1_FOLDER):
            target = folder / member.name.removeprefix(G1_FOLDER)

            target.parent.mkdir(parents=True, exist_ok=True)

            target.write_bytes(archive.extractfile(member).read())


if __name__ == "__main__":
    download_weights()

    download_g1_model()
