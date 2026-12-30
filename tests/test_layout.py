"""Verify that downloaded model and weight paths stay anchored at the repo root."""

import unittest
from pathlib import Path

from humanoid_retargeting_with_expression import __main__
from humanoid_retargeting_with_expression.math_physics.physics_sim import SCENE
from humanoid_retargeting_with_expression.retarget.sonic import WEIGHTS
from humanoid_retargeting_with_expression.scripts.download import download_g1_model, download_weights


class AssetLayoutTests(unittest.TestCase):
    def test_asset_paths_remain_at_package_root(self):
        # All runtime asset constants and downloader defaults should point to
        # g1_model/ and weights/ directly under the package root.
        root = Path(__main__.__file__).resolve().parent
        self.assertEqual(SCENE, root / "g1_model" / "scene_with_hands.xml")
        self.assertEqual(WEIGHTS, root / "weights")
        self.assertEqual(download_g1_model.__defaults__, (root / "g1_model",))
        self.assertEqual(download_weights.__defaults__, (root / "weights",))


if __name__ == "__main__":
    unittest.main()
