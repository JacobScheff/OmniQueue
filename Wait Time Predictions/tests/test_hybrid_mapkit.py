"""Optional macOS integration check for all 930 Disneyland ride-to-ride walks."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from ml.hybrid_routes import ASSET, ROOT, catalog, export
from ml.parks import settings_for


@unittest.skipUnless(sys.platform == "darwin", "Requires Swift and MapKit")
class MapKitTest(unittest.TestCase):
    def test_mapped_directions(self):
        settings = settings_for("disneyland", migrate=False)
        if not settings.LOCATIONS.exists():
            self.skipTest("No local Disneyland location cache")
        ids = catalog()
        idx = [i for i in range(34) if i not in (4, 9, 12)]
        selected = [ids[i] for i in idx]
        matrix = export(settings, selected)["app"][np.ix_(idx, idx)] * 1.4
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / "walks"
            subprocess.run(["swiftc", ROOT / "Companion app/OmniQueueCompanion/Models/ParkWalkRoutes.swift",
                            Path(__file__).with_name("CheckHybridRoutes.swift"), "-o", exe], check=True)
            swift = np.array(json.loads(subprocess.check_output([exe, ASSET, settings.LOCATIONS, *selected])))
        np.fill_diagonal(swift, 0)
        np.testing.assert_allclose(matrix, swift, atol=5, rtol=0)
