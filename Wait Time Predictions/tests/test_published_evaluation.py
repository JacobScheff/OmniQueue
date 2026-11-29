"""Exercise the published evaluation CLI with Firestore document responses."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from google.api_core.exceptions import PermissionDenied

from ml import test as evaluator
from ml.data import TOKEN_LABELS, save_dataset
from ml.forecast_store import digest
from ml.model import WaitPredictor
from ml.parks import PARKS, settings_for


class PublishedEvaluationTests(unittest.TestCase):
    def test_default_cli_evaluates_verified_weights_and_reports_skips_and_failures(self):
        park = PARKS["epcot"]
        other = PARKS["epic-universe"]
        test_date = "2026-11-19"
        rides = [{"id": "ride", "name": "Ride"}]
        model_config = {"num_rides": 1, "embedding_size": 2, "hidden_size": 4}
        model = WaitPredictor(**model_config)
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.zero_()
            model.output.bias[2] = 10
        checkpoint_data = {}
        activations = {"magic-kingdom": {}}
        for selected in (park, other):
            with io.BytesIO() as stream:
                torch.save({"version": 1, "park_id": selected.id, "token_labels": TOKEN_LABELS,
                            "rides": rides, "model_config": model_config, "model_state": model.state_dict(),
                            "train_dates": [], "validation_dates": [], "test_dates": [test_date]}, stream)
                data = checkpoint_data[selected.slug] = stream.getvalue()
            activations[selected.slug] = {"name": f"{selected.name} published", "version": "published-v1",
                                          "sha256": digest(data), "checkpoint_bytes": len(data)}
        manifest = activations["disneyland"] = activations[park.slug]
        data = checkpoint_data[park.slug]

        def snapshot(key, fields):
            doc = Mock(id=key, exists=fields is not None)
            doc.to_dict.return_value = fields
            return doc

        db = Mock()
        collection = db.collection.return_value
        references = {slug: Mock(id=slug) for slug in PARKS}
        collection.document.side_effect = references.__getitem__
        for ref in references.values():
            chunks = ref.collection.return_value.document.return_value.collection.return_value
            chunks.document.side_effect = lambda key: Mock(id=key)
        db.get_all.side_effect = [
            [snapshot(slug, {"active_model": activations[slug]} if slug in activations else None)
             for slug in reversed(PARKS)],
            [snapshot("0", {"payload": bytes([data[0] ^ 1]) + data[1:]})],
            [snapshot("0", {"payload": data})],
            [snapshot("0", {"payload": checkpoint_data[other.slug]})],
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for selected, targets in ((park, [2, 2]), (other, [2, 3, 2])):
                settings = settings_for(selected, root=root, migrate=False)
                save_dataset(settings.DATASET, {"version": 1, "park_id": selected.id, "days": {
                    test_date: {"rides": rides, "timestamps": [1795075200 + 300 * i for i in range(len(targets))],
                                "tokens": [[target] for target in targets]},
                }})
            output = root / "report.json"
            stdout, stderr = io.StringIO(), io.StringIO()
            with (patch("ml.forecast_store.forecast_firestore", return_value=db),
                  patch("ml.test.settings_for", side_effect=lambda *args, **kwargs: settings_for(*args, root=root, **kwargs)),
                  patch("sys.argv", ["ml/test.py", "--device", "cpu", "--output", str(output)]),
                  redirect_stdout(stdout), redirect_stderr(stderr)):
                self.assertEqual(evaluator.main(), 1)
            report = json.loads(output.read_text(encoding="utf-8"))
            reports = report["parks"]

        self.assertEqual(list(reports), list(PARKS))
        self.assertEqual(reports[park.slug]["status"], "evaluated")
        self.assertEqual(reports[park.slug]["model_version"], manifest["version"])
        self.assertEqual(reports[park.slug]["checkpoint_sha256"], manifest["sha256"])
        self.assertEqual(reports[park.slug]["dates"], [test_date])
        self.assertEqual(reports[park.slug]["horizons"]["5"]["accuracy"], 1)
        self.assertEqual(reports[other.slug]["horizons"]["5"]["accuracy"], 0.5)
        self.assertEqual(report["overall"]["horizons"]["5"],
                         {"accuracy": 2 / 3, "correct_targets": 2, "scored_targets": 3})
        self.assertIsNone(report["overall"]["horizons"]["15"]["accuracy"])
        self.assertEqual(reports["california-adventure"]["status"], "skipped")
        log = stdout.getvalue()
        self.assertIn("california-adventure: Skipped because no published model exists.", log)
        self.assertEqual(reports["disneyland"]["status"], "failed")
        self.assertIn("failed checksum verification", stderr.getvalue())
        self.assertEqual(reports["magic-kingdom"]["status"], "failed")
        self.assertIn(f"2 evaluated, {len(PARKS) - 4} skipped, 2 failed", log)
        bars = [line for line in log.splitlines() if "[##################]" in line]
        self.assertEqual(bars, [f"{selected.name}  [##################]  1/1 days" for selected in (park, other)])
        self.assertLess(log.index(bars[-1]), log.index("Test: 1 held-out days"))
        self.assertIn("Closure/reopening timing", log)
        self.assertIn("Overall accuracy across 2 parks", log)
        self.assertIn("5 minutes: accuracy 66.7% | 2/3 scored targets", log)
        self.assertNotIn("Evaluating test day", log)
        self.assertEqual(db.get_all.call_args_list[0].args[0], list(references.values()))
        db.close.assert_called_once()

    def test_terminal_progress_reuses_one_line(self):
        class Console(io.StringIO):
            def isatty(self):
                return True

        console = Console()
        with redirect_stdout(console), evaluator.ParkProgress("EPCOT") as update:
            for completed in range(3):
                update(completed, 2)
        text = console.getvalue()
        self.assertEqual(text.count("\n"), 1)
        self.assertIn("\rEPCOT  [#########---------]  1/2 days", text)
        self.assertTrue(text.endswith("\rEPCOT  [##################]  2/2 days\n"))

    def test_discovery_error_does_not_log_any_park_as_skipped(self):
        db = Mock()
        db.get_all.side_effect = PermissionDenied("Missing Firestore read access")
        stdout = io.StringIO()
        with (patch("ml.forecast_store.forecast_firestore", return_value=db),
              patch("sys.argv", ["ml/test.py", "--park", "epcot"]), redirect_stdout(stdout)):
            with self.assertRaisesRegex(SystemExit, "Could not read published models from Firestore"):
                evaluator.main()
        self.assertEqual(stdout.getvalue(), "")
        db.collection.return_value.document.assert_called_once_with("epcot")
        db.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
