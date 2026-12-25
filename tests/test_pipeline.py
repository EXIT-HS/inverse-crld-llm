"""Regression checks for merges, cache isolation and optimisation metadata."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import game
import optcheck
import postprocess
import run3


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cache_is_local_to_dataset(self):
        for block in ("A", "F"):
            path = self.root / block
            path.mkdir()
            (path / f"llm_same_{block}.json").touch()
            with patch.object(run3.ic, "load_model_data", return_value=block):
                self.assertEqual(run3.data(path, "same"), block)

    def test_partial_extra_duplicate_and_wrong_identity(self):
        d = self.root / "boot"
        d.mkdir()
        tasks = [{"id": f"a|BL|{i}", "args": ["a", "BL", i]} for i in [2, 10]]
        rows = [dict(model="a", cls="BL", b=i) for i in [2, 10]]
        output = self.root / "boot.json"
        output.write_text("[]")
        manifest = self.root / "tasks_boot.json"
        manifest.write_text(json.dumps(tasks))
        def reject():
            with self.assertRaises(ValueError):
                run3.merge(None, self.root, "boot")
            self.assertEqual(output.read_text(), "[]")
        reject()
        (d / "a__BL__2.json").write_text(json.dumps(rows[0]))
        reject()
        (d / "a__BL__10.json").write_text(json.dumps(rows[0]))
        reject()
        (d / "a__BL__10.json").write_text(json.dumps(rows[1]))
        manifest.write_text(json.dumps(tasks + tasks[:1]))
        reject()
        manifest.write_text(json.dumps(tasks))
        extra = d / "extra.json"
        extra.write_text("{}")
        reject()
        extra.unlink()
        self.assertEqual(run3.merge(None, self.root, "boot"), 2)
        self.assertEqual(json.loads(output.read_bytes()), rows[::-1])

    @patch.dict("os.environ", OC_TAG="test")
    def test_verification_merge(self):
        record = dict(model="m", cls="RE", fold=None, nll=42)
        (self.root / "fit.json").write_text(json.dumps([record]))
        part = self.root / "optcheck_test_part00.json"
        row = dict(record, improvement=0, nll_reported=42)
        for rows in ([], [row, row], [dict(row, nll_reported=41)]):
            part.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                optcheck.main(["unused", self.root, "merge"])
        part.write_text(json.dumps([row]))
        optcheck.main(["unused", self.root, "merge"])
        self.assertEqual(run3.load_stage(self.root, "optcheck_test"), [row])

    def test_sb_weight_reporting_threshold(self):
        # Use the unrounded update rate. Only values below 0.005 are excluded.
        self.assertFalse(postprocess.sb_weight_reportable(0.00091112658))
        self.assertFalse(postprocess.sb_weight_reportable(0.004999))
        self.assertTrue(postprocess.sb_weight_reportable(0.005))
        self.assertTrue(postprocess.sb_weight_reportable(0.235))

    def test_metadata(self):
        self.assertIsNone(postprocess.random_starts({}))
        self.assertIsNone(postprocess.random_starts({"runs": [None, {"random": 60}]}))
        self.assertEqual(postprocess.random_starts({"runs": [{"random": 12}, {"random": 60},
                                                             {"random": 24, "initial": 1}]}), 96)

    def test_probability(self):
        for invalid in ("-5", "120", "1000", "2.5", "10 or 20", None):
            self.assertIsNone(game.parse_prob(invalid))
        for valid in range(101):
            self.assertEqual(game.parse_prob(str(valid)), valid / 100)


if __name__ == "__main__":
    unittest.main()
