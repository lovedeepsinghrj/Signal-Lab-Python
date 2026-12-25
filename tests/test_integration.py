"""Exercise the shared data contracts and the difference between validity and timeliness."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from blocks import b08_integration as checks
from blocks import b09_workflow as workflow
from extras import e10_iq as files
from run import execute, new_output, plan


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        # Avoid recursion. Block 09 itself invokes unittest.
        cls.summary, cls.data = execute([8], 1, 7, cls.folder, plots=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_replay(self):
        saved = json.loads((self.folder / "summary.json").read_text(encoding="utf-8"))
        self.assertTrue(saved["complete"])
        self.assertEqual(saved["runs"][-1]["metrics"]["checks_passed"], 8)
        self.assertEqual(plan([8, 6, 3]), list(range(1, 9)))
        self.assertEqual(plan([12]), [11, 12])
        self.assertEqual(len(self.summary["runs"]), 8)
        self.assertTrue((self.folder / "index.html").is_file())

    def test_signed_words_through_host(self):
        folder = self.folder / "b01_rf"
        meta = json.loads((folder / "capture.json").read_text(encoding="utf-8"))
        z = files.unpack((folder / "capture.iq16").read_bytes(), meta)
        np.testing.assert_array_equal(z, self.data["host_iq"])
        trace = checks.trace_sample(self.data)
        self.assertEqual(trace["beat"], 43)
        self.assertEqual(trace["pair_within_beat"], 1)
        self.assertEqual(trace["byte_offset"], 692)
        self.assertAlmostEqual(trace["time_us"], 8.65)

    def test_incorrect_result_metadata(self):
        for empty in [None, {}, {"scores": {}}]:
            self.assertFalse(checks.valid_inference(empty))
        for replacement in [dict(input_id="other"), dict(status="expired"), dict(published_ms=28),
                            dict(schema="v0"), dict(model_version=""), dict(prediction="other"),
                            dict(scores={"tone": 0, "two_tone": 0, "sweep": 0})]:
            bad = dict(self.data["rfml_result"], **replacement)
            passed, *_ = checks.verify(dict(self.data, rfml_result=bad))
            self.assertFalse(passed["inference"])

    def test_correlation(self):
        captures, rows = checks.synthesize(np.random.default_rng(1))
        stats, log = checks.correlate(captures, rows)
        self.assertEqual(len(log), 402)
        self.assertEqual((stats["matched"], stats["missing"], stats["duplicate_rows"]), (393, 3, 4))
        self.assertEqual((stats["late"], stats["bad_time"], stats["invalid"]), (13, 1, 1))
        self.assertEqual(stats["p99_disposition"], "fail")
        eligible = [r["published_ms"]-r["capture_ms"] for r in log if r["status"] in ["on_time", "late"]]
        self.assertEqual(stats["p99_ms"], np.percentile(eligible, 99))

    def test_insufficient_and_clean(self):
        stats, _ = checks.correlate({0: 0}, [])
        self.assertIsNone(stats["p99_ms"])
        self.assertEqual(stats["p99_disposition"], "inconclusive")
        clean, _ = checks.correlate(*checks.synthesize(np.random.default_rng(3), inject=False))
        self.assertEqual(clean["p99_disposition"], "pass")
        self.assertEqual(clean["on_time"], 400)

    def test_repeated_run_preserves_evidence(self):
        p = self.folder / "nested"
        self.assertEqual(new_output(p), p)
        self.assertEqual(new_output(p).name, "nested-02")

    def test_timestamp_regression(self):
        self.assertAlmostEqual(workflow.tick_to_us(4096, 20e6), 204.8)
        with self.assertRaises(ValueError):
            workflow.tick_to_us(7, 0)

    def test_package_roundtrip(self):
        target = self.folder / "candidate.zip"
        manifest = workflow.manifest()
        workflow.package(target, manifest)
        with ZipFile(target) as f:
            self.assertIsNone(f.testzip())
            self.assertIn("run.py", f.namelist())
            self.assertTrue(all(not k.startswith("runs/") for k in f.namelist()))
        with self.assertRaises(RuntimeError):
            workflow.package(self.folder / "bad.zip", {"run.py": "mismatch"})
