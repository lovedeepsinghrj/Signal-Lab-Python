"""Numerical, ownership and evaluation checks for blocks 06 and 07."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from blocks import b06_gpu as gpu
from blocks import b07_rfml as ml
from extras import leakage


class ComputeChecks(unittest.TestCase):
    def setUp(self):
        self.x = (0.5 * np.exp(-2j * np.pi * 17 * np.arange(256) / 256)).astype(np.complex64)

    def test_signed_peak_and_normalization(self):
        x = self.x.copy()
        p, stats, rows = gpu.benchmark(x, "cpu", chunks=2, frames_per_chunk=3, repeats=2)
        self.assertEqual(stats["device"], "cpu")
        self.assertEqual(stats["frames_per_batch"], 6)
        self.assertEqual(len(rows), 4)
        self.assertEqual(p.argmax(), len(x) - 17)
        self.assertAlmostEqual(p.max(), 0.25, places=6)
        np.testing.assert_array_equal(x, self.x)

    def test_invalid_frame(self):
        for x in ([], [0, 1, 2, np.nan], np.ones((2, 8))):
            with self.assertRaises(ValueError):
                gpu.benchmark(x)

    def test_no_silent_cuda_fallback(self):
        with patch.dict("sys.modules", {"torch": None}):
            self.assertEqual(gpu.choose_device("auto"), "cpu")
            with self.assertRaises(RuntimeError):
                gpu.choose_device("cuda")

    def test_cuda_when_present(self):
        if gpu.choose_device("auto") != "cuda":
            self.skipTest("CUDA-enabled PyTorch unavailable")
        p, stats, _ = gpu.benchmark(self.x, "cuda", 2, 4, 3)
        self.assertEqual(stats["device"], "cuda")
        np.testing.assert_allclose(p, gpu.reference(self.x), atol=2e-7, rtol=2e-5)


class LearningChecks(unittest.TestCase):
    def test_capture_split_and_scaling(self):
        groups = ml.split_groups(np.random.default_rng(42), (4, 2, 2))
        captures = [c for split in groups.values() for c in split]
        self.assertEqual(len({c.uid for c in captures}), len(captures))
        self.assertEqual(len({c.seed for c in captures}), len(captures))
        x, y = ml.dataset(groups["train"], 256)
        self.assertEqual(len(y), len(groups["train"]) * ml.SEGMENTS)
        model = ml.train(x, y, 256)
        ml.select_policy(model, *ml.dataset(groups["validation"], 256))
        np.testing.assert_allclose(model["mean"], x.mean(axis=0))
        np.testing.assert_allclose(model["scale"], x.std(axis=0))

    def test_features_wrap_around_dc_and_ignore_gain(self):
        p = np.zeros(64)
        p[[0, -1, 13]] = [1, 0.4, 0.01]  # Bin -1 is in the DC peak's mask.
        self.assertAlmostEqual(ml.features(p)[0, 1], -20)
        np.testing.assert_allclose(ml.features(p), ml.features(10 * p), atol=1e-13)
        for bad in (0 * p, -p, p + np.nan):
            with self.assertRaises(ValueError):
                ml.features(bad)

    def test_abstention_and_expiry(self):
        scores = np.array([[0.5, 0.3, 0.2], [0.9, 0.05, 0.05]])
        y = np.array([1, 0])
        report = ml.evaluate(scores, y, 0.8)
        self.assertEqual(report["accuracy"], 0.5)
        self.assertEqual(report["coverage"], 0.5)
        self.assertEqual(report["accepted_error"], 0.0)
        self.assertIsNone(ml.evaluate(scores, y, 0.95)["accepted_error"])
        result = dict(input_id="A", expires_ms=25, prediction="abstain")
        self.assertEqual(ml.publication_status(result, "A", 25), "abstained")
        self.assertEqual(ml.publication_status(result, "A", 26), "expired")
        self.assertEqual(ml.publication_status(result, "B", 24), "superseded")

    def test_reload_and_held_out_counts(self):
        with TemporaryDirectory() as td:
            ctx = SimpleNamespace(rng=np.random.default_rng(42), level=3, out=Path(td),
                                  data=dict(gpu_power=np.ones(256)), plots=False)
            metrics = ml.run(ctx)
            model = ml.load_model(ctx.out / "model.npz")
            pred, p = ml.infer(ctx.data["gpu_power"], model)
            self.assertEqual(pred, metrics["prediction"])
            self.assertAlmostEqual(float(p.sum()), 1)
            self.assertEqual(metrics["reload_max_error"], 0)
            report = json.loads((ctx.out / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(np.sum(report["confusion_true_rows_all_predictions"]), 36 * 3)
            with self.assertRaises(ValueError):
                ml.infer(np.ones(32), model)

    def test_random_windows_leak_session_background(self):
        rows = leakage.compare(np.random.default_rng(42))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["test_windows"] == 600 for r in rows))
        self.assertTrue(all(r["shared_sessions"] == 0 for r in rows[3:]))
        self.assertGreater(rows[0]["shared_sessions"], 100)
        self.assertGreater(rows[0]["accuracy"], 0.99)
        self.assertLess(rows[3]["accuracy"], 0.85)


if __name__ == "__main__":
    unittest.main()
