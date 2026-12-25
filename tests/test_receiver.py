"""Numerical and handoff checks for blocks 01–03."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from blocks import b01_rf as rf
from blocks import b02_channelizer as soc
from blocks import b03_dsp as dsp


class Receiver(unittest.TestCase):
    def test_quantizer_limits_ties_and_byte_order(self):
        x = np.array([-1 + 1j, -.5 + .5j, .5 / 8192 - 1.5j / 8192])
        q, saturated = rf.quantize(x)
        self.assertEqual(q.tobytes()[:4], bytes.fromhex("00 80 fc 7f"))
        np.testing.assert_array_equal(q, [[-32768, 32764], [-16384, 16384], [0, -8]])
        self.assertEqual(saturated, 1)
        self.assertEqual(rf.unpack(q)[1], -.5 + .5j)
        with self.assertRaises(ValueError):
            rf.quantize([np.inf])

    def test_mixer_preserves_the_desired_frequency(self):
        for oscillator in [0, 16e6]:
            frame = rf.receiver(np.random.default_rng(17), lo_hz=oscillator)
            self.assertEqual(frame["saturated_lanes"], 0)
            self.assertTrue(np.all(frame["words"] % 4 == 0))
            estimate, _, _ = dsp.estimate(frame["iq"], rf.FS)
            self.assertAlmostEqual(estimate["peak_hz"], rf.WANTED, delta=100)

    def test_jitter_and_cascade(self):
        measured, theory = rf.jitter_check(np.random.default_rng(1))
        self.assertAlmostEqual(measured, theory, delta=.15)
        _, first = rf.cascade([(-2, 2), (20, 2), (0, 8)])
        _, last = rf.cascade([(20, 2), (-2, 2), (0, 8)])
        self.assertAlmostEqual(first, 4.1431, places=4)
        self.assertGreater(first, last)

    def test_capture_and_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            ctx = SimpleNamespace(rng=np.random.default_rng(2), data={}, out=out,
                                  plots=False, level=1)
            rf.run(ctx)
            metadata = json.loads((out / "capture.json").read_text(encoding="utf-8"))
            file = np.fromfile(out / "capture.iq16", dtype="<i2").reshape(-1, 2)
            self.assertEqual(len(file), metadata["pairs"])
            self.assertEqual(file.nbytes, 16384)
            self.assertEqual(ctx.data["iq"].dtype, np.complex64)
            np.testing.assert_array_equal(rf.unpack(file), ctx.data["iq"])


class Processing(unittest.TestCase):
    def test_streaming_and_tile_energy_include_signed_minimum(self):
        x = np.full(4096, -1 - 1j)
        stream, tiles = soc.energy_paths(x)
        self.assertEqual(stream, 2**31 * len(x))
        self.assertEqual(int(tiles.sum()), stream)
        self.assertEqual(soc.traffic(20e6)["payload_Bps"], 80e6)

    def test_pfb_agrees_in_phase_even_for_partial_final_hop(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=731) + 1j * rng.normal(size=731)
        h = soc.prototype()
        expected = soc.direct_bank(x, h)
        correct = soc.polyphase_bank(x, h)
        bad_phase = soc.polyphase_bank(x, h, correct_phase=False)
        np.testing.assert_allclose(correct, expected, rtol=0, atol=1e-13)
        np.testing.assert_allclose(abs(bad_phase), abs(expected), rtol=0, atol=1e-13)
        self.assertGreater(np.max(abs(bad_phase - expected)), .1)

    def test_boundary_and_sampling_overlap_are_distinct(self):
        sweep, width, overlap = soc.boundary(soc.prototype())
        self.assertAlmostEqual(width / 1e6, .585446, places=5)
        self.assertAlmostEqual(overlap, .14595, places=5)
        half = sweep[sweep[:, 0] == 310e3, 1].item()
        self.assertAlmostEqual(half, -6.02, delta=.01)
        self.assertEqual(soc.M / soc.D, 2)

    def test_virtual_load(self):
        data = soc.output_path()
        result, _, _ = dsp.estimate(data["load"][512:], data["load_fs_hz"])
        self.assertAlmostEqual(result["peak_hz"], 5.5e6, delta=100)
        self.assertEqual(data["saturated_lanes"], 0)

    def test_rounding_overflow_and_extreme_products(self):
        a, b = soc.narrow_q30(np.array([.5, 1.5, -1.5, 32768, -32769]) * 32768)
        np.testing.assert_array_equal(a, [0, 2, -2, 32767, -32768])
        np.testing.assert_array_equal(b, [0, 2, -2, -32768, 32767])
        acc, saturated, wrapped = soc.fir_q15(-np.ones(256), -np.ones(256))
        self.assertEqual(acc[-1], 2**38)
        self.assertEqual(saturated[-1], 32767)
        self.assertEqual(wrapped[-1], 0)


class Estimation(unittest.TestCase):
    def test_irregular_chunks_and_fractional_delay(self):
        x = np.exp(2j * np.pi * 6e6 * np.arange(4096) / rf.FS)
        stream = dsp.Downconverter()
        pieces = np.split(x, [1, 2, 7, 201, 511, 2032, 4095])
        joined = np.concatenate([stream.process(piece) for piece in pieces])
        np.testing.assert_allclose(joined, dsp.Downconverter().process(x), atol=1e-13)
        result, _, _ = dsp.estimate(joined[dsp.SKIP:], dsp.OUTPUT_FS)
        self.assertEqual(len(joined), 1024)
        self.assertEqual(result["bin_hz"], 1e6)
        self.assertAlmostEqual(result["peak_hz"], 1e6, delta=.01)
        self.assertEqual(dsp.DELAY / dsp.DECIMATION, 7.75)

    def test_negative_frequency_and_no_detection(self):
        wave = .2 * np.exp(-2j * np.pi * .2 * np.arange(1000))
        result, _, _ = dsp.estimate(wave, 5e6)
        self.assertAlmostEqual(result["peak_hz"], -1e6, delta=.01)
        self.assertAlmostEqual(result["peak_dbfs"], 20 * np.log10(.2))
        silent, _, _ = dsp.estimate(np.zeros(128), 5e6)
        self.assertFalse(silent["detected"])
        self.assertIsNone(silent["peak_hz"])

    def test_blocker_folds_unless_suppressed(self):
        levels = dsp.alias_experiment()
        self.assertAlmostEqual(levels["none"], 0)
        self.assertAlmostEqual(levels["one_stage"], 20 * np.log10(.25))
        self.assertAlmostEqual(levels["three_stage"], 3 * levels["one_stage"])
        self.assertLess(levels["fir"], -80)

    def test_marker_stop_is_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            count = dsp.marker_exercise(Path(d), np.random.default_rng(10))
            self.assertEqual(count, 3)
            with (Path(d) / "markers.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([int(r["first_tick"]) for r in rows], [85, 401, 464])
            self.assertEqual(int(rows[0]["stop_exclusive"]), 135)
            self.assertAlmostEqual(float(rows[0]["width_s"]), 50e-6)
