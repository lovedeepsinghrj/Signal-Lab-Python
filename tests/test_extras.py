"""Independent numerical and failure checks for the three supporting exercises."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from extras import e10_iq as iq
from extras import e11_radar as radar
from extras import e12_fusion as fusion


class FileTests(unittest.TestCase):
    def test_fixture(self):
        with TemporaryDirectory() as temp:
            m = iq.run(SimpleNamespace(level=3, out=Path(temp), plots=False))
            self.assertEqual(m["fft_hz"], 250_000)
            self.assertAlmostEqual(m["phase_hz"], m["fft_hz"])
            self.assertAlmostEqual(m["swapped_hz"], -250_000)
            self.assertEqual(m["faults_caught"], 5)

    def test_format_and_shape(self):
        payload = np.array([[-32768, 0], [0, 16384]], dtype="<i2").tobytes()
        meta = dict(iq.META, pairs=2)
        np.testing.assert_array_equal(iq.unpack(payload, meta), [-1, .5j])
        for error in [dict(format="other"), dict(pairs=3), dict(divide_counts_by=0),
                      dict(sample_rate_hz=-1)]:
            with self.assertRaises(ValueError):
                iq.unpack(payload, dict(meta, **error))


class RadarTests(unittest.TestCase):
    def test_signed_doppler_and_angle(self):
        x = radar.cube(np.random.default_rng(1), k=50, d=-15, angle_deg=-18., sigma=0.)
        rd = radar.transforms(x)
        i, j = np.unravel_index(abs(rd[:, 0]).argmax(), rd[:, 0].shape)
        self.assertEqual((i-radar.P//2, j), (-15, 50))
        self.assertAlmostEqual(radar.broadside(rd[i, :, j]), -18., places=5)
        self.assertLess(radar.axes()[1][i], 0)
        self.assertEqual(radar.delay_check(), 37)

    def test_reference_units(self):
        r, v = radar.axes()
        self.assertAlmostEqual(r[32], 9.36851431, places=7)
        self.assertAlmostEqual(v[72], 2.43338034, places=7)
        self.assertEqual(radar.axes(2*radar.CHIRP_S)[1][72], v[72]/2)

    def test_guard_and_training(self):
        p = np.ones(60)
        p[27:32] = 1000.
        threshold, a = radar.ca_cfar(p)
        self.assertTrue(np.isnan(threshold[:18]).all())
        self.assertTrue(np.isnan(threshold[-18:]).all())
        self.assertAlmostEqual(threshold[29], 7.71000834)
        self.assertAlmostEqual((1+a/32)**-32, .001)
        trials = radar.independent_trials(np.random.default_rng(3), a)
        self.assertLess(abs(trials-500), 6*np.sqrt(500*.999))
        with self.assertRaises(ValueError):
            radar.ca_cfar(np.ones(36))


class FusionTests(unittest.TestCase):
    def test_known_update(self):
        state, p = fusion.update(np.array([10.2, 2]), np.diag([.04, 1]), 10.5, [1, 0], .09)
        self.assertAlmostEqual(state[0], 10.29230769)
        self.assertAlmostEqual(p[0, 0], .04*.09/.13)

    def test_coasting_and_alignment(self):
        true = 1 + np.arange(30)*.1*3
        z = np.full(30, np.nan)
        track, cov = fusion.kalman(z, .1, [1., 3.], true-.05*3, .05)
        np.testing.assert_allclose(track[:, 0], true)
        np.testing.assert_allclose(fusion.alpha_beta(z, .1, [1, 3])[:, 0], true)
        self.assertGreater(np.min(np.linalg.eigvalsh(cov)), 0)

    def test_transform(self):
        point, p = fusion.rotate(np.array([5., 0.]), np.diag([4., 1.]), 90., np.array([1., 2.]))
        np.testing.assert_allclose(point, [1., 7.])
        np.testing.assert_allclose(p, np.diag([1., 4.]), atol=1e-14)
