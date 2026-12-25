"""Check unit conversions and distinguish memory load from link throughput."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from extras import links


class LinkTests(unittest.TestCase):
    def test_skew_and_drift_are_distinct(self):
        self.assertAlmostEqual(links.offset_samples(0, 10, 1e-9), .001)
        self.assertAlmostEqual(links.offset_samples(.001, -10, 1e-9), -.009)

    def test_sustained_and_shortfall(self):
        at_peak = links.compare(2e9, demand_Bps=2e9)
        self.assertTrue(at_peak["sustains_channel"])
        self.assertIsNone(at_peak["fill_ms"])
        derated = links.compare(1.8e9, demand_Bps=2e9)
        self.assertFalse(derated["sustains_channel"])
        self.assertEqual(derated["shortfall_MB_s"], 200)
        self.assertAlmostEqual(derated["fill_ms"], 1.31072)
        for bad in [0, -5, float("nan")]:
            with self.assertRaises(ValueError):
                links.compare(bad)

    def test_memory_is_per_device_and_copy_counts_twice(self):
        for copies in [0, 1, 3]:
            rows = links.memory_ledger(2e9, copies)
            for device, expected in [("A", (8 + 4 * copies) * 1e9), ("B", 4e9)]:
                for bus in ("ddr_Bps", "noc_payload_Bps"):
                    self.assertEqual(sum(x[bus] for x in rows if x["device"] == device), expected)

    def test_export_and_serialization(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            metrics = links.run(SimpleNamespace(out=root))
            with (root / "links.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertTrue((root / "memory.csv").exists())
        self.assertEqual(rows[2]["cube_fits"], "False")
        self.assertEqual(rows[3]["cube_fits"], "True")
        self.assertEqual(rows[3]["sustains_channel"], "True")
        self.assertAlmostEqual(metrics["cube_min_Gbps"], 1.048576)
        self.assertAlmostEqual(metrics["cube_1Gbps_ms"], 4.194304)
        self.assertAlmostEqual(metrics["cube_10Gbps_ms"], .4194304)
