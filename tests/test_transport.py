"""Boundary and fault tests for the synthetic PL–PS and firmware models."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from blocks import b04_transport as pl
from blocks import b05_firmware as fw


def fixture():
    # Signed extrema and asymmetric byte patterns expose swapped lanes and byte order.
    return np.tile(np.array([-32768 + 32767j, 258 - 3j], np.complex64), pl.PAIRS // 2) / 32768


class StreamTests(unittest.TestCase):
    def test_wire_format(self):
        x = fixture()
        raw = pl.pack_iq(x)
        self.assertEqual(raw[:8], bytes.fromhex("0080ff7f0201fdff"))
        self.assertEqual(len(raw), 16384)
        np.testing.assert_array_equal(pl.unpack_iq(raw), x)
        for invalid in (x[:1], x * 2, x / 3):
            with self.assertRaises(ValueError):
                pl.pack_iq(invalid)
        with self.assertRaises(ValueError):
            pl.unpack_iq(raw[:-1])

    def test_stall_and_hold(self):
        raw = pl.pack_iq(fixture())
        trace = list(pl.burst(raw, {0, pl.BEATS, pl.BEATS + 1}))
        self.assertEqual(sum(b.accepted for b in trace), 1024)
        self.assertEqual(sum(b.last for b in trace), 3)
        self.assertEqual(sum(b.last and b.accepted for b in trace), 1)
        self.assertEqual(pl.receive(trace), raw)
        self.assertEqual(pl.receive([pl.Beat(-1, False, True, False, b"")] + trace), raw)
        for edit in (dict(valid=False), dict(last=False), dict(data=bytes(16))):
            bad = trace[:-1] + [replace(trace[-1], **edit)]
            with self.assertRaises(ValueError):
                pl.receive(bad)
        with self.assertRaises(ValueError):
            pl.receive([replace(trace[1], last=True)] + trace[2:])
        with self.assertRaises(ValueError):
            pl.receive(trace[:-1])

    def test_pause_matches_study_guide(self):
        for slots, lost in ((8, list(range(12, 29))), (24, [28]), (25, [])):
            result = pl.simulate_fifo(slots)
            self.assertEqual(result.dropped, lost)
            self.assertLessEqual(result.peak_bytes, slots * pl.FRAME_BYTES)
        self.assertEqual(result.peak_bytes, 400016)
        smooth = pl.simulate_fifo(1, frames=4, pause_cycles=0)
        self.assertEqual(smooth.peak_bytes, 16)
        self.assertFalse(smooth.dropped)

    def test_fifo_vs_independent_cycle_loop(self):
        # Non-aligned stall end catches roundoff in the arrival-to-arrival shortcut.
        pause = 2 * pl.PERIOD * pl.BEATS + 11
        depth, frames = 2, 4
        used = peak = 0
        dropped = []
        for tick in range(frames * pl.BEATS * pl.PERIOD):
            if tick % pl.PERIOD == 0:
                frame, offset = divmod(tick // pl.PERIOD, pl.BEATS)
                if offset == 0 and used + pl.FRAME_BYTES > depth * pl.FRAME_BYTES:
                    dropped.append(frame)
                if frame not in dropped:
                    used += pl.BEAT_BYTES
                peak = max(used, peak)
            if tick >= pause and used:
                used -= pl.BEAT_BYTES
        result = pl.simulate_fifo(depth, frames, 0, pause)
        self.assertEqual((result.dropped, result.peak_bytes), (dropped, peak))


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.dev = fw.Device()
        self.driver = fw.Driver(self.dev)
        self.raw = pl.pack_iq(fixture())

    def test_configuration_and_coalesced_interrupt(self):
        with self.assertRaises(RuntimeError):
            self.dev.submit(0)
        with self.assertRaises(ValueError):
            self.dev.write(fw.CONTROL, fw.ENABLE)
        self.driver.configure()
        self.assertEqual(self.driver.service(), [])
        first, second = self.dev.submit(0), self.dev.submit(1)
        self.dev.transfer(second, self.raw[::-1])
        self.dev.transfer(first, self.raw)
        self.assertEqual(self.dev.read(fw.STATUS), fw.DONE | fw.IRQ_PENDING)
        self.assertEqual(self.driver.service(), [second, first])
        self.assertEqual(self.driver.notifications, 1)
        self.assertEqual(self.dev.read(fw.STATUS), 0)
        self.assertEqual(self.driver.copy_and_release(first), self.raw)
        self.assertEqual(self.driver.copy_and_release(second), self.raw[::-1])

    def test_visibility_leases_wrap_and_reset(self):
        ring = pl.Ring(depth=1)
        h = ring.post(0)
        with self.assertRaises(RuntimeError):
            ring.make_visible(h, ["app"])
        ring.complete(h, self.raw)
        with self.assertRaises(RuntimeError):
            ring.read(h, "app")
        ring.make_visible(h, ["app", "logger"])
        ring.release(h, "app")
        with self.assertRaises(RuntimeError):
            ring.read(h, "app")
        with self.assertRaises(BufferError):
            ring.post(1)
        ring.release(h, "logger")
        new = ring.post(0)
        self.assertNotEqual(new.generation, h.generation)
        with self.assertRaises(RuntimeError):
            ring.complete(h, self.raw)
        ring.reset()
        again = ring.post(0)
        self.assertNotEqual(again.epoch, h.epoch)
        with self.assertRaises(RuntimeError):
            ring.complete(h, self.raw)

    def test_bad_descriptors_never_reach_application(self):
        for payload, error in ((self.raw[:-4], False), (self.raw + b"x", False), (self.raw, True)):
            self.driver.configure(irq=False)
            h = self.dev.submit(3)
            self.dev.transfer(h, payload, error)
            self.assertEqual(self.dev.read(fw.STATUS), fw.DONE)
            self.assertEqual(self.driver.service(), [])
            with self.assertRaises(RuntimeError):
                self.driver.copy_and_release(h)
            self.assertEqual(self.dev.ring.slots[0].state, "fault")
            self.dev.reset()
        self.assertEqual(len(self.driver.bad_frames), 3)

    def test_end_to_end(self):
        for level in (1, 2, 3):
            with TemporaryDirectory() as tmp:
                ctx = SimpleNamespace(out=Path(tmp), data={"iq": fixture()}, level=level, plots=False)
                pl.run(ctx)
                result = fw.run(ctx)
                self.assertEqual(result["first_batch"], 2 if level == 3 else 1)
                self.assertEqual(result["final_epoch"], int(level == 3))
                np.testing.assert_array_equal(ctx.data["host_iq"], ctx.data["iq"])
                self.assertFalse(np.shares_memory(ctx.data["iq"], ctx.data["host_iq"]))
