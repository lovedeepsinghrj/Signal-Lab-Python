"""05 · Firmware & software. A tiny simulated device, driver and application.

The register addresses are local teaching examples. A step in the log is one
operation in the model, not elapsed hardware time. Each frame ID is a new replay
of the same block 04 fixture. The model never touches a real device.
"""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=5)
    raise SystemExit(0)

import csv
import numpy as np
from blocks.b04_transport import FRAME_BYTES, Ring, unpack_iq

TITLE = "Firmware & software"
LESSONS = (
    "Follow a frame from configuration through submission, readback and release.",
    "What does the driver have to check after an interrupt and before publishing?",
    "Trace two readers, a blocked wrap and a short DMA transfer. Which leases survive reset?",
)
VERSION = "lab-fw-1"
# AXI-Lite-style control plane. No sample bytes pass through these words.
LENGTH, CONTROL, STATUS = 0x00, 0x04, 0x08
ENABLE, IRQ_ENABLE = 1, 2
DONE, IRQ_PENDING = 1, 2


class Device:
    """Firmware-side registers and completion queue for a small teaching peripheral."""

    def __init__(self, depth=2):
        self.ring = Ring(depth)
        self.length = self.control = 0
        self.done = []
        self.trace = []
        self.record("reset state")

    def record(self, action, h=None):
        # State snapshots retain the distinction between completion and visibility.
        desc = self.ring.slots[h.slot] if h else None
        current = desc is not None and desc.handle == h
        self.trace.append([len(self.trace), self.ring.epoch, action, self.read(STATUS),
                           h.frame_id if h else "", h.slot if h else "",
                           h.epoch if h else "", h.generation if h else "",
                           desc.count if current else "", len(desc.readers) if current else "",
                           *[d.state for d in self.ring.slots]])

    def write(self, address, value):
        if address == LENGTH:
            if self.control & ENABLE or value != FRAME_BYTES:
                raise ValueError("Set the fixed packet size while stopped")
            self.length = value
            self.record("configure length")
        elif address == CONTROL:
            if value & ~(ENABLE | IRQ_ENABLE) or not self.length:
                raise ValueError("Invalid mode or missing length")
            self.control = value
            self.record("write control")
        else:
            raise ValueError("Unknown or read-only register")

    def read(self, address):
        if address == STATUS:
            if not self.done:
                return 0
            return DONE | (IRQ_PENDING if self.control & IRQ_ENABLE else 0)
        if address in (CONTROL, LENGTH):
            return self.control if address == CONTROL else self.length
        raise ValueError("Unknown register")

    def submit(self, frame_id):
        if not self.control & ENABLE:
            raise RuntimeError("Device is stopped")
        h = self.ring.post(frame_id)
        self.record("post descriptor", h)
        return h

    def transfer(self, h, packet, error=False):
        if not self.control & ENABLE:
            raise RuntimeError("Device is stopped")
        self.ring.complete(h, packet, error)
        self.done.append(h)
        self.record("complete DMA", h)

    def reset(self):
        self.length = self.control = 0
        self.done.clear()
        self.ring.reset()
        self.record("quiesce and reset")


class Driver:
    def __init__(self, device):
        self.device = device
        self.notifications = 0
        self.bad_frames = []

    def configure(self, irq=True):
        self.device.write(LENGTH, FRAME_BYTES)
        self.device.write(CONTROL, ENABLE | (IRQ_ENABLE if irq else 0))

    def service(self, readers=("app",)):
        """One visit can retire several descriptors. Retain invalid completions as evidence."""
        dev = self.device
        readers = set(readers)
        if not readers:
            raise ValueError("At least one reader is required")
        status = dev.read(STATUS)
        if not status & DONE:
            return []
        self.notifications += 1
        dev.record("service IRQ" if status & IRQ_PENDING else "poll done")
        published = []
        while dev.done:
            h = dev.done.pop(0)
            try:
                dev.ring.make_visible(h, readers)
            except ValueError as exc:
                self.bad_frames.append(dict(epoch=h.epoch, frame_id=h.frame_id, reason=str(exc)))
                dev.record("quarantine", h)
            else:
                published.append(h)
                dev.record("synchronize and publish", h)
        return published

    def copy_and_release(self, h, reader="app"):
        """Copy to application-owned memory before returning a lease."""
        data = self.device.ring.read(h, reader)
        self.device.record(f"{reader} read", h)
        self.device.ring.release(h, reader)
        self.device.record(f"{reader} release", h)
        return data


def exercise_faults(driver, packet, first):
    """Start with the old logger lease still held on slot 0. Return to service after a fault."""
    dev = driver.device
    try:
        dev.submit(2)
    except BufferError:
        dev.record("wrap blocked by logger", first)
    else:
        raise AssertionError("A leased buffer was overwritten")
    if driver.copy_and_release(first, "logger") != packet:
        raise AssertionError("Logger saw the wrong payload")
    short = dev.submit(2)
    dev.transfer(short, packet[:-4])  # one missing I/Q pair
    if driver.service() or not driver.bad_frames:
        raise AssertionError("Short frame was not quarantined")
    dev.reset()
    driver.configure()
    replay = dev.submit(3)
    try:
        dev.transfer(short, packet)  # stale completion from before reset
    except RuntimeError:
        dev.record("reject stale handle", short)
    else:
        raise AssertionError("Stale completion accepted")
    dev.transfer(replay, packet)
    if driver.service() != [replay] or driver.copy_and_release(replay) != packet:
        raise AssertionError("Recovery replay mismatch")


def plot_trace(dev, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    states = ["free", "posted", "complete", "visible", "fault"]
    colors = ["#E4EBF2", "#4164AA", "#EAAF4F", "#14917F", "#B9544F"]
    mat = np.array([[states.index(s) for s in row[-len(dev.ring.slots):]] for row in dev.trace]).T
    fig, ax = plt.subplots(figsize=(9, 3.3), layout="constrained")
    ax.imshow(mat, aspect="auto", interpolation="nearest", cmap=ListedColormap(colors),
              vmin=-.5, vmax=len(states)-.5)
    ax.set_yticks(range(len(mat)), [f"Slot {i}" for i in range(len(mat))])
    ax.set_xticks(range(0, len(dev.trace), 2 if len(dev.trace) > 20 else 1))
    ax.set(title="DMA ownership and visibility", xlabel="Operation index in lifecycle.csv")
    ax.grid(False)
    ax.legend(handles=[Patch(facecolor=c, label=s) for c, s in zip(colors, states)],
              loc="upper center", bbox_to_anchor=(.5, -.34), ncol=len(states), fontsize=9)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def run(ctx):
    packet = ctx.data["stream_frame"]
    dev = Device()
    driver = Driver(dev)
    advanced = ctx.level >= 3
    driver.configure(irq=ctx.level >= 2)
    first = dev.submit(0)
    if advanced:
        second = dev.submit(1)
    dev.transfer(first, packet)
    if advanced:
        dev.transfer(second, packet)
    active = driver.service(("app", "logger") if advanced else ("app",))
    if active != ([first, second] if advanced else [first]):
        raise AssertionError("Unexpected completion order")
    host_iq = unpack_iq(driver.copy_and_release(first))
    if not np.array_equal(host_iq, ctx.data["iq"]):
        raise AssertionError("Readback differs from the sampled frame")
    ctx.data["host_iq"] = host_iq
    if advanced:
        driver.copy_and_release(second)
        driver.copy_and_release(second, "logger")
        exercise_faults(driver, packet, first)

    with (ctx.out / "lifecycle.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "current_epoch", "action", "status_bits", "frame_id", "slot",
                    "handle_epoch", "generation", "reported_bytes", "readers_left",
                    "slot_0", "slot_1"])
        w.writerows(dev.trace)
    if ctx.plots:
        plot_trace(dev, ctx.out / "ownership.png")
    np.save(ctx.out / "host_iq.npy", host_iq)
    metrics = dict(firmware=VERSION, notification="IRQ" if ctx.level >= 2 else "poll",
                   driver_visits=driver.notifications, first_batch=len(active),
                   exact_iq_roundtrip=True, samples=int(host_iq.size), final_epoch=dev.ring.epoch)
    if advanced:
        metrics.update(faults=driver.bad_frames, blocked_wrap=True, stale_rejected=True,
                       recovered=True)
    return metrics
