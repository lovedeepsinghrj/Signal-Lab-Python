"""04 · PL–PS & memory. Replay one buffered burst, then test a continuous source.

These are deliberately separate timing experiments. The burst honors READY.
The continuous source cannot pause and must decide whether to admit each frame.
The DMA ring below is exercised by the driver in block 05.
"""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=4)
    raise SystemExit(0)

from dataclasses import dataclass, field
import csv
import numpy as np

TITLE = "PL–PS & memory"
LESSONS = (
    "Decode the first 16 bytes. Which halfword belongs to Q of the second pair?",
    "Find the stalled final beat. On which clock edge does it actually transfer?",
    "Explain why 24 empty frames cannot absorb a 5 ms pause at 80 MB/s.",
)
FS_HZ = 20_000_000
CLOCK_HZ = 125_000_000
PAIRS = 4096
FRAME_BYTES = PAIRS * 4
BEAT_BYTES = 16
BEATS = FRAME_BYTES // BEAT_BYTES
PERIOD = CLOCK_HZ * (BEAT_BYTES // 4) // FS_HZ  # one offered beat every 25 cycles


def pack_iq(iq):
    """Encode exactly representable ADC outputs. Refuse clipping or re-quantization."""
    x = np.asarray(iq)
    if x.shape != (PAIRS,):
        raise ValueError(f"Expected {PAIRS} complex samples")
    codes = np.column_stack((x.real, x.imag)) * 32768
    if not np.all((codes >= -32768) & (codes <= 32767) & (codes == np.rint(codes))):
        raise ValueError("Samples must lie on the signed I16/Q16 grid")
    return codes.astype("<i2").tobytes()


def unpack_iq(payload):
    if len(payload) != FRAME_BYTES:
        raise ValueError("Incorrect payload length")
    lanes = np.frombuffer(payload, dtype="<i2").reshape(-1, 2)
    iq = np.empty(PAIRS, np.complex64)
    iq.real, iq.imag = lanes[:, 0], lanes[:, 1]
    return iq / np.float32(32768)


@dataclass(frozen=True)
class Beat:
    cycle: int
    valid: bool
    ready: bool
    last: bool
    data: bytes

    @property
    def accepted(self):
        return self.valid and self.ready


def burst(payload, stalls=()):
    """Buffered source always has data. Advance the read pointer only on acceptance."""
    if len(payload) != FRAME_BYTES:
        raise ValueError("Expected one full frame")
    cycle = pos = 0
    while pos < FRAME_BYTES:
        end = pos + BEAT_BYTES
        beat = Beat(cycle, True, cycle not in stalls, end == FRAME_BYTES, payload[pos:end])
        yield beat
        if beat.accepted:
            pos = end
        cycle += 1


def receive(trace):
    """Monitor one full-width packet. Every valid beat has all byte lanes enabled."""
    packet = bytearray()
    held = None
    for beat in trace:
        if held is not None and (not beat.valid or (beat.data, beat.last) != held):
            raise ValueError(f"Payload or TLAST changed during stall at edge {beat.cycle}")
        if beat.valid and len(beat.data) != BEAT_BYTES:
            raise ValueError("Partial beat")
        held = (beat.data, beat.last) if beat.valid and not beat.ready else None
        if beat.accepted:
            packet.extend(beat.data)
            if beat.last != (len(packet) == FRAME_BYTES) or len(packet) > FRAME_BYTES:
                raise ValueError("TLAST does not match frame length")
    if held is not None or len(packet) != FRAME_BYTES:
        raise ValueError("Incomplete packet")
    return bytes(packet)


@dataclass
class FifoResult:
    slots: int
    dropped: list = field(default_factory=list)
    peak_bytes: int = 0
    trace: list = field(default_factory=list)


def simulate_fifo(slots, frames=64, pause_frame=4, pause_cycles=625_000):
    """Arrival precedes service at equal ticks. A dropped frame never reenters.

    Jump between arrivals. Each non-paused intervening clock drains one beat
    if available. An admitted frame reserves room for all its remaining beats.
    Assume the sink eventually drains all accepted data after the run.
    """
    if slots < 1 or frames < 1 or pause_frame < 0 or pause_cycles < 0:
        raise ValueError("Invalid FIFO case")
    stop = pause_frame * BEATS * PERIOD
    resume = stop + pause_cycles
    result = FifoResult(slots)
    occupancy = previous = 0
    for index in range(frames * BEATS):
        now = index * PERIOD
        paused = max(0, min(now, resume) - max(previous, stop))
        service = now - previous - paused
        occupancy = max(0, occupancy - service)
        frame, offset = divmod(index, BEATS)
        if offset == 0:
            admit = occupancy + BEATS <= slots * BEATS
            if not admit:
                result.dropped.append(frame)
        if admit:
            occupancy += 1
        used = occupancy * BEAT_BYTES
        result.peak_bytes = max(result.peak_bytes, used)
        if offset % 64 == 0 or now == resume:
            result.trace.append((slots, now, frame, int(admit), used))
        previous = now
    return result


@dataclass(frozen=True)
class Handle:
    epoch: int
    slot: int
    generation: int
    frame_id: int


@dataclass
class Descriptor:
    """The descriptor is metadata. The bytearray stands in for a separate DDR slot."""
    payload: bytearray = field(default_factory=lambda: bytearray(FRAME_BYTES))
    handle: Handle | None = None
    state: str = "free"
    count: int = 0
    error: bool = False
    readers: set = field(default_factory=set)


class Ring:
    """Fixed posting order. A busy slot backpressures the producer. No silent overwrite."""

    def __init__(self, depth=2):
        if depth < 1:
            raise ValueError("Ring cannot be empty")
        self.epoch = 0
        self.serial = 0
        self.slots = [Descriptor() for _ in range(depth)]

    def post(self, frame_id):
        slot = self.serial % len(self.slots)
        d = self.slots[slot]
        if d.state != "free":
            raise BufferError("Slot still owned")
        self.serial += 1
        d.handle = Handle(self.epoch, slot, self.serial, frame_id)
        d.state, d.count, d.error = "posted", 0, False
        return d.handle

    def require(self, handle, state):
        if not 0 <= handle.slot < len(self.slots):
            raise RuntimeError("Invalid slot")
        d = self.slots[handle.slot]
        if d.handle != handle:
            raise RuntimeError("Stale handle")
        if d.state != state:
            raise RuntimeError(f"Expected {state}, got {d.state}")
        return d

    def complete(self, handle, payload, error=False):
        d = self.require(handle, "posted")
        d.count = len(payload)
        d.error = error or d.count > FRAME_BYTES
        if not d.error:
            d.payload[:d.count] = payload
        d.state = "complete"

    def make_visible(self, handle, readers):
        """Model a driver visibility barrier. Bad descriptors stay quarantined until reset."""
        d = self.require(handle, "complete")
        if d.error or d.count != FRAME_BYTES:
            d.state = "fault"
            raise ValueError(f"Bad completion, bytes={d.count}, error={d.error}")
        readers = set(readers)
        if not readers:
            raise ValueError("Need a reader")
        d.state, d.readers = "visible", readers

    def read(self, handle, reader):
        d = self.require(handle, "visible")
        if reader not in d.readers:
            raise RuntimeError("No lease")
        return bytes(d.payload)  # snapshot, so a Python view cannot outlive a lease

    def release(self, handle, reader):
        d = self.require(handle, "visible")
        if reader not in d.readers:
            raise RuntimeError("No lease")
        d.readers.remove(reader)
        if not d.readers:
            d.state = "free"

    def reset(self):
        """Model quiescence and revocation together. No in-flight writes survive reset."""
        self.epoch += 1
        self.serial = 0
        self.slots = [Descriptor() for _ in self.slots]


def plot_fifo(cases, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 4.2), layout="constrained")
    start_ms = 4 * BEATS * PERIOD * 1000 / CLOCK_HZ
    ax.axvspan(start_ms, start_ms + 5, alpha=.1, color="gray", label="Sink paused")
    for case in cases[::-1]:
        trace = np.array(case.trace)
        ax.plot(trace[:, 1] * 1000 / CLOCK_HZ, trace[:, 4] / 1024,
                label=f"{case.slots} slots · {len(case.dropped)} lost", lw=2)
    ax.set(title="Whole-frame admission during a 5 ms sink pause",
           ylabel="Queued payload (KiB)", xlabel="Elapsed time (ms)", xlim=(0, 8.5))
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def plot_handshake(trace, path):
    """Display the final eight offers. The payload label is its zero-based beat index."""
    import matplotlib.pyplot as plt

    tail = trace[-8:]
    cycles = np.array([b.cycle for b in tail])
    offered = np.cumsum([int(b.accepted) for b in trace])[-8:]
    offered -= [int(b.accepted) for b in tail]
    fig, ax = plt.subplots(figsize=(8.8, 3.5), layout="constrained")
    signals = ["valid", "ready", "last", "accepted"]
    for j, name in enumerate(signals):
        states = np.array([int(getattr(b, name)) for b in tail])
        ax.stairs(3 - j + states * .55, np.arange(9) + cycles[0] - .5,
                  baseline=None, lw=2.2)
    for b, index in zip(tail, offered):
        if not b.accepted:
            ax.axvspan(b.cycle - .5, b.cycle + .5, color="#e59031", alpha=.13)
        ax.text(b.cycle, 4.18, str(index), ha="center", va="center")
    ax.set_yticks([4.18, 3.25, 2.25, 1.25, .25],
                  ["Beat index", "TVALID", "TREADY", "TLAST", "Accepted"])
    ax.set_xticks(cycles)
    ax.set(title="Final transfers of a 1,024-beat packet", xlabel="Stream clock edge",
           xlim=(cycles[0]-.5, cycles[-1]+.5), ylim=(-.15, 4.6))
    ax.grid(False, axis="y")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def run(ctx):
    if ctx.data.get("sample_rate_hz", FS_HZ) != FS_HZ:
        raise ValueError("This transport exercise assumes a 20 MS/s source")
    payload = pack_iq(ctx.data["iq"])
    # Two held cycles before the last beat make its first offer occur at BEATS+1.
    stalls = {1, 2, BEATS + 1, BEATS + 2} if ctx.level >= 2 else set()
    trace = list(burst(payload, stalls))
    packet = receive(trace)
    if packet != payload:
        raise AssertionError("Transport corrupted the packet")
    ctx.data["stream_frame"] = packet
    (ctx.out / "iq16le.bin").write_bytes(packet)
    with (ctx.out / "axi.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cycle", "valid", "ready", "last", "accepted", "wire_bytes_hex"])
        for b in trace:
            w.writerow([b.cycle, int(b.valid), int(b.ready), int(b.last),
                        int(b.accepted), b.data.hex()])
    metrics = dict(payload_bytes=len(packet), accepted_beats=sum(b.accepted for b in trace),
                   stalled_cycles=len(trace)-BEATS, burst_us=len(trace)*1e6/CLOCK_HZ,
                   acquisition_us=PAIRS*1e6/FS_HZ, verified_payload=True,
                   accepted_last_cycle=trace[-1].cycle)
    if ctx.plots:
        plot_handshake(trace, ctx.out / "handshake.png")
    if ctx.level >= 2:
        metrics.update(source_MB_s=4*FS_HZ/1e6, ideal_bus_MB_s=CLOCK_HZ*BEAT_BYTES/1e6,
                       ddr_one_write_one_read_MB_s=8*FS_HZ/1e6)
    if ctx.level >= 3:
        cases = [simulate_fifo(k) for k in (8, 24, 25)]
        with (ctx.out / "fifo.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["slots", "cycle", "frame_id", "admitted", "queued_bytes"])
            for case in cases:
                w.writerows(case.trace)
        metrics["pause_5ms"] = {str(c.slots): dict(delivered=64-len(c.dropped),
                               dropped_ids=c.dropped, peak_bytes=c.peak_bytes) for c in cases}
        if ctx.plots:
            plot_fifo(cases, ctx.out / "fifo.png")
    return metrics
