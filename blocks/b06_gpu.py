"""06 • Compare identical, complete FFT frames on a host or CUDA device.

The first frame is the released copy from block 05. A chunk contains complete
frames. Splitting an individual FFT in half would change its frequency grid.
The NumPy reference uses complex128. The measured path uses complex64.
"""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=6)
    raise SystemExit(0)


import csv
from time import perf_counter_ns

import numpy as np
from scipy import fft

TITLE = "GPU & CUDA"
LESSONS = (
    "Predict the signed frequency of the largest FFT bin. Check it against a double-precision reference.",
    "Trace input staging, one ordered copy/compute/copy sequence and the host wait.",
    "Queue two independent chunks. Compare end-to-end time with per-stream durations and explain why they differ.",
)


def reference(iq):
    """Return squared normalized bin magnitude, unshifted, in full-scale units²."""
    x = np.asarray(iq, dtype=np.complex128)
    w = np.hanning(x.shape[-1])
    return np.abs(np.fft.fft(x * w, axis=-1) / w.sum()) ** 2


def choose_device(request):
    """An explicit CUDA request never falls back silently."""
    if request == "cpu":
        return "cpu"
    if request not in {"auto", "cuda"}:
        raise ValueError("device must be 'cpu', 'auto' or 'cuda'")
    try:
        import torch
    except (ImportError, OSError):
        torch = None
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    if request == "cuda":
        raise RuntimeError("CUDA requested. Install a CUDA-enabled PyTorch build for this host or use --device cpu.")
    return "cpu"


class CpuChunk:
    """Synchronous baseline. No simulated GPU time or concurrent CPU streams."""

    def __init__(self, shape):
        self.x = np.empty(shape, np.complex64)
        self.y = np.empty(shape, np.float32)
        self.window = np.hanning(shape[-1]).astype(np.float32)
        self.window /= self.window.sum()

    def submit(self, batch):
        start = perf_counter_ns()
        np.copyto(self.x, batch)
        staged = perf_counter_ns()
        bins = fft.fft(self.x * self.window, axis=-1, workers=1)
        self.y[:] = bins.real**2 + bins.imag**2
        computed = perf_counter_ns()
        self.result = self.y.copy()
        end = perf_counter_ns()
        self.times = tuple((b - a) / 1e6 for a, b in zip(
            [start, staged, computed], [staged, computed, end]
        ))

    def collect(self):
        return self.result, self.times


class CudaChunk:
    """Persistent buffers and one ordered, non-default stream per independent chunk."""

    def __init__(self, shape):
        import torch

        self.stream = torch.cuda.Stream()
        self.host_in = torch.empty(shape, dtype=torch.complex64, pin_memory=True)
        self.host_out = torch.empty(shape, dtype=torch.float32, pin_memory=True)
        with torch.cuda.stream(self.stream):
            self.x = torch.empty(shape, dtype=torch.complex64, device="cuda")
            w = torch.hann_window(shape[-1], periodic=False, dtype=torch.float32, device="cuda")
            self.window = w / w.sum()
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    def submit(self, batch):
        import torch

        # All previous readers have completed before the caller can submit again.
        self.host_in.copy_(torch.from_numpy(batch))
        start, copied, computed, ready = self.events
        with torch.cuda.stream(self.stream):
            start.record()
            self.x.copy_(self.host_in, non_blocking=True)
            copied.record()
            bins = torch.fft.fft(self.x * self.window, dim=-1)
            power = bins.real.square() + bins.imag.square()
            computed.record()
            self.host_out.copy_(power, non_blocking=True)
            ready.record()  # Completes after the return copy in this stream.

    def collect(self):
        self.events[-1].synchronize()
        result = self.host_out.numpy().copy()  # Safe even if the pinned buffer is reused.
        times = tuple(a.elapsed_time(b) for a, b in zip(self.events, self.events[1:]))
        return result, times


def benchmark(iq, device="cpu", chunks=1, frames_per_chunk=1, repeats=5):
    """Measure complete host calls. Device event times are local to each stream."""
    x = np.ascontiguousarray(iq, dtype=np.complex64)
    if x.ndim != 1 or x.size < 4 or not np.isfinite(x).all():
        raise ValueError("Expected one finite I/Q frame with at least four samples.")
    if min(chunks, frames_per_chunk, repeats) < 1:
        raise ValueError("Chunk, frame and repeat counts must be positive.")
    backend = choose_device(device)
    worker = CudaChunk if backend == "cuda" else CpuChunk
    # Distinct test frames expose output swaps. Keep the real first frame unchanged.
    other = [np.roll(x.conj(), i) / (1 + 0.02 * i) for i in range(1, chunks * frames_per_chunk)]
    frames = np.stack([x, *other]).astype(np.complex64)
    batches = np.split(frames, chunks)
    jobs = [worker(batch.shape) for batch in batches]
    times_ms, trace = [], []
    expected = reference(frames)
    max_error = 0.0

    for repeat in range(-1, repeats):  # Omit one warm-up from timings.
        start = perf_counter_ns()
        for job, batch in zip(jobs, batches):
            job.submit(batch)
        # Issue both chunks first, then wait on each completion event.
        results = [job.collect() for job in jobs]
        output = np.concatenate([r[0] for r in results])
        elapsed_ms = (perf_counter_ns() - start) / 1e6
        np.testing.assert_allclose(output, expected, rtol=2e-5, atol=2e-7)
        max_error = max(max_error, float(np.max(np.abs(output - expected))))
        if repeat >= 0:
            times_ms.append(elapsed_ms)
            trace.extend((repeat, index, *r[1], elapsed_ms) for index, r in enumerate(results))
    median = float(np.median(times_ms))
    stats = dict(device=backend, chunks=chunks, frames_per_batch=len(frames),
                 timed_batches=repeats, max_abs_power_error=max_error,
                 median_batch_ms=median, frames_per_s=1000 * len(frames) / median)
    return output[0], stats, trace


def run(ctx):
    iq = ctx.data["host_iq"]
    fs = ctx.data.get("sample_rate_hz", 20e6)
    chunks = 2 if ctx.level >= 3 else 1
    power, stats, trace = benchmark(iq, ctx.device, chunks, (1, 4, 4)[ctx.level - 1],
                                    repeats=(3, 8, 15)[ctx.level - 1])
    ctx.data["gpu_power"] = power
    frequencies = np.fft.fftfreq(len(iq), d=1.0 / fs)
    stats["peak_hz"] = float(frequencies[power.argmax()])
    stats["sample_rate_hz"] = float(fs)
    if ctx.level >= 3:
        # Hold the frame count fixed when varying the number of queued chunks.
        # One paired run cannot establish repeatable speedup or prove overlap.
        _, baseline, single_trace = benchmark(iq, stats["device"], chunks=1,
                                              frames_per_chunk=8, repeats=15)
        stats["single_chunk_median_ms"] = baseline["median_batch_ms"]
        stats["execution"] = ("two CUDA streams" if stats["device"] == "cuda"
                              else "two sequential CPU chunks")
    np.savez(ctx.out / "spectrum.npz", frequency_hz=frequencies, power=power,
             reference_power=reference(iq))
    if ctx.level >= 2:
        cuda = stats["device"] == "cuda"
        stage_names = ["h2d_ms", "compute_ms", "d2h_ms"] if cuda else [
            "host_input_copy_ms", "compute_ms", "host_output_copy_ms"]
        with (ctx.out / "timing.csv").open("w", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            out.writerow(["chunks_per_batch", "batch", "chunk", *stage_names, "whole_batch_wall_ms"])
            if ctx.level >= 3:
                out.writerows((1, *row) for row in single_trace)
            # The same wall time appears for every chunk of a batch. Never sum it.
            out.writerows((chunks, *row) for row in trace)
        stats["timing_scope"] = ("Host staging through output assembly, after warm-up. "
                                 "Excludes frame generation, allocation of persistent buffers and reference checks.")
    if ctx.plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
        x = np.fft.fftshift(frequencies) / 1e6
        y = 10 * np.log10(np.maximum(np.fft.fftshift(power), 1e-14))
        ax.plot(x, y, lw=0.85)
        ax.axvline(stats["peak_hz"] / 1e6, color="#bd5709", ls="--", lw=1.1,
                   label=f"Peak {stats['peak_hz']/1e6:+.3f} MHz")
        ax.set(xlabel="Signed frequency (MHz)", ylabel="Bin power (dBFS)",
               title=f"Host frame 0  /  {stats['device'].upper()}  /  symmetric Hann window")
        ax.legend(loc="upper left")
        fig.savefig(ctx.out / "spectrum.png", dpi=150)
        plt.close(fig)
    return stats
