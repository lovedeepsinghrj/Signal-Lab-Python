"""03  DSP and estimation | one ADC frame to a timestamped tone estimate.

The mixer uses exp(-j 2π f0 n/Fs). Frequency increases with positive complex
phase rotation. The FFT is two-sided. Peak amplitudes are in full-scale units.
"""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=3)
    raise SystemExit(0)

import csv
import json

import numpy as np
from scipy.signal import firwin, lfilter

from blocks.b01_rf import FS, WANTED, db


TITLE = "DSP and estimation"
LESSONS = (
    "Find the strongest frequency before and after mixing. What sets the output sampling rate?",
    "Trace filter delay into the FFT timestamp. Why does zero padding leave the observation duration unchanged?",
    "Split the frame at irregular indices. Check state continuity, alias leakage and repeatability.",
)
LO = 5_000_000
DECIMATION = 4
OUTPUT_FS = FS // DECIMATION
TAPS = firwin(63, 1.8e6, window=("kaiser", 7), fs=FS)
DELAY = (TAPS.size - 1) // 2
SKIP = 24  # Discard startup, leaving 1000 samples / 200 µs at the output.


class Downconverter:
    """Maintain oscillator phase, FIR history and decimation phase across reads."""

    def __init__(self):
        self.first_tick = 0
        self.history = np.zeros(TAPS.size - 1, dtype=np.complex128)

    def process(self, samples):
        ticks = self.first_tick + np.arange(len(samples))
        # Reduce the phase modulo one turn. At Fs/4 it repeats every four ticks.
        phase_turns = ((ticks * LO) % FS) / FS
        oscillator = np.exp(-2j * np.pi * phase_turns)
        mixed = samples * oscillator
        filtered, self.history = lfilter(TAPS, 1, mixed, zi=self.history)
        phase = (-self.first_tick) % DECIMATION
        self.first_tick += len(samples)
        return filtered[phase::DECIMATION]


def estimate(x, fs, threshold_dbfs=-40.0):
    """Use a Hann window with coherent gain correction and a fixed lab threshold.

    Test the strongest bin against a *power* threshold. Only report a frequency
    if the bin passes. Local log-magnitude interpolation refines an isolated
    peak. This heuristic does not guarantee a particular false alarm rate.
    """
    if len(x) < 4 or fs <= 0:
        raise ValueError("At least four samples and a positive rate are required.")
    window = np.hanning(len(x))
    spectrum = np.fft.fftshift(np.fft.fft(x * window)) / window.sum()
    hz = np.fft.fftshift(np.fft.fftfreq(len(x), 1 / fs))
    power = np.abs(spectrum) ** 2
    k = int(np.argmax(power))
    detected = bool(power[k] >= 10 ** (threshold_dbfs / 10))
    peak_hz = None
    if detected:
        a, b, c = db(spectrum[[(k - 1) % len(x), k, (k + 1) % len(x)]])
        curvature = a - 2 * b + c
        fraction = .5 * (a - c) / curvature if curvature < 0 else 0
        center = hz[k] + fraction * fs / len(x)
        peak_hz = float((center + fs / 2) % fs - fs / 2)
    report = {"detected": detected, "peak_hz": peak_hz, "bin_hz": float(hz[k]),
              "peak_dbfs": float(db(spectrum[k])), "threshold_dbfs": threshold_dbfs,
              "bin_spacing_hz": fs / len(x)}
    return report, hz, power


def cic_reference(samples, stages, ratio=DECIMATION):
    """DC-normalized CIC equivalent, phase 0, via repeated moving sums.

    This FIR reference avoids the unbounded states of ideal floating-point
    integrators. One stage is integrate-and-dump on complete aligned groups
    after selecting the appropriate sampling phase.
    """
    if stages < 1 or ratio < 1:
        raise ValueError("Stage count and ratio must be positive.")
    filtered = np.asarray(samples)
    for _ in range(stages):
        filtered = lfilter(np.ones(ratio), 1, filtered)
    return filtered[::ratio] / ratio ** stages


def alias_experiment():
    """Follow one unwanted +9 MHz tone as it moves to +4 MHz, then aliases."""
    t = np.arange(4096) / FS
    blocker = np.exp(2j * np.pi * 9e6 * t)
    translated = blocker * np.exp(-2j * np.pi * LO * t)
    versions = {"none": translated[::DECIMATION], "one_stage": cic_reference(translated, 1),
                "three_stage": cic_reference(translated, 3), "fir": Downconverter().process(blocker)}
    # At 5 MS/s, the +4 MHz tone is observed at -1 MHz.
    return {name: float(db(np.sqrt(np.mean(np.abs(x[SKIP:]) ** 2))))
            for name, x in versions.items()}


def repeatability(rng, trials=48):
    """Measure scatter and bias separately on one off-bin tone in added white noise."""
    true_hz = 1_001_250
    t = np.arange(1000) / OUTPUT_FS
    tone = .35 * np.exp(2j * np.pi * true_hz * t)
    errors = []
    for _ in range(trials):
        noise = .03 * (rng.standard_normal(t.size) + 1j * rng.standard_normal(t.size))
        result, _, _ = estimate(tone + noise, OUTPUT_FS)
        if result["detected"]:
            errors.append(result["peak_hz"] - true_hz)
    return np.asarray(errors)


def marker_exercise(out, rng):
    """Standalone instrumentation exercise. Describe known synthetic test markers.

    A simple threshold suffices for this clean fixture. Absolute first sample
    and stop-exclusive indexing allow a reader to replay the linked samples.
    """
    fs = 1_000_000
    t = np.arange(1024) / fs
    x = .005 * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t)))
    for start, width in [(85, 50), (401, 30), (464, 40)]:
        sl = slice(start, start + width)
        x[sl] += .45 * np.exp(2j * np.pi * 100_000 * t[sl])
    active = np.abs(x) > .2
    edges = np.diff(np.r_[0, active, 0])
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    np.savez_compressed(out / "markers.npz", iq=x, time_s=t, rate_hz=fs)
    with (out / "markers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["schema", "source", "first_tick", "stop_exclusive", "start_s",
                         "width_s", "peak_fs", "frequency_hz"])
        for left, right in zip(starts, stops):
            segment = x[left:right]
            phase = np.angle(np.vdot(segment[:-1], segment[1:]))
            writer.writerow(["marker-v1", "markers.npz", left, right, left / fs,
                             (right - left) / fs, np.max(np.abs(segment)), phase * fs / (2 * np.pi)])
    return len(starts)


def _plot(path, iq, hz, power, result):
    import matplotlib.pyplot as plt

    fig, (before, after) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    original, original_hz, original_power = estimate(iq, FS)
    before.plot(original_hz / 1e6, db(np.sqrt(original_power)), lw=1)
    before.set(title="Before downconversion", xlabel="Input frequency (MHz)",
               ylabel="Amplitude (dBFS)", ylim=(-115, 5), xlim=(-10, 10))
    after.plot(hz / 1e6, db(np.sqrt(power)), lw=1)
    after.axhline(result["threshold_dbfs"], color="#cc582e", ls="--", label="Lab threshold")
    after.set(title="After mixing, FIR and 4× decimation", xlabel="Output frequency (MHz)",
              ylabel="Amplitude (dBFS)", ylim=(-115, 5), xlim=(-2.5, 2.5))
    for axis, measurement, label, location in (
        (before, original, "Input", (-4, -13)),
        (after, result, "Peak", (-.5, -20)),
    ):
        if measurement["detected"]:
            frequency = measurement["peak_hz"] / 1e6
            axis.annotate(f"{label} • {frequency:.3g} MHz", xy=(frequency, measurement["peak_dbfs"]),
                          xytext=location, arrowprops={"arrowstyle": "->", "color": "#4057a1"})
    before.annotate("Nearby\n9 MHz", xy=(9, -25), xytext=(7.5, -52), ha="center",
                    arrowprops={"arrowstyle": "->", "color": "#4057a1"})
    after.legend(loc="upper left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(ctx):
    x = ctx.data["iq"]
    baseband = Downconverter().process(x)
    frame = baseband[SKIP:]
    result, hz, power = estimate(frame, OUTPUT_FS)
    ctx.data.update(baseband=baseband.astype(np.complex64), baseband_rate_hz=OUTPUT_FS,
                    peak_hz=result["peak_hz"])
    metrics = {"output_sample_rate_hz": OUTPUT_FS, "baseband_samples": len(baseband), **result}
    np.savez_compressed(ctx.out / "spectrum.npz", baseband=baseband, taps=TAPS, hz=hz,
                        power_fs2=power, fft_start=SKIP, rate_hz=OUTPUT_FS)
    if ctx.level >= 2:
        # Time origin is the nominal first ADC sample, independent of RF group delay.
        center_tick = (SKIP + (len(frame) - 1) / 2) * DECIMATION - DELAY
        metadata = {
            **result, "epoch": 0, "sequence": 0, "channel_id": 0, "clock": "synthetic-A",
            "adc_tick_rate_hz": FS, "first_fft_adc_tick_compensated": SKIP * DECIMATION - DELAY,
            "fft_center_adc_tick_compensated": center_tick, "fft_center_s": center_tick / FS,
            "definition": "Nominal ADC aperture time, corrected for digital FIR delay only",
            "window": "symmetric Hann", "normalization": "FFT / sum(window)",
            "oscillator_hz": LO, "fft_length": len(frame), "loss": False,
        }
        (ctx.out / "estimate.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        metrics.update(fir_delay_output_samples=DELAY / DECIMATION, center_time_us=center_tick / FS * 1e6,
                       observation_us=len(frame) / OUTPUT_FS * 1e6)
    if ctx.level >= 3:
        pieces = np.split(x, [127, 411, 998, 2163, 2567])
        converter = Downconverter()
        reassembled = np.concatenate([converter.process(piece) for piece in pieces])
        # Independent check uses full convolution and unwrapped oscillator time.
        oscillator = np.exp(-2j * np.pi * LO * np.arange(len(x)) / FS)
        gold = np.convolve(x * oscillator, TAPS)[:len(x):DECIMATION]
        aliases = alias_experiment()
        errors = repeatability(ctx.rng)
        np.savez_compressed(ctx.out / "checks.npz", reassembled=reassembled,
                            gold=gold, off_bin_errors_hz=errors)
        metrics.update(
            chunk_max_error=float(np.max(np.abs(reassembled - baseband))),
            direct_max_error=float(np.max(np.abs(gold - baseband))),
            tone_error_hz=None if not result["detected"] else result["peak_hz"] - (WANTED - LO),
            off_bin_detected_of_48=len(errors), off_bin_bias_hz=float(np.mean(errors)),
            off_bin_std_hz=float(np.std(errors, ddof=1)), markers=marker_exercise(ctx.out, ctx.rng),
            **{f"alias_{name}_dbfs": value for name, value in aliases.items()},
        )
    if ctx.plots:
        _plot(ctx.out / "spectrum.png", x, hz, power, result)
    return metrics
