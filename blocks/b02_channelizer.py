"""02  Channelizer | functional models for processing, data movement and conversion.

Software equivalents only. No device configuration, tile allocation, register
map, clock closure, or physical performance is inferred from these exercises.
"""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=2)
    raise SystemExit(0)

import numpy as np
from scipy.optimize import brentq
from scipy.signal import firwin, freqz, lfilter, upfirdn

from blocks.b01_rf import FS, db, quantize, unpack


TITLE = "Channelizer processing and data movement"
LESSONS = (
    "Compare a streaming energy sum and vector reductions. How many bytes must move?",
    "Follow an independent digital tone through interpolation, upconversion and a DAC model.",
    "Check a polyphase bank against eight direct mixers. Predict what fails if phase correction is omitted.",
)
M = 8
D = 4
BANK_FS = 4_000_000  # Assumed Pluto USB complex-sample rate, not measured


def traffic(sample_rate_hz, channels=1, pair_bytes=4, beat_bytes=16):
    """Sustained payload only. No descriptor, framing, arbitration, or stall cost."""
    payload = sample_rate_hz * channels * pair_bytes
    return {"payload_Bps": payload, "beats_per_s": payload / beat_bytes,
            "one_write_one_read_Bps": 2 * payload}


def energy_paths(iq):
    """Model streaming PL arithmetic and tiled vector arithmetic on the same I/Q.

    Energy intentionally bypasses channelization. The CPU receives a scalar
    reduction instead of a continuous stream. There is no scheduling model.
    """
    lanes, saturated = quantize(iq, bits=16)
    if saturated:
        raise ValueError("Input is outside the signed Q1.15 interval.")
    stream = 0
    for i, q in lanes:
        stream += int(i) ** 2 + int(q) ** 2
    tiled = lanes.astype(np.int64).reshape(-1, 64, 2)
    subtotals = (tiled * tiled).sum(axis=(1, 2))
    return stream, subtotals


def output_path():
    """Independent test source into a virtual load, never connected to receiver data.

    Upsample by four with a causal gain-corrected FIR, shift frequency, round
    DAC codes, hold four high-rate ticks, then approximate reconstruction.
    Both I and Q are modeled. No analog signal is generated.
    """
    interpolation = 4
    hold = 4
    input_fs = FS / interpolation
    t = np.arange(1024) / input_fs
    source = .45 * np.exp(2j * np.pi * .5e6 * t)
    h = interpolation * firwin(65, 2e6, fs=FS)
    raised = upfirdn(h, source, up=interpolation)[:source.size * interpolation]
    time = np.arange(raised.size) / FS
    upconverted = raised * np.exp(2j * np.pi * 5e6 * time)
    words, clipped = quantize(upconverted)
    held = np.repeat(unpack(words), hold)
    reconstruction = firwin(129, 8e6, fs=FS * hold)
    load = lfilter(reconstruction, 1, held)
    return {"source": source, "interpolated": raised, "dac_words": words, "held": held,
            "load": load, "load_fs_hz": FS * hold, "saturated_lanes": clipped,
            "delay_s": 32 / FS + (64 + (hold - 1) / 2) / (FS * hold)}


def prototype():
    """One illustrative 32-taps-per-phase prototype, independent of the 20 MS/s lab."""
    return firwin(256, 0.0775 * BANK_FS, window=("kaiser", 8), fs=BANK_FS)


def direct_bank(x, h):
    """Reference in unshifted bin order, time x channel. Causal zero initial state."""
    n = np.arange(len(x))
    channels = []
    for k in range(M):
        mixer = np.exp(-2j * np.pi * k * (n % M) / M)
        channels.append(lfilter(h, 1, x * mixer)[::D])
    return np.column_stack(channels)


def polyphase_bank(x, h, correct_phase=True):
    """Factor the bank into M FIR phases and a transform over their outputs.

    y[k,n] = exp(-j2πkn/M) Σ_l h[l] x[n-l] exp(j2πkl/M), n = 0,D,2D,...
    Group l = Mq + r. Only r affects the exponential. NumPy's inverse FFT
    uses the desired positive sign and a 1/M scale that must be removed.
    """
    if len(h) % M:
        raise ValueError("The taps must divide into eight equal phases.")
    padded = np.pad(x, (len(h) - 1, 0))
    lags = np.lib.stride_tricks.sliding_window_view(padded, len(h))[::D, ::-1]
    products = (lags * h).reshape(len(lags), -1, M)
    phases = products.sum(axis=1)
    transformed = np.fft.ifft(phases, axis=1) * M
    if correct_phase:
        # D = M/2, so exp(-j2π k mD/M) is -1 only when m and k are both odd.
        transformed[1::2, 1::2] *= -1
    return transformed


def boundary(h):
    """Evaluate frequency response, then solve for the first -1 dB crossing."""
    spacing = BANK_FS / M
    frequencies = np.linspace(-0.4 * spacing, 1.4 * spacing, 451)

    def magnitude_db(offsets):
        _, response = freqz(h, worN=np.atleast_1d(offsets), fs=BANK_FS)
        return db(response)

    first = magnitude_db(frequencies)
    second = magnitude_db(frequencies - spacing)
    edge = brentq(lambda f: magnitude_db(f)[0] + 1, 0, spacing)
    width = 2 * edge
    overlap = max(0.0, 1 - spacing / width)
    return np.column_stack((frequencies, first, second)), width, overlap


def narrow_q30(accum):
    """Q*.30 to Q1.15. Ties round to even. Compare clamp with signed wrap.

    The float64 intermediate is exact here for the 40-bit integer accumulator
    and a power-of-two divisor. A fixed-width circuit would implement the shift.
    """
    rounded = np.rint(np.asarray(accum, dtype=np.int64) / 32768).astype(np.int64)
    clamp = np.clip(rounded, -32768, 32767)
    wrap = (rounded + 32768) % 65536 - 32768
    return clamp.astype(np.int16), wrap.astype(np.int16)


def fir_q15(x, h):
    """Real Q1.15 inputs and weights. Full-precision convolution before narrowing."""
    if len(h) > 256:
        raise ValueError("This example bounds the sum at 256 products.")
    a = np.clip(np.rint(np.asarray(x, float) * 32768), -32768, 32767).astype(np.int64)
    b = np.clip(np.rint(np.asarray(h, float) * 32768), -32768, 32767).astype(np.int64)
    accum = np.convolve(a, b)[:len(a)]
    clamp, wrap = narrow_q30(accum)
    return accum, clamp, wrap


def _plot(path, totals, dac, sweep, width):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    if sweep is not None:
        ax.plot(sweep[:, 0] / 1e6, sweep[:, 1], label="Channel 0")
        ax.plot(sweep[:, 0] / 1e6, sweep[:, 2], label="Channel 1")
        edge = width / 2e6
        ax.axvspan(BANK_FS / M / 1e6 - edge, edge, color="#8197d6", alpha=.19)
        ax.text(BANK_FS / M / 2e6, -39, f"{2 * edge - BANK_FS / M / 1e6:.3f} MHz\nshared at -1 dB",
                ha="center", va="center", color="#273759", fontweight="bold", fontsize=9,
                bbox=dict(boxstyle="round,pad=.35", facecolor="white", edgecolor="#c9d2e3"))
        ax.set(xlabel="Input frequency (MHz)", ylabel="Amplitude (dB)", ylim=(-105, 5),
               title="Two neighbors in the eight-channel bank")
        ax.legend(loc="lower center")
    elif dac is not None:
        for key, label in [("held", "Zero-order hold"), ("load", "After reconstruction")]:
            x = dac[key][512:]
            win = np.hanning(x.size)
            y = np.fft.fftshift(np.fft.fft(x * win)) / win.sum()
            f = np.fft.fftshift(np.fft.fftfreq(len(y), 1 / dac["load_fs_hz"]))
            ax.plot(f / 1e6, db(y), lw=1.1, label=label)
        ax.set(title="Independent synthetic DAC path", xlabel="Frequency (MHz)",
               ylabel="Amplitude (dBFS)", ylim=(-120, 5))
        ax.legend()
    else:
        ax.plot(totals / (64 * 2**30))
        ax.set(title="Vector reduction by group", xlabel="Group of 64 samples",
               ylabel="Mean squared magnitude (FS²)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(ctx):
    iq = ctx.data["iq"]
    stream, totals = energy_paths(iq)
    energy = float(stream / 2**30)
    metrics = {**traffic(FS), "energy_fs2_samples": energy,
               "equal_reductions": stream == int(totals.sum())}
    np.savez_compressed(ctx.out / "reductions.npz", energy_q30=stream, groups_q30=totals)
    dac = sweep = width = None
    if ctx.level >= 2:
        dac = output_path()
        np.savez_compressed(ctx.out / "virtual_load.npz", **dac)
        # Exclude filter startup. Estimate frequency from consecutive sample phase.
        x = dac["load"][512:]
        phase = np.angle(np.vdot(x[:-1], x[1:]))
        metrics.update(load_tone_hz=float(phase * dac["load_fs_hz"] / (2 * np.pi)),
                       output_delay_us=dac["delay_s"] * 1e6,
                       dac_saturated_lanes=dac["saturated_lanes"])
    if ctx.level >= 3:
        from extras import links
        metrics.update(links.run(ctx))
        h = prototype()
        # Standalone wideband stimulus, with no resampling of the 20 MS/s capture.
        x = .15 * (ctx.rng.normal(size=4096) + 1j * ctx.rng.normal(size=4096))
        gold = direct_bank(x, h)
        pfb = polyphase_bank(x, h)
        uncorrected = polyphase_bank(x, h, correct_phase=False)
        sweep, width, fraction = boundary(h)
        np.savetxt(ctx.out / "boundary.csv", sweep, delimiter=",",
                   comments="", header="frequency_hz,channel_0_db,channel_1_db")
        acc, rounded, wrapped = fir_q15(x.real, h)
        reference = lfilter(h, 1, x.real)
        # Deliberate overflow in a separate constant-input stress vector.
        _, clip_demo, wrap_demo = fir_q15(np.full(32, .85), [.875, .875])
        np.savez_compressed(ctx.out / "channelizer.npz", input=x, taps=h, direct=gold,
                            pfb=pfb, uncorrected=uncorrected, input_fs_hz=BANK_FS,
                            output_fs_hz=BANK_FS // D, centers_hz=np.fft.fftfreq(M, 1 / BANK_FS),
                            real_reference=reference, accum_q30=acc, saturated_q15=rounded,
                            wrapped_q15=wrapped, stress_clamp=clip_demo, stress_wrap=wrap_demo)
        metrics.update(
            bank_input_sps=BANK_FS,
            bank_output_per_channel_sps=BANK_FS // D,
            bank_aggregate_Bps=traffic(BANK_FS // D, channels=M)["payload_Bps"],
            oversampling=M / D, width_minus_1db_mhz=float(width / 1e6),
            overlap_at_minus_1db_pct=float(100 * fraction),
            pfb_max_error=float(np.max(np.abs(pfb - gold))),
            phase_bug_max_error=float(np.max(np.abs(uncorrected - gold))),
            fixed_fir_max_error=float(np.max(np.abs(rounded / 32768 - reference))),
            stress_overflow_samples=int(np.count_nonzero(clip_demo != wrap_demo)),
        )
    if ctx.plots:
        _plot(ctx.out / "processing.png", totals, dac, sweep, width)
    return metrics
