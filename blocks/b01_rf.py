"""01  RF front end | synthetic signal at the port to a clocked I/Q frame.

The analog path is approximated on a four-times-faster time grid. One unit is
one ADC full-scale peak per quadrature. These are analytic test signals, not
measurements of a particular converter. Run the lab with the project runner.
"""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=1)
    raise SystemExit(0)

import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import firwin, lfilter


TITLE = "RF front end and sampling"
LESSONS = (
    "Trace a 6 MHz tone from the port to signed I/Q codes. Where does time become discrete?",
    "Compare direct sampling with a 22 MHz input translated by a 16 MHz oscillator.",
    "Increase the drive and isolate aperture jitter. Which distortion survives quantization?",
)
FS = 20_000_000
N = 4096
WANTED = 6_000_000
OVERSAMPLE = 4
ADC_BITS = 14


def quantize(z, bits=ADC_BITS):
    """Round to nearest even, saturate each lane and left-align in little-endian I16/Q16."""
    if not 2 <= bits <= 16:
        raise ValueError("Expected a converter width of 2 to 16 bits.")
    z = np.asarray(z)
    if not np.isfinite(z).all():
        raise ValueError("Samples must be finite.")
    lanes = np.stack((z.real, z.imag), axis=-1)
    scale = 2 ** (bits - 1)
    raw = np.rint(lanes * scale)
    saturated = (raw < -scale) | (raw >= scale)
    words = np.clip(raw, -scale, scale - 1).astype(np.int32) << (16 - bits)
    return words.astype("<i2"), int(saturated.sum())


def unpack(words):
    """Convert left-aligned signed sample pairs back to full-scale units."""
    a = np.asarray(words, dtype="<i2").astype(np.float32) / 32768
    return (a[..., 0] + 1j * a[..., 1]).astype(np.complex64)


def db(magnitude):
    return 20 * np.log10(np.maximum(np.abs(magnitude), 1e-15))


def cascade(stages):
    """Friis reference for matched linear stages, independent of the waveform model.

    Each (gain_dB, noise_figure_dB) describes an in-band power ratio. Only the
    first component of the result is a gain. The second is the total noise figure.
    """
    gain, factor = 1.0, 1.0
    for gain_db, noise_figure_db in stages:
        factor += (10 ** (noise_figure_db / 10) - 1) / gain
        gain *= 10 ** (gain_db / 10)
    return float(10 * np.log10(gain)), float(10 * np.log10(factor))


def receiver(rng, lo_hz=0, drive_db=0, jitter_s=25e-12):
    """Model the port, limiter, band-pass, LNA, attenuation, optional mixer and ADC.

    Compare paired runs with identical RNG seeds to change one variable at a time.
    The signal source contains a desired tone, a nearby tone, and a far one.
    The complex white noise is input-referred and dimensionless. The separate
    Friis exercise does not set the noise level of this waveform.
    """
    grid_fs = OVERSAMPLE * FS
    # Pre-roll settles both causal FIRs. A few extra samples support interpolation.
    grid = np.arange(-512, N * OVERSAMPLE + 8) / grid_fs
    tones = [(WANTED, .08), (9e6, .021), (15e6, .09)]
    source = sum(amp * np.exp(2j * np.pi * (f + lo_hz) * grid) for f, amp in tones)
    noise = (rng.standard_normal(grid.size) + 1j * rng.standard_normal(grid.size)) * .0003
    port = source * 10 ** (drive_db / 20) + noise
    protected = port / np.maximum(1.0, np.abs(port) / .5)  # radial limiter
    bpf = firwin(129, [1e6 + lo_hz, 11e6 + lo_hz], pass_zero=False, fs=grid_fs)
    selected = lfilter(bpf, 1, protected) * 10 ** (-1 / 20)
    amplified = selected * 10 ** (20 / 20)
    # Smooth compression near a 2-unit amplitude. No physical IP3 is assumed.
    lna = amplified / (1 + (np.abs(amplified) / 2) ** 6) ** (1 / 6)
    attenuated = lna * 10 ** (-4 / 20)
    mixed = attenuated * np.exp(-2j * np.pi * lo_hz * grid) if lo_hz else attenuated
    anti_alias = firwin(193, 9.1e6, window=("kaiser", 7), fs=grid_fs)
    driver = lfilter(anti_alias, 1, mixed) * 10 ** (-1 / 20)
    ideal_time = np.arange(N) / FS
    sample_time = ideal_time + rng.normal(0, jitter_s, N)
    sampled = CubicSpline(grid, driver, extrapolate=False)(sample_time)
    words, clipped = quantize(sampled)
    stages = {"port": port, "protected": protected, "selected": selected, "lna": lna,
              "attenuated": attenuated, "mixed": mixed, "driver": driver}
    # Retain the settled waveform and its independent, high-rate time axis.
    section = slice(512, 512 + N * OVERSAMPLE)
    return {
        "grid_s": grid[section], **{k: v[section] for k, v in stages.items()},
        "sample_time_s": sample_time, "sampled": sampled, "words": words,
        "saturated_lanes": clipped, "iq": unpack(words),
        "filter_delay_s": (len(bpf) + len(anti_alias) - 2) / (2 * grid_fs),
    }


def jitter_check(rng, frequency_hz=WANTED, rms_s=25e-12):
    """Separate clock error from receiver noise using a clean complex sinusoid."""
    dt = rng.normal(0, rms_s, 65536)
    relative_error = np.expm1(2j * np.pi * frequency_hz * dt)
    measured = -10 * np.log10(np.mean(np.abs(relative_error) ** 2))
    predicted = -db(2 * np.pi * frequency_hz * rms_s)  # small-angle approximation
    return float(measured), float(predicted)


def _plot(path, direct, converted, stressed):
    import matplotlib.pyplot as plt

    fig, (time_ax, freq_ax) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    t = direct["grid_s"][:100] * 1e6
    time_ax.plot(t, direct["driver"][:100].real, label="ADC driver")
    time_ax.plot(direct["sample_time_s"][:25] * 1e6, direct["iq"][:25].real,
                 "o", ms=4, label="I samples")
    time_ax.set(xlabel="Time (µs)", ylabel="Full scale")
    time_ax.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.0))
    for record, name, style in ((direct, "Direct", "-"), (converted, "Mixed", "--"),
                                (stressed, "Overload", ":")):
        if record is None:
            continue
        x = record["iq"]
        window = np.hanning(x.size)
        response = np.fft.fftshift(np.fft.fft(x * window)) / window.sum()
        f = np.fft.fftshift(np.fft.fftfreq(x.size, 1 / FS))
        freq_ax.plot(f / 1e6, db(response), style, lw=1, label=name)
    freq_ax.set(xlabel="Frequency (MHz)", ylabel="Amplitude (dBFS)",
                ylim=(-110, 10), xlim=(-10, 10))
    freq_ax.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.0))
    fig.suptitle("ADC input and sampled spectrum", weight="bold", color="#102d40", fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(ctx):
    seed = int(ctx.rng.integers(2**32))
    direct = receiver(np.random.default_rng(seed))
    iq = direct["iq"]
    ctx.data.update(iq=iq, sample_rate_hz=FS)
    direct["words"].tofile(ctx.out / "capture.iq16")
    metadata = {
        "format": "I then Q, little-endian signed int16, 14 significant bits left-aligned",
        "divide_counts_by": 32768, "sample_rate_hz": FS, "pairs": N, "epoch": 0,
        "sequence": 0, "first_sample_tick": 0, "tick_rate_hz": FS, "clock": "synthetic-A",
        "configuration": "direct-v1", "loss": False, "filter_delay_s": direct["filter_delay_s"],
        "jitter_rms_s": 25e-12, "tone_hz": WANTED, "fixture_seed": seed,
    }
    (ctx.out / "capture.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    np.savez_compressed(ctx.out / "front_end.npz", **direct)
    max_lane = np.max(np.abs(direct["words"].astype(np.int32)))
    metrics = {
        "sample_rate_hz": FS, "pairs": N, "bytes": direct["words"].nbytes,
        "headroom_db": float(-db(max_lane / 32768)), "saturated_lanes": direct["saturated_lanes"],
        "quantization_rms": float(np.sqrt(np.mean(np.abs(iq - direct["sampled"]) ** 2))),
    }
    converted = stressed = None
    if ctx.level >= 2:
        converted = receiver(np.random.default_rng(seed), lo_hz=16e6)
        np.savez_compressed(ctx.out / "mixed_path.npz", **converted)
        k = np.argmax(np.abs(np.fft.fft(converted["iq"])))
        metrics.update(mixed_bin_hz=float(np.fft.fftfreq(N, 1 / FS)[k]),
                       filter_delay_us=direct["filter_delay_s"] * 1e6)
    if ctx.level >= 3:
        stressed = receiver(np.random.default_rng(seed), drive_db=18)
        # Separate page 8 exercise. Assume a unity-gain mixer, last in the chain.
        gain, nf = cascade([(-2, 2), (20, 2), (0, 8)])
        _, nf_after = cascade([(20, 2), (-2, 2), (0, 8)])
        measured, predicted = jitter_check(ctx.rng)
        np.savez_compressed(ctx.out / "overload.npz", **stressed)
        metrics.update(overload_saturated_lanes=stressed["saturated_lanes"],
                       friis_gain_db=gain, loss_first_nf_db=nf, lna_first_nf_db=nf_after,
                       jitter_only_snr_db=measured, small_angle_snr_db=predicted)
    if ctx.plots:
        _plot(ctx.out / "sampling.png", direct, converted, stressed)
    return metrics
