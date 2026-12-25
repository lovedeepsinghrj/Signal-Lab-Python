"""10 | File contract and two independent readers for the study guide fixture."""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=10)
    raise SystemExit(0)

import json
import struct

import numpy as np

TITLE = "I/Q file replay and fault isolation"
LESSONS = (
    "Reconstruct signed I/Q pairs and estimate a coherent tone using the FFT.",
    "Compare a phase-increment estimator using an independent byte reader.",
    "Break byte order, lane order, count, scale and rate. Inspect the first failed check.",
)
FORMAT = "I then Q, little-endian signed int16"
META = dict(format=FORMAT, pairs=4096, divide_counts_by=32768,
            sample_rate_hz=2_000_000, tone_hz=250_000)


def unpack(payload, meta):
    """Validate layout before interpreting signed counts. Ignore no trailing bytes."""
    if not str(meta["format"]).startswith(FORMAT):
        raise ValueError("Unsupported packing. Expected little-endian I16 then Q16.")
    n, rate, scale = meta["pairs"], meta["sample_rate_hz"], meta["divide_counts_by"]
    if not isinstance(n, int) or n < 2 or len(payload) != 4*n:
        raise ValueError("Invalid byte count or partial I/Q pair.")
    if not np.isfinite([rate, scale]).all() or rate <= 0 or scale <= 0:
        raise ValueError("Rate and scale must be finite and positive.")
    words = np.frombuffer(payload, dtype="<i2").astype(float).reshape(n, 2)
    return (words[:, 0] + 1j*words[:, 1]) / scale


def fft_peak(z, fs):
    k = np.argmax(np.abs(np.fft.fft(z)))
    return float(np.fft.fftfreq(len(z), 1/fs)[k])


def phase_rate(payload, fs):
    """Decode each pair again and average adjacent complex products in counts."""
    pairs = struct.iter_unpack("<hh", payload)
    prev = complex(*next(pairs))
    corr = 0j
    for i, q in pairs:
        x = complex(i, q)
        corr += prev.conjugate()*x
        prev = x
    if abs(corr) == 0:
        raise ValueError("No phase reference.")
    return float(np.angle(corr) * fs / (2*np.pi))


def first_fault(payload, meta):
    """Applies only to the known +250 kHz, 12,000-count lab fixture."""
    try:
        z = unpack(payload, meta)
    except ValueError as err:
        return str(err)
    if z[0] != 12_000/32768:
        return "first signed pair or scale"
    if fft_peak(z, meta["sample_rate_hz"]) != 250_000:
        return "signed frequency"
    return "pass"


def run(ctx):
    n, fs = META["pairs"], META["sample_rate_hz"]
    signal = 12_000 * np.exp(2j*np.pi*META["tone_hz"]*np.arange(n)/fs)
    words = np.rint(np.stack((signal.real, signal.imag), axis=-1)).astype("<i2")
    payload = words.tobytes()
    (ctx.out / "tone.iq16").write_bytes(payload)
    (ctx.out / "tone.json").write_text(json.dumps(META, indent=2), encoding="utf-8")
    z = unpack(payload, META)
    result = dict(fft_hz=fft_peak(z, fs), first_i_count=int(words[0, 0]), duration_ms=n*1e3/fs)
    if ctx.level >= 2:
        result["phase_hz"] = phase_rate(payload, fs)
        if abs(result["phase_hz"] - result["fft_hz"]) > .1:
            raise AssertionError("The decoders disagree.")
    if ctx.level == 3:
        swap = words[:, ::-1].tobytes()
        trials = {
            "partial_pair": (payload[:-1], META),
            "opposite_endian": (words.byteswap().tobytes(), META),
            "I_Q_reversed": (swap, META),
            "wrong_full_scale": (payload, dict(META, divide_counts_by=16384)),
            "wrong_rate": (payload, dict(META, sample_rate_hz=1e6)),
        }
        failures = {k: first_fault(*args) for k, args in trials.items()}
        if first_fault(payload, META) != "pass" or "pass" in failures.values():
            raise AssertionError("A fixture check failed to distinguish the cases.")
        result.update(faults_caught=len(failures), swapped_hz=phase_rate(swap, fs))
        (ctx.out / "faults.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    if ctx.plots:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
        ax.plot(np.arange(24), z.real[:24], "o-", label="I")
        ax.plot(np.arange(24), z.imag[:24], "s--", label="Q")
        ax.set(title="A positive tone rotates from I toward Q", xlabel="Sample index",
               ylabel="Full scale", xticks=np.arange(0, 24, 2))
        ax.legend(ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.18))
        fig.savefig(ctx.out / "tone.png")
        plt.close(fig)
    return result
