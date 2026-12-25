"""08 | Compare independent observations, preserve rejects and assess timing validity."""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=8)
    raise SystemExit(0)

from collections import Counter
import csv
import json
import struct

import numpy as np

TITLE = "Integration and test"
LESSONS = (
    "Can the host reproduce every ADC code and recover the right signed frequencies?",
    "Inject a swapped lane. Which check catches it before the power peak looks plausible?",
    "Correlate unique results against a capture ledger. How many met the deadline?",
)
# Separate value limits and time limits. These are synthetic exercise criteria.
LIMITS = {"raw_hz": 6e6, "ddc_hz": 1e6, "max_bins": 1.0,
          "power_atol": 2e-6, "deadline_ms": 25, "min_unique": 100}


def fft_check(x, fs):
    freq = np.fft.fftfreq(len(x), 1 / fs)
    return float(freq[np.argmax(np.abs(np.fft.fft(x)))])


def valid_inference(result):
    """Reject a malformed, stale, mismatched or inconsistent prediction."""
    try:
        scores = result["scores"]
        top = max(scores, key=scores.get)
        accept = scores[top] >= result["threshold"]
        return (
            result["input_id"] == "epoch0-frame0" and
            0 <= result["published_ms"] <= result["expires_ms"] and
            result["schema"] == "hann-power-v1" and bool(result["model_version"]) and
            set(scores) == {"tone", "two_tone", "sweep"} and
            result["prediction"] == (top if accept else "abstain") and
            result["status"] == ("accepted" if accept else "abstained") and
            0 <= result["threshold"] <= 1 and
            np.isclose(sum(scores.values()), 1.) and
            all(0 <= score <= 1 for score in scores.values())
        )
    except (KeyError, TypeError, AttributeError, ValueError):
        return False


def verify(data):
    x, y, z = data["iq"], data["host_iq"], data["baseband"]
    fs, fout = data["sample_rate_hz"], data["baseband_rate_hz"]
    power = data["gpu_power"]
    w = np.hanning(len(y))
    expected = abs(np.fft.fft(y * w) / w.sum()) ** 2
    raw = fft_check(y, fs)
    after = fft_check(z, fout)
    error = float(np.max(abs(expected - power)))
    result = data["rfml_result"]
    tests = {
        "layout": x.shape == y.shape == (4096,) and x.dtype == y.dtype == np.complex64,
        "transport": np.array_equal(x, y),
        "clock": fs == 20_000_000 and fout == 5_000_000,
        "raw_peak": abs(raw - LIMITS["raw_hz"]) <= LIMITS["max_bins"] * fs / len(y),
        "ddc_peak": abs(after - LIMITS["ddc_hz"]) <= LIMITS["max_bins"] * fout / len(z),
        "power": power.shape == y.shape and error <= LIMITS["power_atol"],
        "inference": valid_inference(result),
        "dsp_estimate": (data["peak_hz"] is not None and
                         abs(data["peak_hz"] - LIMITS["ddc_hz"]) < 5000),
    }
    return {k: bool(v) for k, v in tests.items()}, raw, after, error


def trace_sample(data, index=173):
    """Locate one pair in the ADC array, AXI packet and independent host buffer."""
    pair_in_beat = index % 4
    offset = 4*index
    i, q = struct.unpack_from("<hh", data["stream_frame"], offset)
    a, b = data["iq"][index], data["host_iq"][index]
    if a != complex(i, q)/32768 or a != b:
        raise ValueError("Sample does not match ADC, packet and host.")
    return dict(index=index, time_us=index*1e6/data["sample_rate_hz"],
                beat=index//4, pair_within_beat=pair_in_beat, byte_offset=offset,
                I=i, Q=q, host_real=float(b.real), host_imag=float(b.imag))


def synthesize(rng, n=400, inject=True):
    """Separate 20 Hz timing scenario. Values are invented times on a common clock."""
    captures = {i: i * 50.0 for i in range(n)}
    rows = []
    for i, t in captures.items():
        stages = np.array([6.4, 1., 4., 6., 2.]) + rng.uniform(-.25, .25, 5)
        if inject and i in (3, 71, 77):
            continue
        if inject and i % 31 == 0:
            stages[2] += 12.
        row = dict(frame=i, capture_ms=t, published_ms=t + float(stages.sum()),
                   clock="B" if inject and i == 5 else "A", valid=not inject or i != 12)
        rows.append(row)
        if inject and i in (15, 96):
            rows.append(row.copy())
    return captures, rows


def correlate(captures, observations, deadline=25., minimum=100):
    """Exclude every copy of a duplicate. Include late, eligible rows in percentiles."""
    counts = Counter(r["frame"] for r in observations)
    log, latency, status = [], [], Counter()
    for row in observations:
        i = row["frame"]
        elapsed = row["published_ms"] - row["capture_ms"]
        if i not in captures:
            flag = "unmatched"
        elif counts[i] != 1:
            flag = "duplicate"
        elif not row["valid"]:
            flag = "invalid"
        elif (row["clock"] != "A" or row["capture_ms"] != captures[i]
              or not np.isfinite(elapsed) or elapsed < 0):
            flag = "bad_time"
        else:
            flag = "late" if elapsed > deadline else "on_time"
            latency.append(elapsed)
        log.append(dict(row, status=flag))
        status[flag] += 1
    for i in sorted(set(captures) - set(counts)):
        log.append(dict(frame=i, capture_ms=captures[i], status="missing"))
        status["missing"] += 1
    p50, p99 = (map(float, np.percentile(latency, [50, 99])) if latency else (None, None))
    if len(latency) < minimum or not latency:
        disposition = "inconclusive"
    else:
        disposition = "pass" if p99 <= deadline else "fail"
    report = dict(expected=len(captures), observed_rows=len(observations),
                  matched=len(latency), missing=status["missing"], late=status["late"],
                  duplicate_rows=status["duplicate"], invalid=status["invalid"],
                  bad_time=status["bad_time"], unmatched=status["unmatched"],
                  on_time=status["on_time"], p50_ms=p50, p99_ms=p99,
                  deadline_ms=deadline, p99_disposition=disposition)
    return report, log


def run(ctx):
    checks, raw, ddc, err = verify(ctx.data)
    evidence = {"case": "IQ-02 / MEM-04 / ML-06", "version": 1, "seed": ctx.seed,
                "owner": "lab participant", "criteria": LIMITS, "checks": checks}
    if not all(checks.values()):
        (ctx.out / "evidence.json").write_text(json.dumps(evidence, indent=2))
        raise ValueError(f"Replay verification failed: {checks}")
    result = dict(replay="pass", host_peak_hz=raw, ddc_full_1024_bin_hz=ddc,
                  ddc_steady_estimate_hz=ctx.data["peak_hz"],
                  max_power_error=err, checks_passed=sum(checks.values()))
    if ctx.level >= 2:
        evidence["sample"] = trace_sample(ctx.data)
        y = ctx.data["host_iq"]
        wrong = dict(ctx.data, host_iq=y.imag + 1j*y.real)
        broken, swapped, _, _ = verify(wrong)
        evidence["swapped_IQ"] = broken
        if broken["transport"] or broken["raw_peak"]:
            raise AssertionError("Lane swap was missed.")
        result["swapped_peak_hz"] = swapped
        result["lane_fault_detected"] = True
    if ctx.level == 3:
        seed = int(ctx.rng.integers(2**32))
        good, _ = correlate(*synthesize(np.random.default_rng(seed), inject=False))
        captures, rows = synthesize(np.random.default_rng(seed))
        stats, log = correlate(captures, rows, LIMITS["deadline_ms"], LIMITS["min_unique"])
        with (ctx.out / "timing.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log[0]))
            writer.writeheader()
            writer.writerows(log)
        evidence["timing_basis"] = "Simulated 20 Hz sequence, illustrative 25 ms limit, injected faults"
        evidence["clean_baseline"] = good
        evidence["timing_seed"] = seed
        result["clean_sim_p99_ms"] = good["p99_ms"]
        if good["p99_disposition"] != "pass" or stats["p99_disposition"] != "fail":
            raise AssertionError("Timing check missed an injected fault.")
        evidence["timing"] = stats
        evidence["retest"] = "Remove the added 12 ms queue delay and repeat with identical frame IDs."
        result.update({f"sim_{k}": v for k, v in stats.items()})
        if ctx.plots:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
            for flag, color in [("on_time", "#087e83"), ("late", "#c55224")]:
                use = [r for r in log if r["status"] == flag]
                ax.scatter([r["frame"] for r in use],
                           [r["published_ms"]-r["capture_ms"] for r in use],
                           c=color, s=13, label=flag.replace("_", " "))
            ax.axhline(stats["deadline_ms"], color="#48576c", ls="--", label="25 ms deadline")
            ax.set(title="Injected queue delays in a separate 20 Hz simulation",
                   xlabel="Frame ID", ylabel="Acquisition to result (ms)")
            ax.legend(ncol=3, loc="center right")
            fig.savefig(ctx.out / "latency.png")
            plt.close(fig)
    (ctx.out / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return result
