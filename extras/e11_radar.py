"""11 | A separable FMCW lab with one synthetic moving reflector and a linear array."""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=11)
    raise SystemExit(0)

import json

import numpy as np
from scipy.signal import correlate, correlation_lags

TITLE = "Radar cube, angle and detection"
LESSONS = (
    "Map fast and slow FFT bins to range and signed radial speed.",
    "Recover broadside angle from complex receive channels. Try doubling the decoder's chirp interval.",
    "Test the range cut with CA-CFAR. Estimate false alarms in a separate noise experiment.",
)
C = 299_792_458.
FS = 10e6
SLOPE = 20e12
CHIRP_S = 50e-6
WAVELENGTH = C/77e9
P, RX, N = 128, 4, 256


def cube(rng, k=32, d=8, angle_deg=30., sigma=.24):
    """Shape [slow time, receiver, fast time]. Positive Doppler means increasing range."""
    slow = np.arange(P)[:, None, None] * d / P
    spatial = np.arange(RX)[None, :, None] * .5*np.sin(np.deg2rad(angle_deg))
    fast = np.arange(N)[None, None, :] * k / N
    z = np.exp(2j*np.pi*(slow + spatial + fast))
    noise = (rng.normal(size=z.shape) + 1j*rng.normal(size=z.shape)) / np.sqrt(2)
    return (z + sigma*noise).astype(np.complex64)


def transforms(x):
    # Do not pool complex receiver values. Retain phase for the angle estimate.
    wr, wd = np.hanning(N), np.hanning(P)[:, None, None]
    ranges = np.fft.fft(x*wr, axis=2) / wr.sum()
    doppler = np.fft.fftshift(np.fft.fft(ranges*wd, axis=0), axes=0) / wd.sum()
    return doppler[:, :, :N//2]


def axes(chirp_s=CHIRP_S):
    r = C*np.arange(N//2)*FS/N/(2*SLOPE)
    v = WAVELENGTH/2 * np.fft.fftshift(np.fft.fftfreq(P, chirp_s))
    return r, v


def broadside(values):
    """Half-wavelength uniform spacing, adjacent phase in [-pi, pi]."""
    delta = np.angle(np.vdot(values[:-1], values[1:]))
    return float(np.rad2deg(np.arcsin(np.clip(delta/np.pi, -1, 1))))


def ca_cfar(power, training=16, guard=2, pfa=.001):
    """Training and guard counts are per side. Untested edge cells keep NaN."""
    if not (training > 0 and guard >= 0 and 0 < pfa < 1):
        raise ValueError("Invalid training, guard or probability.")
    m, n = training + guard, 2*training
    if len(power) <= 2*m:
        raise ValueError("No eligible cells.")
    alpha = n*np.expm1(-np.log(pfa)/n)
    threshold = np.full(len(power), np.nan)
    for i in range(m, len(power)-m):
        ref = np.r_[power[i-m:i-guard], power[i+guard+1:i+m+1]]
        threshold[i] = alpha * ref.mean()
    return threshold, float(alpha)


def independent_trials(rng, alpha, trials=500_000, n=32):
    """Sum of n independent unit-mean exponentials is Gamma(n, 1)."""
    ref = rng.gamma(n, 1., size=trials) / n
    events = int((rng.exponential(size=trials) > alpha*ref).sum())
    return events


def delay_check():
    """Separate pulsed example. Compare matched filter lag with the inserted delay."""
    t = np.arange(64)
    reference = np.exp(1j*np.pi*.65*t**2/len(t))
    observed = np.pad(reference, (37, 120))
    corr = correlate(observed, reference)
    lags = correlation_lags(len(observed), len(reference))
    return int(lags[np.argmax(np.abs(corr))])


def run(ctx):
    x = cube(ctx.rng)
    rd = transforms(x)
    r, v = axes()
    power = np.abs(rd[:, 0, :])**2
    i, k = np.unravel_index(power.argmax(), power.shape)
    speed, distance = float(v[i]), float(r[k])
    angle = broadside(rd[i, :, k])
    obs = {"sensor": "sim_array", "frame": 0, "time_s": 0.0, "range_m": distance,
           "radial_mps": speed, "bearing_deg": angle, "convention": "positive receding",
           "calibration": "ideal-half-wavelength-v1"}
    ctx.data["observation"] = obs
    (ctx.out / "observation.json").write_text(json.dumps(obs, indent=2), encoding="utf-8")
    result = dict(range_bin=int(k), doppler_bin=int(i-P//2), range_m=distance,
                  radial_mps=speed, range_grid_m=float(r[1]), speed_grid_mps=float(v[1]-v[0]))
    payload = dict(cube=x, range_doppler=rd, range_m=r, velocity_mps=v)
    if ctx.level >= 2:
        error_ramp = np.exp(1j*np.deg2rad(10)*np.arange(RX))
        result.update(angle_deg=angle, angle_biased_deg=broadside(rd[i, :, k]*error_ramp),
                      doubled_interval_mps=float(axes(2*CHIRP_S)[1][i]),
                      matched_delay_samples=delay_check(), packed_i16_bytes=P*RX*N*4)
    if ctx.level == 3:
        threshold, alpha = ca_cfar(power[i])
        count = independent_trials(ctx.rng, alpha)
        result.update(alpha=alpha, peak_detected=bool(power[i, k] > threshold[k]),
                      theoretical_pfa=.001, independent_trials=500_000,
                      false_alarms=count, empirical_pfa=count/500_000,
                      expected_count_std=float(np.sqrt(500_000*.001*.999)))
        payload["threshold"] = threshold
    np.savez_compressed(ctx.out / "radar.npz", **payload)
    if ctx.plots:
        import matplotlib.pyplot as plt
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        dr, dv = r[1], v[1]-v[0]
        a.grid(False)
        img = a.imshow(10*np.log10(np.maximum(power, 1e-10)), origin="lower",
                       extent=(-dr/2, r[-1]+dr/2, v[0]-dv/2, v[-1]+dv/2),
                       aspect="auto", vmin=-65, vmax=0, cmap="magma", interpolation="nearest")
        fig.colorbar(img, ax=a, label="Power (dB re 1)")
        a.scatter(distance, speed, s=140, facecolors="none", edgecolors="cyan")
        a.set(title="Range–Doppler at receiver 0", ylabel="Radial speed (m/s)", xlabel="Range (m)")
        b.plot(r, 10*np.log10(np.maximum(power[i], 1e-10)), label="Power")
        if ctx.level == 3:
            b.plot(r, 10*np.log10(threshold), label="CA-CFAR")
        b.set(title=f"Cut at {speed:+.2f} m/s", ylabel="Power (dB re 1)", xlabel="Range (m)")
        b.legend(loc="upper right")
        fig.savefig(ctx.out / "range_doppler.png")
        plt.close(fig)
    return result
