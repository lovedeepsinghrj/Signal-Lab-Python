"""12 | Track a receding cart and align an independent, delayed range sensor."""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=12)
    raise SystemExit(0)

import csv

import numpy as np

TITLE = "Tracking, timing and sensor fusion"
LESSONS = (
    "Start from the radar estimate. Compare a raw range series with an alpha–beta track.",
    "Check predictions and covariance during missed observations. Which sensor gets more weight?",
    "Inject a late delivery, a time offset and a yaw error. Compare against the same trajectory.",
)


def alpha_beta(z, dt, initial, alpha=.38, beta=.08):
    r, v = initial
    history = []
    for n, value in enumerate(z):
        if n:
            r += dt*v
        if np.isfinite(value):
            residual = value-r
            r += alpha*residual
            v += beta*residual/dt
        history.append((r, v))
    return np.array(history)


def update(x, cov, measurement, row, variance):
    """One independent scalar update, with the Joseph covariance formula."""
    h = np.array(row)
    s = h@cov@h + variance
    gain = cov@h / s
    residual = measurement - h@x
    a = np.eye(2)-np.outer(gain, h)
    cov = a@cov@a.T + variance*np.outer(gain, gain)
    return x + gain*residual, (cov+cov.T)/2


def kalman(z, dt, initial, auxiliary=None, lag=.0):
    """Receive a second range at time t-lag, modeled as r(t)-lag*v(t).

    Assume constant radial velocity within the small lag. The noises of the
    two ranges are independent. The auxiliary observation is never reused.
    """
    x, cov = np.array(initial, dtype=float), np.diag([.5**2, .5**2])
    f = np.array([[1., dt], [0., 1.]])
    g = np.array([dt**2/2, dt])
    q = .45**2 * np.outer(g, g)
    states, covariances = [], []
    for i, value in enumerate(z):
        if i:
            x = f@x
            cov = f@cov@f.T + q
        if np.isfinite(value):
            x, cov = update(x, cov, value, [1., 0.], .30**2)
        if auxiliary is not None and np.isfinite(auxiliary[i]):
            x, cov = update(x, cov, auxiliary[i], [1., -lag], .12**2)
        states.append(x)
        covariances.append(cov)
    return np.array(states), np.array(covariances)


def rotate(point, covariance, yaw_deg, translation):
    """2D rigid sensor-to-vehicle transform for known calibration."""
    a = np.deg2rad(yaw_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return rot@point + translation, rot@covariance@rot.T


def rmse(predicted, truth):
    return float(np.sqrt(np.nanmean((predicted-truth)**2)))


def run(ctx):
    obs = ctx.data["observation"]
    r0, v0 = obs["range_m"], obs["radial_mps"]
    # This is a new truth trajectory seeded by a single synthetic radar observation.
    # Positive range is outward. Truth is retained only for evaluation.
    t = np.arange(160)*.05
    truth = r0 + v0*t
    initial = [r0+.20, v0-.35]
    raw = truth + ctx.rng.normal(0, .30, t.size)
    raw[55:68] = np.nan
    ab = alpha_beta(raw, .05, initial)[:, 0]
    result = dict(frames=len(t), missing_radar=int(np.isnan(raw).sum()),
                  raw_available_rmse_m=rmse(raw, truth), alpha_beta_rmse_m=rmse(ab, truth))
    table = dict(time_s=t, truth_m=truth, radar_m=raw, alpha_beta_m=ab)
    if ctx.level >= 2:
        state, cov = kalman(raw, .05, initial)
        table.update(kalman_m=state[:, 0], kalman_mps=state[:, 1], range_std_m=np.sqrt(cov[:, 0, 0]))
        result.update(radar_kalman_rmse_m=rmse(state[:, 0], truth),
                      min_cov_eigenvalue=float(np.linalg.eigvalsh(cov).min()))
    if ctx.level == 3:
        lag = .05
        second = r0 + v0*(t-lag) + ctx.rng.normal(0, .12, t.size)
        # A delayed delivery has its original measurement time. Keep the raw
        # observation in the CSV, but exclude it from every comparison.
        arrivals = t.copy()
        arrivals[105] += .4
        stale = arrivals-(t-lag) > .1
        accepted = np.where(stale, np.nan, second)
        aligned, p = kalman(raw, .05, initial, accepted, lag)
        naive, _ = kalman(raw, .05, initial, accepted, 0.)
        auxiliary, _ = kalman(np.full_like(raw, np.nan), .05, initial, accepted, lag)
        point, rotated_cov = rotate(np.array([50., 0]), np.diag([.09, .01]), 1., np.zeros(2))
        result.update(unaligned_rmse_m=rmse(naive[:, 0], truth),
                      second_only_rmse_m=rmse(auxiliary[:, 0], truth),
                      aligned_rmse_m=rmse(aligned[:, 0], truth),
                      stale_excluded=int(stale.sum()), time_bias_at_20_mps_m=20*lag,
                      yaw_cross_range_m=float(point[1]), rotated_y_variance_m2=float(rotated_cov[1, 1]))
        table.update(second_measurement_s=t-lag, second_arrival_s=arrivals,
                     second_m=second, excluded=stale, second_only_m=auxiliary[:, 0],
                     fused_m=aligned[:, 0], unaligned_m=naive[:, 0],
                     fused_std_m=np.sqrt(p[:, 0, 0]))
    with (ctx.out / "tracks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(table.keys())
        w.writerows(zip(*table.values()))
    if ctx.plots:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 3.9), layout="constrained")
        ax.scatter(t, raw-truth, s=10, color="#92a6b3", label="Radar samples")
        ax.plot(t, ab-truth, label="Alpha–beta", lw=1.2)
        if ctx.level >= 2:
            ax.plot(t, state[:, 0]-truth, label="Kalman", lw=1.6)
        if ctx.level == 3:
            ax.plot(t, aligned[:, 0]-truth, label="Time-aligned fusion", lw=1.6)
        ax.axhline(0, lw=.7, color="#536277")
        ax.axvspan(t[55], t[68], alpha=.12, color="#e29734", label="Radar dropout")
        ax.set(title="Range error against the same simulated trajectory",
               ylabel="Estimate minus truth (m)", xlabel="Observation time (s)")
        ax.legend(loc="upper center", ncol=3, fontsize=9)
        fig.savefig(ctx.out / "tracking.png")
        plt.close(fig)
    return result
