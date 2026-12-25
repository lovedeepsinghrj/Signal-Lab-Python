"""07 • Train, freeze and replay a three-class synthetic spectrum classifier.

Only the synthetic generator supplies labels. The actual block 06 frame is an
unlabeled example, excluded from all model selection and accuracy statistics.
The model receives the entire unshifted, symmetric-Hann power spectrum.
"""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=7)
    raise SystemExit(0)


import csv
import hashlib
import json
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from blocks.b06_gpu import reference
from extras import leakage


TITLE = "RF machine learning"
LESSONS = (
    "Find the strongest separate spectral peaks. Compare your label with the model's prediction.",
    "Inspect the training-only normalization, validation scores and abstention decision.",
    "Reload the frozen model. Compare held-out errors, confidence and coverage across noise conditions.",
)
LABELS = ("tone", "two_tone", "sweep")
FEATURES = ("peak_share_db", "second_to_first_db", "entropy", "top8_share_db")
SCHEMA = "hann-power-v1"
SEGMENTS = 3
POLICIES = (0.0, 0.55, 0.70, 0.80, 0.90, 0.95)


@dataclass(frozen=True)
class Capture:
    """A seed defines a whole recording, including its shared random conditions."""
    uid: int
    seed: int
    label: int
    condition: str


def split_groups(rng, counts=(24, 10, 12)):
    """Assign complete capture IDs before generating any segments or fitting statistics."""
    groups = dict(train=[], validation=[], test=[])
    uid = 0
    for label in range(len(LABELS)):
        for name, count in zip(groups, counts):
            for i in range(count):
                seed = int(rng.integers(2**63))
                groups[name].append(Capture(uid, seed, label, "weak" if i % 2 else "clear"))
                uid += 1
    return groups


def generate(capture, n):
    """Continuous records. White-noise variance follows the clean signal's mean power."""
    rng = np.random.default_rng(capture.seed)
    t = np.arange(n * SEGMENTS)
    f = rng.uniform(-0.30, 0.30)               # cycles/sample
    phase = f * t + rng.random()
    if capture.label == 2:
        span = rng.uniform(0.015, 0.20)
        phase += 0.5 * span * t**2 / len(t)
    z = np.exp(2j * np.pi * phase)
    if capture.label == 1:
        other = f + rng.uniform(0.02, 0.18)
        z += rng.uniform(0.14, 1.0) * np.exp(2j * np.pi * (other * t + rng.random()))
    snr_db = rng.uniform(-16, -5) if capture.condition == "weak" else rng.uniform(2, 48)
    noise_sd = np.sqrt(np.mean(np.abs(z)**2) / (2 * 10**(snr_db / 10)))
    return z + noise_sd * (rng.normal(size=len(t)) + 1j * rng.normal(size=len(t)))


def features(power):
    """Rows are spectra. Mask the main lobe before measuring the second peak."""
    p = np.atleast_2d(np.asarray(power, dtype=float))
    if p.ndim != 2 or p.shape[1] < 16 or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("Expected finite, nonnegative spectra with at least 16 bins.")
    if np.any(p.sum(axis=1) == 0):
        raise ValueError("A zero-energy frame has no spectral features.")
    p = p / p.sum(axis=1, keepdims=True)
    first = p.max(axis=1)
    # Circular distance also excludes neighboring bins across the DC boundary.
    nearby = (p.argmax(axis=1)[:, None] + np.arange(-4, 5)) % p.shape[1]
    masked = p.copy()
    np.put_along_axis(masked, nearby, 0.0, axis=1)
    ratio = masked.max(axis=1) / first
    entropy = -(p * np.log(np.maximum(p, 1e-15))).sum(axis=1) / np.log(p.shape[1])
    top8 = np.partition(p, -8, axis=1)[:, -8:].sum(axis=1)
    return np.column_stack((10 * np.log10(first), 10 * np.log10(np.maximum(ratio, 1e-12)),
                            entropy, 10 * np.log10(top8)))


def dataset(groups, n):
    """Only now split each assigned record into nonoverlapping FFT frames."""
    x = [features(reference(generate(c, n).reshape(SEGMENTS, n))) for c in groups]
    y = np.repeat([c.label for c in groups], SEGMENTS)
    return np.vstack(x), y


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def design(x, model):
    z = (x - model["mean"]) / model["scale"]
    return np.column_stack((z, np.ones(len(z))))  # Last coefficient is the bias.


def train(x, y, n):
    """A small multinomial logistic regression. All learned statistics use training rows."""
    model = dict(mean=x.mean(axis=0), scale=np.maximum(x.std(axis=0), 1e-9),
                 bins=n, schema=SCHEMA, labels=LABELS, features=FEATURES,
                 temperature=1.0, threshold=0.0)
    z = design(x, model)
    weights = np.zeros((z.shape[1], len(LABELS)))
    target = np.eye(len(LABELS))[y]
    for _ in range(450):
        gradient = z.T @ (softmax(z @ weights) - target) / len(z)
        gradient[:-1] += 0.001 * weights[:-1]
        weights -= 0.45 * gradient
    model["weights"] = weights
    return model


def scores(x, model):
    return softmax((design(x, model) @ model["weights"]) / model["temperature"])


def select_policy(model, x, y):
    """Select temperature by validation cross entropy, then error at ≥80% coverage."""
    logits = design(x, model) @ model["weights"]

    def loss(t):
        p = softmax(logits / t)[np.arange(len(y)), y]
        return -np.log(np.maximum(p, 1e-15)).mean()

    model["temperature"] = min((0.5, 0.75, 1.0, 1.5, 2.0), key=loss)
    p = scores(x, model)
    choices = []
    for threshold in POLICIES:
        keep = p.max(axis=1) >= threshold
        if keep.mean() >= 0.8:
            error = np.mean(p.argmax(axis=1)[keep] != y[keep])
            choices.append((error, -keep.mean(), threshold))
    model["threshold"] = min(choices)[2]


def load_model(path):
    with np.load(path, allow_pickle=False) as archive:
        model = dict(archive)
    if (str(model["schema"]) != SCHEMA or tuple(model["labels"]) != LABELS
            or tuple(model["features"]) != FEATURES):
        raise ValueError("Incompatible feature or label order.")
    return model


def infer(power, model):
    """Inference only. Abstention is a decision policy, never a fourth class."""
    if np.shape(power) != (int(model["bins"]),):
        raise ValueError("Spectrum does not match the frozen model's input shape.")
    p = scores(features(power), model)[0]
    label = LABELS[int(p.argmax())] if p.max() >= model["threshold"] else "abstain"
    return label, p


def publication_status(result, latest_input_id, now_ms):
    """Same-clock freshness contract for a downstream consumer."""
    if result["input_id"] != latest_input_id:
        return "superseded"
    if now_ms > result["expires_ms"]:
        return "expired"
    return "abstained" if result["prediction"] == "abstain" else "accepted"


def evaluate(p, y, threshold):
    """Top-1 accuracy uses all rows. Selective error only uses accepted rows."""
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    keep = conf >= threshold
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(np.abs((correct[bins == i] - conf[bins == i]).sum()) for i in range(10)) / len(y)
    return dict(rows=len(y), accuracy=float(correct.mean()), coverage=float(keep.mean()),
                accepted_error=float(1 - correct[keep].mean()) if keep.any() else None,
                calibration_error_10_bins=float(ece))


def write_evaluation(out, groups, model, original, n, plots):
    """One pass through held-out captures after freezing the configuration."""
    x, y = dataset(groups, n)
    p = scores(x, model)
    reload_error = float(np.max(np.abs(p - scores(x, original))))
    if reload_error > 1e-12:
        raise ValueError("Frozen inference package failed replay parity.")
    threshold = float(model["threshold"])
    report = evaluate(p, y, threshold)
    conditions = np.repeat([c.condition for c in groups], SEGMENTS)
    by_condition = {}
    for condition in ("weak", "clear"):
        sel = conditions == condition
        by_condition[condition] = evaluate(p[sel], y[sel], threshold)
        # Shift in standardized feature means is a diagnostic, not an accuracy estimate.
        by_condition[condition]["mean_shift_rms"] = float(np.sqrt(
            np.mean(((x[sel].mean(axis=0) - model["mean"]) / model["scale"])**2)))
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(cm, (y, p.argmax(axis=1)), 1)
    recall = dict(zip(LABELS, (cm.diagonal() / cm.sum(axis=1)).tolist()))
    report.update(conditions=by_condition, labels=LABELS, recall=recall,
                  confusion_true_rows_all_predictions=cm.tolist())
    (out / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["capture", "segment", "condition", "true", "argmax", "accepted", *LABELS])
        for i, row in enumerate(p):
            capture = groups[i // SEGMENTS]
            writer.writerow([capture.uid, i % SEGMENTS, capture.condition, LABELS[y[i]],
                             LABELS[row.argmax()], row.max() >= threshold, *row])
    if plots:
        import matplotlib.pyplot as plt

        fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
        a.imshow(cm, cmap="Blues", vmin=0)
        a.grid(False)
        for (i, j), count in np.ndenumerate(cm):
            a.text(j, i, str(count), ha="center", va="center",
                   color="white" if count > cm.max() * 0.6 else "#152c41")
        names = [name.replace("_", " ") for name in LABELS]
        a.set(xticks=range(3), xticklabels=names, yticks=range(3), yticklabels=names,
              title="All held-out segments", ylabel="True class", xlabel="Highest score")
        for i, key in enumerate(("accuracy", "coverage")):
            b.bar(np.arange(2) + 0.32 * (i - 0.5), [v[key] for v in by_condition.values()],
                  0.32, label=key.capitalize())
        b.set(xticks=[0, 1], xticklabels=["Weak", "Clear"], ylim=(0, 1.05),
              ylabel="Fraction", title="Performance by condition")
        b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)
        fig.savefig(out / "evaluation.png", dpi=150)
        plt.close(fig)
    return dict(test_accuracy=report["accuracy"], coverage=report["coverage"],
                accepted_error=report["accepted_error"], reload_max_error=reload_error,
                test_segments=len(y), test_captures=len(groups))


def plot_scores(out, result):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.1), layout="constrained")
    p = list(result["scores"].values())
    bars = ax.barh([name.replace("_", " ") for name in LABELS], p, height=0.55)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in p], padding=4)
    ax.set(xlim=(0, 1.15), xlabel="Softmax score",
           title="Block 06 spectrum  /  decision = " + result["prediction"].replace("_", " "))
    ax.set_xlabel(f"Softmax score  /  minimum to accept = {result['threshold']:.2f}")
    fig.savefig(out / "scores.png", dpi=150)
    plt.close(fig)


def run(ctx):
    power = ctx.data["gpu_power"]
    n = len(power)
    groups = split_groups(ctx.rng)
    train_x, train_y = dataset(groups["train"], n)
    val_x, val_y = dataset(groups["validation"], n)
    model = train(train_x, train_y, n)
    model["sample_rate_hz"] = ctx.data.get("sample_rate_hz", 20e6)
    if ctx.level >= 2:
        select_policy(model, val_x, val_y)
    val_p = scores(val_x, model)
    val = evaluate(val_p, val_y, model["threshold"])
    np.savez(ctx.out / "model.npz", **model)
    frozen = load_model(ctx.out / "model.npz")
    start = perf_counter_ns()
    label, p = infer(power, frozen)
    infer_us = (perf_counter_ns() - start) / 1e3
    # A separate, illustrative application clock uses t = 0 at capture.
    version = hashlib.sha256((ctx.out / "model.npz").read_bytes()).hexdigest()[:16]
    result = dict(input_id="epoch0-frame0", model_version=version, prediction=label,
                  clock="illustrative application time", expires_ms=25, published_ms=8,
                  scores=dict(zip(LABELS, p.tolist())),
                  schema=SCHEMA, temperature=model["temperature"], threshold=model["threshold"],
                  score_meaning="Softmax scores on three synthetic classes. No real-world calibration assumed.")
    result["status"] = publication_status(result, result["input_id"], result["published_ms"])
    ctx.data["rfml_result"] = result
    (ctx.out / "prediction.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if ctx.plots:
        plot_scores(ctx.out, result)
    metrics = dict(prediction=label, max_score=float(p.max()), validation_accuracy=val["accuracy"],
                   threshold=model["threshold"], inference_us=infer_us)
    if ctx.level >= 2:
        with (ctx.out / "validation_policy.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["threshold", "coverage", "accepted_error", "eligible", "selected"])
            for threshold in POLICIES:
                trial = evaluate(val_p, val_y, threshold)
                writer.writerow([threshold, trial["coverage"], trial["accepted_error"],
                                 trial["coverage"] >= 0.8, threshold == model["threshold"]])
        with (ctx.out / "splits.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "capture", "seed", "label", "condition", "segments"])
            for name, captures in groups.items():
                for c in captures:
                    writer.writerow([name, c.uid, c.seed, LABELS[c.label], c.condition, SEGMENTS])
        metrics.update(temperature=model["temperature"], validation_coverage=val["coverage"])
    if ctx.level >= 3:
        metrics.update(write_evaluation(ctx.out, groups["test"], frozen, model, n, ctx.plots))
        metrics["expired_result_status"] = publication_status(result, result["input_id"], 26)
        metrics.update(leakage.run(ctx))
    return metrics
