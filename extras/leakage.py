"""Field guide p. 27 • Why random windows can overstate generalization.

This independent exercise uses no I/Q from the main classifier. Each recording
has its own random background unrelated to its label. All 20 windows inherit
that same background and binary label. Only the noisy Doppler feature has a
designed class-dependent distribution across recordings.
"""

import csv

import numpy as np
from scipy.spatial import cKDTree


def five_neighbors(x, y, train, test):
    """Vote with five neighbors in coordinates standardized on training rows."""
    center = x[train].mean(axis=0)
    scale = np.maximum(x[train].std(axis=0), 1e-12)
    tree = cKDTree((x[train] - center) / scale)
    _, nearest = tree.query((x[test] - center) / scale, k=5)
    labels = y[train][nearest]
    return (labels.sum(axis=1) >= 3).astype(int)


def compare(rng):
    ids = np.repeat(np.arange(120), 20)
    classes = rng.permutation(np.repeat([0, 1], 60))
    y = classes[ids]
    background = rng.normal(size=(120, 24))[ids] + rng.normal(0, 0.10, (len(y), 24))
    doppler = (2 * y[:, None] - 1) + rng.normal(0, 1.1, (len(y), 1))

    # Match the number of segments and class balance in both test sets.
    def sample_per_class(labels, n):
        return np.concatenate([rng.choice(np.flatnonzero(labels == k), n, replace=False)
                               for k in (0, 1)])

    random_rows = sample_per_class(y, 300)
    new_sessions = sample_per_class(classes, 15)
    tests = {"random_windows": np.isin(np.arange(len(y)), random_rows),
             "new_sessions": np.isin(ids, new_sessions)}
    rows = []
    for split, test in tests.items():
        train = ~test
        shared = np.intersect1d(ids[train], ids[test])
        for name, x in (("background", background), ("doppler", doppler),
                        ("both", np.column_stack([background, doppler]))):
            prediction = five_neighbors(x, y, train, test)
            rows.append(dict(split=split, features=name, shared_sessions=len(shared),
                             train_windows=int(train.sum()), test_windows=int(test.sum()),
                             accuracy=float((prediction == y[test]).mean())))
    return rows


def run(ctx):
    rows = compare(ctx.rng)
    with (ctx.out / "leakage.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if ctx.plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.5, 3.7), layout="constrained")
        for i, label in enumerate(("Random windows", "New sessions")):
            values = [row["accuracy"] for row in rows[3*i:3*i + 3]]
            bars = ax.bar(np.arange(3) + (i - 0.5) * 0.36, values, 0.36, label=label)
            ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=3)
        ax.set(title="Same classifier, different train/test split",
               xticks=range(3), xticklabels=["Background only", "Doppler only", "Both"],
               ylabel="Accuracy on 600 windows", ylim=(0, 1.15))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)
        fig.savefig(ctx.out / "leakage.png", dpi=150)
        plt.close(fig)
    return {row["split"] + "_background_accuracy": row["accuracy"] for row in rows
            if row["features"] == "background"}
