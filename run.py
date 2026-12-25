"""Run one exercise with its inputs, or the whole learning lab."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
VERSION = "1.0.0"
LEVELS = ("basic", "intermediate", "advanced")
# Explicit dependencies prevent a standalone lesson from using a previous run's output.
# Block 3 and block 4 take separate taps of the same ADC frame.
PLAN = {
    1: ("blocks.b01_rf", ()),
    2: ("blocks.b02_channelizer", (1,)),
    3: ("blocks.b03_dsp", (1, 2)),
    4: ("blocks.b04_transport", (1,)),
    5: ("blocks.b05_firmware", (4,)),
    6: ("blocks.b06_gpu", (5,)),
    7: ("blocks.b07_rfml", (6,)),
    8: ("blocks.b08_integration", (3, 7)),
    9: ("blocks.b09_workflow", (8,)),
    10: ("extras.e10_iq", ()),
    11: ("extras.e11_radar", ()),
    12: ("extras.e12_fusion", (11,)),
}


@dataclass
class Context:
    level: int
    seed: int
    rng: np.random.Generator
    out: Path
    plots: bool
    device: str
    data: dict
    metrics: dict


def plan(ids):
    """Resolve prerequisites exactly once. Return their execution order."""
    result = []

    def include(i):
        if i not in result:
            for dep in PLAN[i][1]:
                include(dep)
            result.append(i)
    for i in ids:
        include(i)
    return result


def new_output(base):
    """Never mingle evidence from two attempts, even with the same --out."""
    for n in range(1, 10_000):
        path = base if n == 1 else base.with_name(f"{base.name}-{n:02}")
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            continue
    raise RuntimeError("Please select another output directory.")


def write_json(file, payload):
    def cast(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)
    file.write_text(json.dumps(payload, default=cast, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def configure_plots():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 145, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "#fbfcfd",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#aab9c6", "axes.labelcolor": "#234154",
        "axes.titlecolor": "#102d40", "axes.titleweight": "bold",
        "axes.titlepad": 10, "axes.grid": True, "grid.alpha": .20,
        "axes.axisbelow": True, "font.size": 10,
        "axes.prop_cycle": mpl.cycler(color=["#087e83", "#cc582e", "#4057a1", "#895b9f", "#59803e"]),
    })


def execute(ids, level, seed, path, plots=True, device="cpu"):
    if plots:
        configure_plots()
    data, metrics = {}, {}
    summary = {
        "version": VERSION, "level": LEVELS[level - 1], "seed": seed,
        "started_utc": datetime.now(timezone.utc).isoformat(), "device_request": device,
        "runs": [], "complete": False,
    }
    write_json(path / "summary.json", summary)
    for i in plan(ids):
        mod = import_module(PLAN[i][0])
        out = path / PLAN[i][0].split(".")[-1]
        out.mkdir()
        # Separate streams make a fixed-seed block independent of which other labs ran.
        ctx = Context(level, seed, np.random.default_rng([seed, i]), out,
                      plots, device, data, metrics)
        print(f"  {i:02}  {mod.TITLE}", flush=True)
        start = time.perf_counter()
        result = mod.run(ctx)
        metrics[i] = result
        write_json(out / "metrics.json", result)
        summary["runs"].append({
            "number": i, "title": mod.TITLE, "folder": out.name,
            "lessons": mod.LESSONS[:level], "metrics": result,
            "wall_s": round(time.perf_counter() - start, 4),
        })
        write_json(path / "summary.json", summary)
    from report import render
    render(path, summary)
    summary["complete"] = True
    write_json(path / "summary.json", summary)
    return summary, data


def main(argv=None, single=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if single is None:
        parser.add_argument("blocks", nargs="*", help="Numbers from 1 to 12, 'core' (1-9), or 'all' (default)")
    parser.add_argument("--list", action="store_true", help="Print the map and exit")
    parser.add_argument("--level", choices=LEVELS, default="advanced")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="Fresh run folder. Existing names get a number suffix.")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--device", choices=["cpu", "auto", "cuda"], default="cpu")
    parser.add_argument("--open", action="store_true", help="Open the local report in a browser")
    args = parser.parse_args(argv)
    if args.list:
        for i, (module, deps) in PLAN.items():
            print(f"{i:2}  {import_module(module).TITLE:<45}  inputs {', '.join(map(str, deps)) or '-'}")
        return
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    ids = []
    for key in ([str(single)] if single else args.blocks or ["all"]):
        if key in ("core", "all"):
            ids.extend(range(1, 10) if key == "core" else PLAN)
        elif key.isdigit() and int(key) in PLAN:
            ids.append(int(key))
        else:
            parser.error("Select a block number 1 through 12, 'core', or 'all'.")
    default = ROOT / "runs" / f"{args.level}-{args.seed}"
    dest = new_output((args.out or default).expanduser().resolve())
    print(f"Signal lab {VERSION}  |  {args.level}  |  seed {args.seed}\n{dest}")
    summary, _ = execute(ids, LEVELS.index(args.level) + 1, args.seed,
                         dest, not args.no_plots, args.device)
    page = dest / "index.html"
    print(f"\nCompleted {len(summary['runs'])} exercises. Report: {page}")
    if args.open:
        import webbrowser
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
