"""09 | Reproduce a small change, run the checks and assemble local review evidence."""

# Direct execution uses the same inputs and reporting as the main runner.
if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run import main
    main(single=9)
    raise SystemExit(0)

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
import numpy as np
import scipy

TITLE = "Software workflow and review"
LESSONS = (
    "Reproduce a timestamp unit error. What makes the regression test discriminate?",
    "Run the local test suite and relate its output to the exact source revision.",
    "Verify a local candidate archive. What still needs human review before release?",
)
ROOT = Path(__file__).resolve().parents[1]


def tick_to_us(tick, frequency):
    if frequency <= 0:
        raise ValueError("The tick rate must be positive.")
    return tick * 1_000_000 / frequency


def fingerprint(content):
    return hashlib.sha256(content).hexdigest()


def manifest():
    """Only project sources, tests, documentation and dependency declarations."""
    files = [ROOT / name for name in (
        "run.py", "report.py", "requirements.txt", "README.md", "GUIDE.md",
        "requirements-tested.txt", "Walkthrough.ipynb", ".gitignore", ".github/workflows/check.yml", "inspect_frame.py")]
    for package in ("blocks", "extras", "tests"):
        files.extend(sorted((ROOT / package).glob("*.py")))
    return {p.relative_to(ROOT).as_posix(): fingerprint(p.read_bytes())
            for p in files if p.is_file()}


def package(dest, sources):
    """Build in the run folder only. Never commit, push, upload or deploy anything."""
    with ZipFile(dest, "w", ZIP_DEFLATED) as bundle:
        for name, digest in sources.items():
            payload = (ROOT / name).read_bytes()
            if fingerprint(payload) != digest:
                raise RuntimeError(f"{name} changed during the run.")
            bundle.writestr(name, payload)
    with ZipFile(dest) as bundle:
        observed = {k: fingerprint(bundle.read(k)) for k in bundle.namelist()}
    if sources != observed:
        raise RuntimeError("Candidate files differ from checked sources.")


def run(ctx):
    ticks, hz = 4096, 20_000_000
    before = ticks / hz * 1_000  # milliseconds, mislabeled as microseconds in the mock issue
    after = tick_to_us(ticks, hz)
    if abs(after - 204.8) > 1e-9 or abs(before - 204.8) < 1e-9:
        raise AssertionError("Timestamp regression was not detected.")
    sources = manifest()
    revision = fingerprint(json.dumps(sources, sort_keys=True).encode())[:12]
    result = dict(case="TIME-01", wrong_label_us=before, corrected_us=after,
                  source_id=revision, replay=ctx.metrics[8]["replay"], review="pending")
    record = dict(issue="TIME-01 | Display 4096 ticks at 20 MHz in microseconds.",
                  acceptance="Expected 204.8 us within 1e-9 us.",
                  change="Scale seconds by 1e6 in tick_to_us().", seed=ctx.seed,
                  build=revision, source_sha256=sources, platform=platform.system(),
                  machine=platform.machine(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                  backend=ctx.metrics[6]["device"], integration=ctx.metrics[8])
    if record["backend"] == "cuda":
        import torch
        record["cuda"] = dict(torch=torch.__version__, runtime=torch.version.cuda,
                              device=torch.cuda.get_device_name(0))
    if ctx.level >= 2:
        # In-process test discovery would modify the exercise's global state.
        command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
        check = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        log = check.stdout + check.stderr
        (ctx.out / "checks.txt").write_text(log, encoding="utf-8")
        if check.returncode or "Ran 0 tests" in log:
            raise RuntimeError(f"Review {ctx.out / 'checks.txt'} before packaging.")
        result["automated_checks"] = "pass"
        record["test_log_sha256"] = fingerprint(log.encode())
    if ctx.level == 3:
        package(ctx.out / "candidate.zip", sources)
        result["verified_files"] = len(sources)
        record["archive_sha256"] = fingerprint((ctx.out / "candidate.zip").read_bytes())
        record["review_questions"] = [
            "Did the old label fail while the corrected label passed?",
            "Can the reviewer reproduce the timing fault and explain the denominator?",
            "Which inputs, clocks and hardware paths were actually exercised?",
        ]
        record["rollback_exercise"] = "Re-run the previously accepted source bundle and compare evidence."
    record["state"] = result
    record["human_review"] = "Pending. No merge, release or deployment performed."
    (ctx.out / "review.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return result
