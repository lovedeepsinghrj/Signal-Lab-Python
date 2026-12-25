"""Inspect a local .iq16 and same-stem .json produced by lessons 1 or 10."""
import argparse
import json
from pathlib import Path

from extras.e10_iq import unpack, fft_peak, phase_rate


def inspect(file):
    payload = file.read_bytes()
    info = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
    samples = unpack(payload, info)
    rate = info["sample_rate_hz"]
    print(f"{len(samples):,} pairs at {rate:,} samples/s | {len(samples)/rate*1e6:.3f} us")
    print(f"First pair in FS units: {samples[0]}")
    print(f"Strongest FFT bin: {fft_peak(samples, rate):+.3f} Hz")
    try:
        print(f"Phase estimate: {phase_rate(payload, rate):+.3f} Hz")
    except ValueError:
        print("Phase estimate unavailable.")
    print("Multiple tones can bias the phase estimate. The FFT is limited to its bin grid.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    inspect(parser.parse_args().file)
