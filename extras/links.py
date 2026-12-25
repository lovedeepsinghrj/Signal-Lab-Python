"""Block 02 supplement, guide p. 35. Hypothetical links and memory traffic.

Compare two independent workloads on each path. The first is one channel
from the analysis bank. The second sends a stored 512 KiB cube in 4 ms.
These are arithmetic budgets. Nothing here measures a device or a network.
"""
import csv
from math import isfinite

# Converter sample counts and interface clock cycles belong to different domains.
INPUT_HZ = 4_000_000  # Assumed Pluto USB complex samples/s, matching the bank; not measured
CHANNEL_HZ = INPUT_HZ // 4   # D = 4. Each of the eight outputs has this rate.
PAIR_BYTES = 4               # signed I16 followed by Q16
BUS_HZ = 125_000_000         # stream cycles/s
BUS_BYTES = 128 // 8         # four packed pairs per accepted beat
FRAME_BYTES = 256 * 128 * 4 * PAIR_BYTES  # fast time × chirps × receivers × pair
BUDGET_S = .004


def offset_samples(elapsed_s, relative_ppm, initial_skew_s=0):
    """Clock offset in equivalent channel samples, with a constant relative rate error.

    Positive means the source runs ahead of the reference. This compares times
    at the nominal channel rate. It does not equate sample ticks to bus cycles.
    """
    return CHANNEL_HZ * (initial_skew_s + elapsed_s * relative_ppm * 1e-6)


def compare(capacity_Bps, demand_Bps=CHANNEL_HZ * PAIR_BYTES, buffer_bytes=256 * 1024):
    """Constant fluid rates, initially empty buffer, no packet overhead or startup.

    At equal rates there is no spare capacity for a stall. An unbounded steady
    deficit eventually overflows every finite buffer. A blank fill time means
    the queue does not grow under the constant-rate assumption.
    """
    if not all(map(isfinite, (capacity_Bps, demand_Bps, buffer_bytes))):
        raise ValueError("Expected finite rates and buffer size")
    if capacity_Bps <= 0 or demand_Bps < 0 or buffer_bytes < 0:
        raise ValueError("Invalid capacity, demand or buffer")
    deficit = max(0, demand_Bps - capacity_Bps)
    seconds = FRAME_BYTES / capacity_Bps
    return dict(capacity_MB_s=capacity_Bps / 1e6, channel_MB_s=demand_Bps / 1e6,
                shortfall_MB_s=deficit / 1e6, buffered_bytes=buffer_bytes,
                fill_ms=1000 * buffer_bytes / deficit if deficit else None,
                sustains_channel=deficit == 0, cube_kib=FRAME_BYTES // 1024,
                cube_ms=1000 * seconds, cube_budget_ms=1000 * BUDGET_S,
                cube_fits=seconds <= BUDGET_S)


def memory_ledger(rate_Bps, copies=0):
    """Offered load with equal graph input/output size. Each copy adds a read and write.

    Device A stages the input in DDR, a graph reads and writes DDR via GMIO,
    and an export DMA reads the result. Device B writes the import to its own DDR
    and reads it once. A copy is an additional local CPU copy on A. Each payload
    transfer uses the corresponding device's NoC once in this example. NoC and
    DDR account for the same bytes at distinct boundaries. Never add their totals.
    Exclude caches, descriptors, headers, arbitration and transport limitations.
    """
    if not isfinite(rate_Bps) or rate_Bps < 0 or not isinstance(copies, int) or copies < 0:
        raise ValueError("Expected a nonnegative rate and whole copy count")
    legs = [("A", "Capture DMA", "write", 1), ("A", "GMIO into graph", "read", 1),
            ("A", "GMIO from graph", "write", 1), ("A", "Export DMA", "read", 1),
            ("A", "Local copy input", "read", copies), ("A", "Local copy output", "write", copies),
            ("B", "Import DMA", "write", 1), ("B", "Application", "read", 1)]
    return [dict(device=d, operation=op, ddr_direction=direction, passes=n,
                 ddr_Bps=n * rate_Bps, noc_payload_Bps=n * rate_Bps)
            for d, op, direction, n in legs]


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(ctx):
    peak = BUS_HZ * BUS_BYTES
    paths = [("PLIO 128 bits at 125 MHz", peak, 1.0),
             ("PLIO 128 bits at 125 MHz", peak, .9),
             ("Ideal 1 Gb/s", 1e9 / 8, 1.0), ("Ideal 10 Gb/s", 10e9 / 8, 1.0)]
    rows = [dict(path=name, utilization=u, **compare(rate * u)) for name, rate, u in paths]
    write_rows(ctx.out / "links.csv", rows)
    demand = CHANNEL_HZ * PAIR_BYTES
    ledger = memory_ledger(demand, copies=1)
    write_rows(ctx.out / "memory.csv", ledger)
    return dict(channel_GB_s=demand / 1e9, plio_90pct_GB_s=rows[1]["capacity_MB_s"] / 1000,
                plio_256KiB_fill_ms=rows[1]["fill_ms"],
                drift_10ppm_1ms_samples=offset_samples(.001, 10),
                device_A_DDR_with_copy_GB_s=sum(x["ddr_Bps"] for x in ledger if x["device"] == "A") / 1e9,
                device_B_DDR_GB_s=sum(x["ddr_Bps"] for x in ledger if x["device"] == "B") / 1e9,
                cube_min_Gbps=8 * FRAME_BYTES / BUDGET_S / 1e9,
                cube_1Gbps_ms=rows[2]["cube_ms"], cube_10Gbps_ms=rows[3]["cube_ms"])
