# Signal lab field notes

Run one section and predict one result before inspecting its plot. The first nine numbers match the page numbers in Systems Architecture (5). Exercises 10–12 extend the file, radar and perception work in RF to Perception.

## Learning map

| Page and Python module | Basic | Intermediate | Advanced |
| --- | --- | --- | --- |
| 01 · `blocks/b01_rf.py` | Model a protected input, preselector, LNA, attenuation, driver, sampling and signed ADC codes | Compare direct sampling with conversion from 22 MHz using a 16 MHz LO | Separate clipping, jitter-only SNR and the Friis noise budget |
| 02 · `blocks/b02_channelizer.py` | Compare a streaming sum and vector groups, then count memory traffic | Send an independent tone through interpolation, DUC, DAC and reconstruction | Check an eight-channel PFB, phase correction, Q1.15 arithmetic, NoC/DDR traffic and link margins |
| 03 · `blocks/b03_dsp.py` | Mix, low-pass, decimate, window, FFT and estimate a peak | Correct the timestamp for FIR delay and record the analysis interval | Test irregular chunks, alias rejection, noise, bias and synthetic marker descriptions |
| 04 · `blocks/b04_transport.py` | Pack I16/Q16 and reconstruct an AXI-Stream packet | Hold the payload and TLAST stable during backpressure | Compare FIFO sizes with a non-pausable source and whole-frame loss |
| 05 · `blocks/b05_firmware.py` | Configure, submit, poll, read and release a simulated DMA buffer | Check completion status, length, visibility and reader ownership after an IRQ | Trigger blocked reuse, a short transfer, stale handles and recovery |
| 06 · `blocks/b06_gpu.py` | Check a single-precision spectrum against double precision | Time input staging, FFT, power and return copy | Compare one and two chunks at fixed batch size. CUDA uses separate streams and events |
| 07 · `blocks/b07_rfml.py` | Train a three-class spectral model, reload it and classify the host frame | Select temperature and the abstention rule using validation data | Score held-out captures, measure coverage, check expiration and demonstrate session leakage |
| 08 · `blocks/b08_integration.py` | Compare transport, clocks, spectral estimates and prediction metadata against the exercise contract | Locate sample 173 and inject a lane swap | Correlate observations, preserve rejects and evaluate the clean and faulty timing cases |
| 09 · `blocks/b09_workflow.py` | Reproduce a factor-of-1,000 timestamp error | Run automated tests and record the exact source snapshot | Verify a local candidate archive and prepare a human review record |
| 10 · `extras/e10_iq.py` | Write and decode an independent tone fixture | Compare FFT and sample-to-sample phase estimators | Inject five format, scale and rate faults |
| 11 · `extras/e11_radar.py` | Recover range and signed radial velocity | Estimate angle, introduce phase bias and check a separate matched-filter delay | Evaluate CA-CFAR on one cut and simulate independent noise trials |
| 12 · `extras/e12_fusion.py` | Coast through missed frames with an alpha–beta filter | Check the Kalman prediction, Joseph covariance update and uncertainty | Compare two sensors, compensate time offset, exclude expired data and rotate covariance |

## Follow one frame

The runner passes named arrays through `ctx.data`. The main branches share the same source. The individual DSP and host views serve different questions.

| Handoff | Object | Interpretation |
| --- | --- | --- |
| 01 to 02, 03 and 04 | `iq` | 4,096 complex64 samples at 20 MS/s. Each I and Q lane is a signed 14-bit code left-aligned in a 16-bit word, divided by 32,768. |
| 03 to 08 | `baseband` | 1,024 complex values at 5 MS/s. The separate steady-state estimator skips 24 samples and uses a 1,000-point FFT. |
| 04 to 05 | `stream_frame` | All 16,384 original bytes in I then Q order, little-endian. Each accepted 128-bit beat carries four pairs. |
| 05 to 06 | `host_iq` | Independent copy of the raw frame after release. The host still sees the +6 MHz tone. |
| 06 to 07 | `gpu_power` | 4,096 unshifted, two-sided power bins. The name stays the same on CPU. A symmetric Hann window is divided by its coherent sum. |
| 07 to 08 | `rfml_result` | Frame ID, feature schema, model version, label or abstention, scores, threshold and expiry. |
| 08 to 09 | `ctx.metrics[8]` | Replay checks and, at advanced level, independent timing results. |

### Your first 20 minutes

1. Run `python run.py 8 --open`. Open the block 01 result and find the 6 MHz tone. Inspect `capture.json` to identify the scale and clock.
2. Look in `b08_integration/evidence.json` for the sample trace. Index 173 occurs at 8.65 µs and byte offset 692, in beat 43, pair 1. Those indices start at zero. In `b04_transport/axi.csv`, count accepted beats rather than clock rows. At the end of the file the last beat is held for two stalled edges.
3. Compare the host and baseband results. A negative 5 MHz mixing oscillator moves the tone from +6 to +1 MHz. The 63-tap symmetric FIR delays it by 31 input samples, or 7.75 output periods. A 1,024-point independent check places the nearest bin at 1,000,976.5625 Hz. The steady-state 1,000-point grid places it at exactly 1 MHz before interpolation.
4. In `b05_firmware/lifecycle.csv`, locate the operation where the application releases its handle but the logger still holds a reader lease. Find the next successful reuse of that slot.
5. Compare the record in `b07_rfml/prediction.json` with `evaluation.json`. One describes an unlabeled example from the receiver. The other measures performance on held-out synthetic recordings.

### Working in Python

From the project directory, first run python run.py all --out runs/example. Use the printed output directory below if a suffix was added.

```python
from pathlib import Path
import numpy as np

root = Path("runs/example")
host = np.load(root / "b05_firmware" / "host_iq.npy", allow_pickle=False)
with np.load(root / "b01_rf" / "front_end.npz", allow_pickle=False) as front:
    print(front.files)
    np.testing.assert_array_equal(front["iq"], host)
    print("Sample 173", front["words"][173], host[173])

with np.load(root / "b02_channelizer" / "channelizer.npz", allow_pickle=False) as bank:
    print("Time steps and channels", bank["pfb"].shape)
    print("Complex error", abs(bank["pfb"] - bank["direct"]).max())
```

The Python array `cube[chirp, receiver, sample]` uses zero-based indices. MATLAB's corresponding first entry is `cube(1,1,1)`. NumPy's default C-order layout makes the final axis contiguous. The radar code explicitly transforms axis 2 for range and axis 0 for Doppler.

## What changes between experiments

**Receiver and conversion.** Block 01 approximates the analog path on an 80 MS/s time grid. It keeps phase and amplitude in full-scale units. Friis gain and noise figures are a separate budget calculation. The simulated limiter and amplifier do not establish measured input sensitivity or analog performance.

**Channel bank.** Block 02 generates independent synthetic wideband samples at an assumed Pluto USB rate of 4 MS/s; this is not a hardware capture or throughput measurement. Eight analysis channels have 0.5 MHz center spacing. Decimation by four gives 1 MS/s per output and 2x oversampling. A 256-tap prototype gives 32 real coefficients per phase. For this prototype, the -1 dB useful width is about 0.58545 MHz and the shared fraction is about 14.6%. Compare the complex phase on odd channels with `uncorrected` in `channelizer.npz`. The fixed-point FIR exercise separately studies real products, rounding, saturation and wrap. 

**Data movement.** `extras/links.py` writes the per-device memory ledger and the hypothetical link comparison. Block 04 separates a stored packet burst from a continuously offered stream. The 5 ms stall starts with an empty queue at frame 4. A 24-slot buffer holds 393,216 bytes, below the 400,000 bytes offered during the pause. With 25 slots the peak reaches 400,016 bytes because arrival precedes service at the next edge. Real margins also depend on prior occupancy, service variation and framing.

**Model evaluation.** Block 07 splits captures before segmentation. Only training captures determine feature centering, scaling and the fitted weights. Validation selects temperature and an acceptance threshold with at least 80% validation coverage. Examine `validation_policy.csv` to see why a threshold of zero can win. The advanced run uses 36 held-out recordings and three windows per recording. Those 108 windows are correlated within recordings. Accuracy describes the synthetic generator. The independent leakage exercise deliberately creates recognizable session backgrounds.

**Integration.** Block 08 times a second, simulated 20 Hz sequence. The clean baseline and injected case share identical jitter draws. Each expected ID counts once in the 400-frame denominator. Missing observations, invalid records, both copies of a duplicate and inconsistent clocks stay out of percentiles. Valid late rows remain in them. Expect 393 matched results, 13 late and 380 on time. The 25 ms threshold is a teaching choice. The faulted case is supposed to fail this deadline. A small or invalid sample cannot establish a timing result.

**Review.** Compare `review.json`, `checks.txt` and the archive in block 09. A local build ID is derived from source contents. The GitHub Actions example in `.github/workflows/check.yml` is optional. This project makes no Git commits and performs no remote operations when run. If you change code, rerun the tests, inspect the differences and record which evidence would cause you to revert the change.

**File replay.** Block 10 uses its own +250 kHz tone at 2 MS/s. It spans 2.048 ms. The receiver frame has the same byte count and spans 204.8 µs. Inspecting the two-tone receiver with the file reader illustrates how a single-tone phase estimate can be biased.

**Radar and fusion.** Block 11 uses a separate single-transmitter, 128 × 4 × 256 synthetic cube. Its separable model ignores fast-time Doppler coupling, range migration and nonideal calibration. The CA-CFAR noise trials use independent exponential powers. The detected range cut was chosen for illustration and does not estimate field false alarms. Block 12 uses the first range and velocity to generate a new 1D trajectory with independent sensor noises. It evaluates the second sensor alone and both fusion assumptions on identical times. Compare all the errors even if one sensor alone wins. The 2D yaw exercise is a separate geometry check.

## Change one thing at a time

| Experiment | Where to look | Expected observation |
| --- | --- | --- |
| Increase drive from 0 to 18 dB | `b01_rf.receiver` | Clipping appears when the available headroom is consumed. |
| Increase the prototype cutoff | `b02_channelizer.boundary` | Width and overlap change while the sampling ratio stays fixed. |
| Reset the FIR at an irregular boundary | `b03_dsp.Downconverter` | Startup repeats and decimation phase may change the output count. |
| Change slot count from 24 to 25 | `b04_transport.simulate_fifo` | The dropped ID disappears under the specified pause. |
| Hold the logger lease | `b05_firmware.Driver` | Publication and final buffer reuse are separate operations. |
| Vary chunks at fixed batch size | `b06_gpu.benchmark` | Measure elapsed time on your host. Two streams need not overlap. |
| Mix windows from one session across splits | `extras.leakage.compare` | Spurious background features can appear predictive. |
| Change the assumed measurement lag | `e12_fusion.kalman` | Incorrect timing introduces a systematic position error. |

The notebook contains editable experiments for every row of the learning map. For a clean experiment, preserve the seed, change one input, write to a new directory and compare both the arrays and the metrics.
