# Signal lab

A runnable Python companion to the nine pages of Systems Architecture (5) and the RF to Perception study guide. Start with one synthetic frame. Follow its bytes through a simulated capture and compare a frequency estimate with a learned decision.

**To see a complete run**, follow the First run instructions below. The plots are embedded. Expand the measurements under each experiment to open its data. Fresh runs make their own reports.

## First run

Extract the ZIP. Open a terminal in the folder containing `run.py`. Use CPython 3.12 for the tested versions. Only NumPy, SciPy and Matplotlib are needed for the CPU exercises.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-tested.txt
.\.venv\Scripts\python.exe run.py --open
```

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --open
```

If you already have a suitable Python environment, install the three packages with `python -m pip install -r requirements.txt`. The tested file pins the direct dependencies used for the example run. The flexible file lets pip resolve versions for other hosts. No separate MATLAB, FPGA, GPU or radio setup is needed.

## Run exactly what you want

Use the Python executable from the environment you created. In Windows PowerShell the equivalent of `python` below is `.\.venv\Scripts\python.exe` if the environment is inactive.

| Goal | Command |
| --- | --- |
| See dependencies | `python run.py --list` |
| Start with the receiver | `python run.py 1 --level basic --open` |
| Inspect the DSP and the data handoff | `python run.py 3 5 --level intermediate --open` |
| Run a source file directly | `python blocks/b04_transport.py --level advanced --open` |
| Run the nine architecture blocks | `python run.py core` |
| Run all 12 with a different noise realization | `python run.py all --seed 17 --out runs/trial17` |
| Run the radar and fusion exercises | `python run.py 12 --open` |
| Run CPU checks without figures | `python run.py --no-plots` |
| Inspect an existing I/Q file and its JSON sidecar | `python inspect_frame.py runs/trial17/b01_rf/capture.iq16` |
| Run the test suite | `python -m unittest discover -s tests -v` |

The default is advanced, seed 42, CPU, all 12. Each level includes the previous levels. The runner rebuilds the prerequisites once. It keeps existing evidence by appending a numeric suffix to a used output directory. Read the printed report path. The `complete` flag in `summary.json` turns true only after all selected exercises and the report finish.

**For step-through learning**, open `Walkthrough.ipynb` in VS Code or Jupyter with the project folder as the working directory and the same Python environment selected. The notebook is optional. Its first cell runs the models without plots. Later cells let you vary one assumption at a time. You can also put a breakpoint in a block's `run(ctx)` function and launch `run.py` from your IDE.

### Optional GPU run

If CUDA-enabled PyTorch is already working on the desktop or Jetson, run `python run.py 6 --device cuda --open`. This runs FFT and power on the GPU. `--device auto` selects CUDA if PyTorch reports it available, otherwise CPU. Explicit `cuda` fails clearly if unavailable. The RFML example is a separate NumPy classifier and remains on the CPU. Compare the chosen backend, the batch size and the end-to-end median before interpreting a timing difference. The CPU timing contains sequential chunks.

### Reading the results

Start with `GUIDE.md` for a page-by-page map and checks. The simulated timing failure in block 08 is deliberate. Injected queue delays should exceed the 25 ms exercise deadline while the clean timing case passes. Block 09 runs local checks and creates review evidence. It never publishes or deploys anything. If the CUDA test is skipped, the CPU suite can still pass.

All input signals, motion, transport, hardware roles and fault cases are educational models. There are no vendor IP models, board configuration files, physical measurements, live radio operations, Linux kernel drivers or deployed inference engines. The DAC exercise has its own source and ends at a virtual load. No connection between physical devices is assumed. Timings in block 06 are measurements of the host that executed that run. Timing in block 08 is simulated independently.
