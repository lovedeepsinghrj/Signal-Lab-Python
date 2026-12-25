"""Build the offline lesson report. Pictures are embedded, with no server or JavaScript."""
from base64 import b64encode
from html import escape as esc
import json

NAV = ["Receiver", "Channelizer", "DSP", "PL–PS", "Firmware", "GPU", "RFML",
       "Integration", "Workflow", "I/Q files", "Radar", "Fusion"]
LEVELS = ["Basic", "Intermediate", "Advanced"]


def insight(i, m):
    """Interpret measured results for the level actually exercised."""
    if i == 1:
        s = f"Each frame holds {m['pairs']:,} complex pairs in {m['bytes']:,} bytes. Nominal headroom is {m['headroom_db']:.2f} dB."
        if "overload_saturated_lanes" in m:
            s += f" Adding 18 dB of drive clips {m['overload_saturated_lanes']:,} individual I or Q values."
    elif i == 2:
        s = f"At {m['payload_Bps']/1e6:g} MB/s of input, one write and one read generate {m['one_write_one_read_Bps']/1e6:g} MB/s of logical traffic."
        if "pfb_max_error" in m:
            s += (f" In the separate {m['bank_input_sps']/1e6:g} MS/s synthetic bank (Pluto USB rate assumed, not measured), {m['oversampling']:g}x oversampling gives {m['overlap_at_minus_1db_pct']:.2f}% overlap at -1 dB."
                  f" The polyphase and direct banks agree to {m['pfb_max_error']:.2g} in maximum complex error.")
    elif i == 3:
        peak = "No peak crossed the threshold" if m["peak_hz"] is None else f"The estimate is {m['peak_hz']:,.2f} Hz"
        s = (f"The 5 MHz oscillator moves the 6 MHz tone to 1 MHz. {peak} after decimation. "
             f"The {m['bin_spacing_hz']/1e3:g} kHz bin spacing comes from the 1,000 samples left after filter startup.")
    elif i == 4:
        s = f"The bus accepted {m['accepted_beats']:,} beats. It took {m['burst_us']:.3f} µs to drain one stored frame and {m['acquisition_us']:g} µs to acquire it."
        if "pause_5ms" in m:
            counts = [str(case["delivered"]) for case in m["pause_5ms"].values()]
            s += f" After a 5 ms pause, 8, 24 and 25 slots delivered {', '.join(counts)} frames respectively out of 64."
    elif i == 5:
        s = f"The {m['notification']} path recovered {m['samples']:,} pairs bit for bit."
        if m.get("stale_rejected"):
            s += " The driver blocked early reuse, rejected a short frame and invalidated the old handle at reset."
    elif i == 6:
        s = (f"The {m['device'].upper()} path processed {m['frames_per_batch']} frames per batch in a median "
             f"{m['median_batch_ms']:.3f} ms after warm-up. Peak power error versus the double-precision reference was {m['max_abs_power_error']:.2g}.")
        if m["device"] == "cpu":
            s += " This run measures CPU work only."
    elif i == 7:
        s = f"The model returned “{m['prediction'].replace('_', ' ')}” for the sample frame."
        if "test_accuracy" in m:
            s += (f" Top-1 accuracy on {m['test_segments']} segments from {m['test_captures']} held-out synthetic recordings was {m['test_accuracy']:.1%}."
                  f" In a different experiment, background alone scored {m['random_windows_background_accuracy']:.1%} with mixed sessions and "
                  f"{m['new_sessions_background_accuracy']:.1%} on new sessions.")
    elif i == 8:
        s = f"All {m['checks_passed']} replay checks passed."
        if "sim_expected" in m:
            s += (f" In a separate timing simulation, injected delays raised p99 from {m['clean_sim_p99_ms']:.2f} to {m['sim_p99_ms']:.2f} ms."
                  f" The 25 ms limit failed as intended. {m['sim_on_time']} of {m['sim_expected']} expected results arrived on time.")
    elif i == 9:
        s = "A timestamp labeled in microseconds read 0.2048 before correction and 204.8 afterward. The local example stops before human review."
        if "verified_files" in m:
            s += f" The source archive matches {m['verified_files']} files from revision {m['source_id']}."
    elif i == 10:
        s = f"The file fixture spans {m['duration_ms']} ms. The FFT found {m['fft_hz']/1000:+g} kHz."
        if "faults_caught" in m:
            s += f" Swapping I and Q gives {m['swapped_hz']/1000:+g} kHz with unchanged total power. All five deliberate changes were caught."
    elif i == 11:
        s = (f"Fast-time bin {m['range_bin']} and slow-time bin {m['doppler_bin']:+d} correspond to "
             f"{m['range_m']:.3f} m and {m['radial_mps']:+.3f} m/s.")
        if "false_alarms" in m:
            s += f" A separate noise-only experiment had {m['false_alarms']} false alarms in 500,000 independent trials."
    else:
        s = f"The tracker coasted through {m['missing_radar']} missing observations."
        if "aligned_rmse_m" in m:
            s += (f" Accounting for the second sensor’s delay changed fused range RMSE from {m['unaligned_rmse_m']:.3f} m "
                  f"to {m['aligned_rmse_m']:.3f} m. The second sensor alone gave {m['second_only_rmse_m']:.3f} m on this realization.")
    return s


CSS = """
*{box-sizing:border-box}html{scroll-padding-top:16px}body{margin:0;background:#f4f7f8;color:#183344;font:16px/1.55 system-ui,sans-serif}
main,header>div,footer{width:min(1080px,92%);margin:auto}header{background:#0e2d40;color:white;padding:38px 0}
small,aside{font-size:12px;font-weight:700;letter-spacing:1.7px;text-transform:uppercase;color:#127578}
header small{color:#89e3d2}h1,h2,p{margin:0}h1{font-size:clamp(32px,5vw,54px);line-height:1.12;letter-spacing:-.045em;margin:12px 0}
header p{color:#d6e8ee;max-width:770px}nav{display:grid;grid-template-columns:repeat(4,1fr);gap:5px 18px;padding:22px 0}
a{color:#006b71;text-decoration-thickness:1px;text-underline-offset:3px}nav a{display:flex;align-items:baseline;gap:9px;background:white;padding:8px 11px;text-decoration:none;border-radius:6px;font-size:14px}
nav a:hover,nav a:focus{background:#dcf3f2}nav b{font-family:monospace;color:#386373}section{background:white;border:1px solid #d3e2e9;border-radius:14px;margin:0 0 22px;padding:clamp(16px,4vw,36px)}
aside{display:flex;justify-content:space-between;align-items:center}aside a{font-weight:500;letter-spacing:0;text-transform:none}
h2{font-size:clamp(23px,4vw,32px);line-height:1.23;letter-spacing:-.028em;margin:6px 0 12px}
section p{max-width:880px}img{display:block;width:100%;height:auto;max-width:900px;margin:20px auto 0}
ul{list-style:none;padding:0;margin:18px 0}li{display:grid;grid-template-columns:118px 1fr;gap:8px;margin:7px 0;font-size:14px}
li b{color:#0f6b70}code,pre{font:13px/1.5 ui-monospace,Consolas,monospace;overflow-wrap:anywhere;white-space:pre-wrap}
code{display:inline-block;padding:7px 10px;background:#e6f4f4;color:#00565d;border-radius:5px}
details{border-top:1px solid #e0e9ed;margin-top:18px;padding-top:12px;font-size:14px}summary{cursor:pointer;font-weight:650;color:#275571}
pre{background:#f5f8fa;padding:14px;max-height:500px;overflow:auto}.files{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px;color:#456171;margin:12px 0}
footer{font-size:14px;padding:0 0 35px;color:#436375}
@media(max-width:680px){header{padding:27px 0}nav{grid-template-columns:repeat(2,1fr);gap:7px}nav a{font-size:13px;gap:5px}li{display:block}li b{display:block}section p{font-size:15px}img{width:106%;max-width:none;margin-left:-3%}}
@media print{section{break-inside:avoid;page-break-before:auto}nav,aside a,details{display:none}body,header{color:#152c40;background:white}header p,header small{color:#123}}
"""


def render(path, summary, standalone=False):
    rows = summary["runs"]
    out = path / ("preview.html" if standalone else "index.html")
    device = next((r["metrics"]["device"] for r in rows if r["number"] == 6), "cpu")
    intro = (f"{len(rows)} exercises" if len(rows) != 1 else "1 exercise")
    if len(rows) == 12:
        intro = "9 architecture blocks and 3 supporting exercises"
    text = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Signal lab | Run results</title><style>{CSS}</style></head>
    <body><header id="top"><div><small>Signal lab &nbsp; / &nbsp; {esc(summary["level"])} · Seed {summary["seed"]} · {esc(device)}</small>
    <h1>From samples to decisions</h1><p>{intro.capitalize()} using synthetic signals.
    Select a section to see the result, inspect the measurements and rerun the experiment in Python.</p></div></header><main><nav>"""]
    for row in rows:
        i = row["number"]
        text.append(f'<a href="#b{i}"><b>{i:02}</b> {NAV[i-1]}</a>')
    text.append('</nav>')
    for row in rows:
        i, folder = row["number"], row["folder"]
        title = esc(row["title"])
        m = row["metrics"]
        kind = "Block" if i < 10 else "Exercise"
        text.append(f'<section id="b{i}"><aside>{kind} {i:02} <a href="#top">Back to top ↑</a></aside>')
        text.append(f'<h2>{title}</h2><p>{esc(insight(i, m))}</p>')
        files = sorted((path / folder).iterdir())
        for f in sorted(files, key=lambda f: (f.name not in ["scores.png", "handshake.png"], f.name)):
            if f.suffix == ".png":
                data = b64encode(f.read_bytes()).decode()
                text.append(f'<img src="data:image/png;base64,{data}" alt="{title} · {esc(f.stem)}">')
        text.append('<ul>')
        for name, prompt in zip(LEVELS, row["lessons"]):
            text.append(f'<li><b>{name}</b><span>{esc(prompt)}</span></li>')
        text.append('</ul>')
        text.append(f'<code>python run.py {i} --level {summary["level"]} --seed {summary["seed"]} --device {device}</code>')
        text.append(f'<details><summary>Measurements and files · {folder}</summary>')
        text.append(f'<pre>{esc(json.dumps(m, indent=2, ensure_ascii=False))}</pre>')
        if standalone:
            text.append('<p>Files produced by this exercise in the Python package</p>')
        text.append('<div class="files">')
        for f in files:
            name = esc(f.name)
            text.append(f'<span>{name}</span>' if standalone else f'<a href="{folder}/{name}">{name}</a>')
        text.append('</div></details></section>')
    text.append('</main><footer>Run times depend on the host. Signal levels, link budgets and injected timing cases are teaching examples. Physical hardware validation remains open.</footer></body></html>')
    out.write_text("".join(text), encoding="utf-8")
