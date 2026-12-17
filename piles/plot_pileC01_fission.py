"""Build a standalone C01 comparison chart from the OpenMC ranking CSVs."""

import csv
from html import escape
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGURE = ROOT / "figures" / "c01_u238_fission.html"
COLORS = ("#2259b5", "#008375", "#c34e12", "#8442ad")


def read_series(directory):
    series = {}
    for path in sorted(directory.glob("c01_*_ranking.csv")):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["du_code"], row["excalibur_mode"]
                gap = float(row["standoff_cm"])
                point = float(row["u238_fissions_per_s"]), float(row["u238_fissions_per_s_std_error"])
                if not all(math.isfinite(n) and n >= 0 for n in (gap, *point)):
                    raise ValueError(f"Invalid data in {path} at {gap} cm")
                points = series.setdefault(key, {})
                if points.setdefault(gap, point) != point:
                    raise ValueError(f"Conflicting results for {key} at {gap} cm in {path}")
    if not series:
        raise ValueError(f"No C01 ranking data in {directory}")
    return dict(sorted(series.items()))


def chart(series):
    gaps = sorted({g for points in series.values() for g in points})
    peak = max(rate + error for points in series.values() for rate, error in points.values())
    scale = 10 ** math.floor(math.log10((peak or 1) / 7))
    step = next(n * scale for n in (1, 2, 2.5, 5, 10) if n * scale >= peak / 7)
    ticks = max(1, math.ceil(peak / step))
    left, right, top, bottom = 114, 1040, 26, 488

    def x(gap):
        return left + gap / (gaps[-1] or 1) * (right - left)

    def y(rate):
        return bottom - rate / (ticks * step) * (bottom - top)

    svg, legend = [], []
    for i in range(ticks + 1):
        v = i * step
        svg.append(f'<path class="grid" d="M{left} {y(v)}H{right}"/>'
                   f'<text x="{left-14}" y="{y(v)+5}" text-anchor="end">{v:,g}</text>')
    for gap in gaps:
        svg.append(f'<text x="{x(gap)}" y="515" text-anchor="middle">{gap:g}</text>')
    svg.append(f'<path d="M{left} {top}V{bottom}H{right}" stroke="#8798a7" fill="none"/>')
    for i, ((layout, mode), points) in enumerate(series.items()):
        color = COLORS[i % len(COLORS)]
        label = escape(f"{layout} × {mode}")
        dashed = mode == "coll2"
        style = "dashed" if dashed else "solid"
        legend.append(f'<button aria-pressed="true" data-series="line{i}" style="--ink:{color};'
                      f'--style:{style}">{label}</button>')
        coords = " ".join(f"{x(g):.2f},{y(rate):.2f}" for g, (rate, _) in sorted(points.items()))
        dash = 'stroke-dasharray="9 5"' if dashed else ""
        svg.append(f'<g id="line{i}" stroke="{color}" fill="white">'
                   f'<polyline points="{coords}" fill="none" stroke-width="3" {dash}/>')
        for gap, (rate, error) in sorted(points.items()):
            svg.append(f'<circle cx="{x(gap):.2f}" cy="{y(rate):.2f}" r="4" stroke-width="2.5"/>')
            cx, upper, lower = x(gap), y(rate + error), y(rate - error)
            svg.append(f'<path class="error-bar" d="M{cx:.2f} {upper:.2f}V{lower:.2f} '
                       f'M{cx-3:.2f} {upper:.2f}h6 M{cx-3:.2f} {lower:.2f}h6"/>')
        svg.append('</g>')

    for i, gap in enumerate(gaps):
        start = (x(gap) + x(gaps[i-1])) / 2 if i else left - 10
        end = (x(gap) + x(gaps[i+1])) / 2 if i+1 < len(gaps) else right + 10
        rows = []
        for j, ((layout, mode), points) in enumerate(series.items()):
            if gap in points:
                rate, error = points[gap]
                rows.append(f'{layout} × {mode}   {rate:,.1f} ± {error:,.1f}')
        detail = escape("\n".join([f"{gap:g} cm  ·  fissions/s ± 1 SE", *rows]))
        svg.append(f'<g class="probe" tabindex="0" aria-label="{detail}">'
                   f'<path d="M{x(gap)} {top}V{bottom}"/>'
                   f'<rect x="{start}" y="{top}" width="{end-start}" height="{bottom-top}" '
                   f'fill="transparent"/></g>')
    return PAGE.replace("<!--legend-->", "".join(legend)).replace("<!--plot-->", "\n".join(svg))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pile C01 | U-238 fission rate by standoff</title>
<style>
* {box-sizing:border-box}
body {margin:0;background:#f3f6f8;color:#182f43;font:15px system-ui,sans-serif}
main {max-width:1180px;margin:4vh auto;padding:0 3vw}
header {color:#45637b;font-weight:700;letter-spacing:.14em;font-size:13px}
h1 {font-size:clamp(23px,3vw,34px);letter-spacing:-.035em;margin:8px 0 22px}
figure {margin:0;background:white;border:1px solid #dae3ea;border-radius:12px;padding:18px}
nav {display:flex;flex-wrap:wrap;justify-content:center;gap:6px 18px}
button {background:white;color:inherit;border:1px solid #d9e1e8;border-radius:6px;
 padding:7px 12px;font:600 14px system-ui;cursor:pointer}
button:before {display:inline-block;content:"";width:28px;border-top:3px var(--style) var(--ink);
 margin:0 9px 4px 0}
button[aria-pressed=false] {opacity:.45;text-decoration:line-through}
nav label {display:flex;align-items:center;gap:5px;cursor:pointer;font-size:14px}
nav input {accent-color:#2259b5}
.error-bar {display:none;stroke:#142b40;stroke-width:1.2;fill:none}
figure:has(#errors:checked) .error-bar {display:inline}
figure:has(#errors:checked) circle {r:5px;stroke-width:1.5}
.scroll {overflow-x:auto}
svg {display:block;width:100%;min-width:740px;font-size:15px;fill:#445d72}
.grid {stroke:#dfe7ee}
.axis {font-weight:600;fill:#182f43;font-size:17px;text-anchor:middle}
.probe {cursor:crosshair;outline:none}
.probe:hover path,.probe:focus path {stroke:#72889a;stroke-dasharray:4 4}
figcaption {text-align:center;color:#516b7f;font-size:13px;margin-top:8px}
output {position:fixed;pointer-events:none;white-space:pre;background:#132f44;color:white;
 padding:12px 16px;border-radius:7px;font:13px/1.8 monospace;box-shadow:0 4px 14px #10263626}
</style>
<main><header>PILE C01 &nbsp; / &nbsp; EXCALIBUR</header>
<h1>U-238 fission rate by standoff</h1>
<figure><nav aria-label="Plot controls"><!--legend-->
<label><input type="checkbox" id="errors">Show error bars (±1 SE)</label></nav>
<div class="scroll"><svg viewBox="0 0 1080 566" aria-label="Fissions per second versus standoff in centimeters">
<text class="axis" transform="translate(24 257) rotate(-90)">U-238 fission rate (fissions/s)</text>
<text class="axis" x="577" y="552">Standoff (cm)</text>
<!--plot-->
</svg></div>
<figcaption>Click a legend entry to toggle a line. Hover or tab across the plot to compare all rates ± 1 standard error.</figcaption>
</figure><output hidden></output></main>
<script>
const tip = document.querySelector('output');
for (const button of document.querySelectorAll('button')) {
  button.onclick = () => {
    const hide = button.getAttribute('aria-pressed') === 'true';
    button.setAttribute('aria-pressed', String(!hide));
    document.getElementById(button.dataset.series).style.display = hide ? 'none' : '';
  };
}
for (const probe of document.querySelectorAll('.probe')) {
  function show(event) {
    const box = probe.getBoundingClientRect();
    const x = event.clientX ?? box.x + box.width/2;
    const y = event.clientY ?? box.y + box.height/2;
    tip.textContent = probe.getAttribute('aria-label');
    tip.hidden = false;
    tip.style.left = Math.max(4, x + tip.offsetWidth + 20 < innerWidth ? x + 14 : x - tip.offsetWidth - 14) + 'px';
    tip.style.top = Math.max(4, Math.min(y - 30, innerHeight - tip.offsetHeight - 8)) + 'px';
  }
  probe.onpointerenter = probe.onpointermove = probe.onfocus = show;
  probe.onpointerleave = probe.onblur = () => tip.hidden = true;
}
</script></html>
"""

if __name__ == "__main__":
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE.write_text(chart(read_series(ROOT / "outputs" / "c01")), encoding="utf-8")
    print(FIGURE)
