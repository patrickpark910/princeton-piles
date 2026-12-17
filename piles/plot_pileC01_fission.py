"""Build a standalone C01 comparison from ranking and front-face spectrum CSVs."""

import csv
from html import escape
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGURE = ROOT / "figures" / "c01_u238_fission.html"
COLORS = ("#2259b5", "#008375", "#c34e12", "#8442ad")


def read_series(directory):
    series, medians, spectra = {}, {}, {}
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
                case = directory / row["case"]
                path_csv = case / "front_face_spectrum.csv"
                if not path_csv.exists():
                    continue
                source = json.loads((case / "inputs.json").read_text())["source_neutrons_per_s"]
                with path_csv.open(newline="") as f:
                    bins = [(float(r["energy_low_eV"]), float(r["energy_high_eV"]),
                             float(r["incident_current_n_per_s"]) * (5e8 / source))
                            for r in csv.DictReader(f)]
                medians.setdefault(key, {})[gap] = (median_energy(bins) / 1e6, 0)
                if gap == 2:
                    spectra[key] = bins
    if not series:
        raise ValueError(f"No C01 ranking data in {directory}")
    return tuple(dict(sorted(group.items())) for group in (series, medians, spectra))


def median_energy(bins):
    """Estimate the 50th percentile of crossings, uniform in log E within each bin."""
    remaining = math.fsum(weight for _, _, weight in bins) / 2
    if remaining <= 0:
        raise ValueError("Cannot estimate median energy without incident current")
    for low, high, weight in bins:
        if weight > 0 and remaining <= weight:
            return low * (high / low) ** (remaining / weight)
        remaining -= weight
    raise ValueError("Invalid incident current distribution")


def legend_button(key, index, panel):
    layout, mode = key
    label = escape(f"{layout} × {mode}")
    style = "dashed" if mode == "coll2" else "solid"
    return (f'<button aria-pressed="true" data-series="{panel}{index}" '
            f'style="--ink:{COLORS[index % len(COLORS)]};--style:{style}">{label}</button>')


def panel_html(title, xlabel, ylabel, legend, svg, caption):
    return f"""<h2>{title}</h2>
<figure><nav aria-label="Plot controls">{''.join(legend)}</nav>
<div class="scroll"><svg viewBox="0 0 1080 566" aria-label="{title}">
<text class="axis" transform="translate(24 257) rotate(-90)">{ylabel}</text>
<text class="axis" x="577" y="552">{xlabel}</text>
{''.join(svg)}
</svg></div><figcaption>{caption}</figcaption></figure>"""


def standoff_chart(series, indices, median=False):
    panel = "median" if median else "line"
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
    for key, points in series.items():
        i = indices[key]
        color = COLORS[i % len(COLORS)]
        dashed = key[1] == "coll2"
        legend.append(legend_button(key, i, panel))
        coords = " ".join(f"{x(g):.2f},{y(rate):.2f}" for g, (rate, _) in sorted(points.items()))
        dash = 'stroke-dasharray="9 5"' if dashed else ""
        svg.append(f'<g id="{panel}{i}" stroke="{color}" fill="white">'
                   f'<polyline points="{coords}" fill="none" stroke-width="3" {dash}/>')
        for gap, (rate, error) in sorted(points.items()):
            svg.append(f'<circle cx="{x(gap):.2f}" cy="{y(rate):.2f}" r="4" stroke-width="2.5"/>')
            if median:
                continue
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
                value = f"{rate:.3f}" if median else f"{rate:,.1f} ± {error:,.1f}"
                rows.append(f'{layout} × {mode}   {value}')
        units = "MeV" if median else "fissions/s ± 1 SE"
        detail = escape("\n".join([f"{gap:g} cm  ·  {units}", *rows]))
        svg.append(f'<g class="probe" tabindex="0" aria-label="{detail}">'
                   f'<path d="M{x(gap)} {top}V{bottom}"/>'
                   f'<rect x="{start}" y="{top}" width="{end-start}" height="{bottom-top}" '
                   f'fill="transparent"/></g>')
    if median:
        return panel_html("Median incident neutron energy by standoff", "Standoff (cm)",
                          "Median energy (MeV)", legend, svg,
                          "Weighted by incoming crossings at the front plate. The median is interpolated within its bin in log energy.")
    legend.append('<label><input type="checkbox" id="errors">Show error bars (±1 SE)</label>')
    return panel_html("U-238 fission rate by standoff", "Standoff (cm)",
                      "U-238 fission rate (fissions/s)", legend, svg,
                      "Click a legend entry to toggle a line. Hover or tab across the plot to compare all rates ± 1 standard error.")


def spectrum_chart(spectra, indices):
    # The integral over d(ln E) is the total rate entering the front plate.
    # Clip the displayed range while retaining the original bin normalization.
    min_energy = 1.0  # eV
    densities = {key: {(max(lo, min_energy), hi): rate / math.log(hi / lo)
                       for lo, hi, rate in bins if hi > min_energy}
                 for key, bins in spectra.items()}
    edges = list(next(iter(densities.values())))
    if any(list(points) != edges for points in densities.values()):
        raise ValueError("The 2 cm spectra must use the same energy bins")
    positive = [v for points in densities.values() for v in points.values() if v > 0]
    ymin = math.floor(math.log10(min(positive)))
    ymax = max(ymin + 1, math.ceil(math.log10(max(positive))))
    xmin, xmax = math.log10(edges[0][0]), math.log10(edges[-1][1])

    def x(energy):
        return 114 + 926 * (math.log10(energy) - xmin) / (xmax - xmin)

    def y(value):
        return 488 - 462 * (math.log10(value) - ymin) / (ymax - ymin)

    svg, legend = [], []
    for power in range(ymin, ymax + 1):
        pos = y(10**power)
        svg.append(f'<path class="grid" d="M114 {pos}H1040"/>'
                   f'<text x="100" y="{pos+5}" text-anchor="end">1e{power}</text>')
    for power in range(math.ceil(xmin), math.floor(xmax) + 1):
        pos = x(10**power)
        svg.append(f'<text x="{pos}" y="515" text-anchor="middle">1e{power}</text>')
    svg.append('<path d="M114 26V488H1040" stroke="#8798a7" fill="none"/>')
    for key, points in densities.items():
        i = indices[key]
        legend.append(legend_button(key, i, "spectrum"))
        dash = 'stroke-dasharray="6 4"' if key[1] == "coll2" else ""
        path = []
        connected = False
        for (lo, hi), value in points.items():
            if value <= 0:
                connected = False
                continue
            start = "V" if connected else f"M{x(lo):.2f} "
            path.append(f"{start}{y(value):.2f}H{x(hi):.2f}")
            connected = True
        svg.append(f'<path id="spectrum{i}" d="{"".join(path)}" stroke="{COLORS[i % len(COLORS)]}" '
                   f'stroke-width="1.6" fill="none" {dash}/>')
    for lo, hi in edges:
        rows = [f"{lo:.4g} – {hi:.4g} eV · n/s per unit lethargy"]
        for (layout, mode), points in densities.items():
            rows.append(f"{layout} × {mode}   {points[lo, hi]:.5g}")
        detail = escape("\n".join(rows))
        svg.append(f'<g class="probe" tabindex="0" aria-label="{detail}">'
                   f'<path d="M{(x(lo)+x(hi))/2} 26V488"/>'
                   f'<rect x="{x(lo)}" y="26" width="{x(hi)-x(lo)}" height="462" fill="transparent"/></g>')
    return panel_html("Incident neutron spectrum at 2 cm standoff", "Neutron energy (eV)",
                      "Incident current (n/s per unit lethargy)", legend, svg,
                      "Source strength 5 × 10⁸ n/s · Each bin shows the incoming rate divided by ln(Ehigh / Elow). Zero bins appear as gaps.")


def chart(series, medians, spectra):
    indices = {key: i for i, key in enumerate(series)}
    panels = [standoff_chart(series, indices)]
    if medians:
        panels.append(standoff_chart(medians, indices, median=True))
    if spectra:
        panels.append(spectrum_chart(spectra, indices))
    return PAGE.replace("<!--panels-->", "\n".join(panels))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pile C01 | Fission and incident neutron energy</title>
<style>
* {box-sizing:border-box}
body {margin:0;background:#f3f6f8;color:#182f43;font:15px system-ui,sans-serif}
main {max-width:1180px;margin:4vh auto;padding:0 3vw}
header {color:#45637b;font-weight:700;letter-spacing:.14em;font-size:13px}
h2 {font-size:clamp(23px,3vw,34px);letter-spacing:-.035em;margin:30px 0 16px}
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
<!--panels-->
<output hidden></output></main>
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
    FIGURE.write_text(chart(*read_series(ROOT / "outputs" / "c01")), encoding="utf-8")
    print(FIGURE)
