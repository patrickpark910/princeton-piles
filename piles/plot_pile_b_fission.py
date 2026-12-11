"""Plot total U-238 fission rates from the completed Pile B runs."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIGURE = ROOT / "figures" / "pile_b_u238_fission.html"


def read_cases():
    cases = []
    outputs = ROOT / "outputs"
    triso = sorted(outputs.glob("b_*/reaction_rates.csv"))
    du = sorted(outputs.glob("b02_*/reaction_rates.csv"))
    for rates in triso + du:
        inputs = json.loads(rates.with_name("inputs.json").read_text())
        with rates.open(newline="") as stream:
            fission = [
                row for row in csv.DictReader(stream)
                if row["nuclide"] == "U238" and row["score"] == "fission"
            ]
        if len(fission) != 1:
            raise ValueError(f"Expected one U-238 fission row in {rates}")
        is_du = fission[0]["material"] == "DU"
        loading_key = "loading_kg_u238_per_m3_ptfe" if is_du else "loading_kg_m3"
        case = {
            "x": inputs["depth_cm"],
            "y": inputs["width_cm"],
            "z": inputs["height_cm"],
            "loading": inputs[loading_key],
            "gap": inputs["standoff_cm"],
            "rate": float(fission[0]["reactions_per_s"]),
            "error": float(fission[0]["std_err_reactions_per_s"]),
        }
        if is_du:
            case["material"] = "DU"
            case["cube_grid_shape_xyz"] = inputs["cube_grid_shape_xyz"]
        cases.append(case)
    if not cases:
        raise ValueError(f"No Pile B reaction-rate CSVs found in {ROOT / 'outputs'}")
    return cases


HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pile B — U-238 fission by geometry and standoff</title>
<style>
  * { box-sizing: border-box; }
  body { max-width: 1540px; margin: 0 auto; padding: 28px 24px; color: #182634;
    background: #f6f8fa; font: 15px system-ui, sans-serif; }
  h1 { margin: 0 0 .4em; font-size: clamp(22px, 3vw, 32px); }
  p { margin: .4em 0 1em; color: #476073; }
  button { font: inherit; padding: .35em .8em; cursor: pointer; }
  .scroll { overflow-x: auto; margin-top: 20px; }
  #panels { min-width: max-content; display: grid; gap: 12px; }
  .card { background: white; border: 1px solid #d8e1e9; border-radius: 8px; }
  h2 { grid-column: 1 / -1; font-size: 16px; margin: 8px 0 0; }
  h3 { font-size: 14px; text-align: center; margin: 10px 0 0; }
  svg { width: 100%; display: block; touch-action: none; cursor: grab; }
  svg:active { cursor: grabbing; }
  svg text { fill: #344c5e; font: 11px system-ui, sans-serif; }
  svg .axis-label { font-weight: 600; }
  .legend { grid-column: 1 / -1; width: min(100%, 640px); margin-bottom: 14px; }
  .scale { height: 14px; border-radius: 3px; margin: 6px 0 3px; }
  .ticks { display: flex; justify-content: space-between; font-variant-numeric: tabular-nums; }
  #rankings, #shared-face-ranking { margin-top: 28px; }
  #rankings > h2, #shared-face-ranking > h2 { font-size: 21px; }
  .ranking { margin: 20px 0; overflow-x: auto; }
  .ranking h3 { text-align: left; margin: 0 0 8px; }
  table { width: 100%; max-width: 860px; border-collapse: collapse; background: white;
    font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 8px 12px; border-bottom: 1px solid #d8e1e9; }
  th { background: #e9eff4; }
  #shared-face-table { max-width: 1100px; }
  #shared-face-table tbody td { white-space: nowrap; }
  #tip { display: none; position: fixed; z-index: 1; pointer-events: none; white-space: pre-line;
    background: #172b38; color: white; padding: 8px 11px; border-radius: 5px; font-size: 13px; }
</style>
<h1>Pile B · U-238 fission rate</h1>
<p>Each point is one pile geometry. Drag to rotate all panels together. Hover for the rate and standard error.</p>
<button id="reset" type="button">Reset view</button>
<div class="scroll"><div id="panels"></div></div>
<p>Each case has its own colour scale, from its lowest to highest rate. Zero indicates a zero tally estimate in the saved run.</p>
<p id="du-loading"></p>
<section id="shared-face-ranking">
  <h2 id="shared-face-title">Shared face ranking at 2 cm standoff</h2>
  <p>The ranking matches faces with the same width and height across all cases.
     For each case, the retained rate is the face’s highest simulated rate divided by the best rate at 2 cm.</p>
  <p><strong>Score (%) = 100 × the smallest retained fraction across the cases.</strong>
     The highest score gives the smallest maximum percentage loss.</p>
  <p id="shared-face-references"></p>
  <p>Rates are U-238 fissions/s ± one standard error. Close scores can fall within simulation uncertainty.
     Depths come from the saved simulations and depend on the modeled PTFE volume.</p>
  <div class="ranking">
    <table id="shared-face-table" aria-labelledby="shared-face-title" hidden>
      <thead>
        <tr id="shared-face-groups">
          <th scope="col" rowspan="2">Rank</th>
          <th scope="col" rowspan="2">Face width × height (cm)</th>
        </tr>
        <tr id="shared-face-columns"></tr>
      </thead>
      <tbody id="shared-face-rows"></tbody>
    </table>
  </div>
</section>
<section id="rankings">
  <h2>Geometry rankings by loading</h2>
  <p>Each geometry is ranked by its highest U-238 fission estimate across the available standoffs.
     Standard errors are shown for those estimates.</p>
</section>
<div id="tip" role="tooltip"></div>
<script>
const cases = __CASE_DATA__;
const palette = [[0, "#201552"], [.25, "#702177"], [.5, "#bc3754"],
                 [.75, "#f98024"], [1, "#fcf9a4"]];
const axes = ["x", "y", "z"];
const axisNames = ["X depth (cm)", "Y width (cm)", "Z height (cm)"];
const duLayoutTitle = "DU cube layout (Y × Z × X)";
const format = new Intl.NumberFormat("en", {maximumFractionDigits: 2});
const rateFormat = new Intl.NumberFormat("en", {maximumSignificantDigits: 5});
const bounds = axes.map(axis => {
  const values = cases.map(point => point[axis]);
  const min = Math.min(...values), max = Math.max(...values);
  return min === max ? [min - .5, max + .5] : [min, max];
});
const gaps = [...new Set(cases.map(point => point.gap))].sort((a, b) => a - b);
const groups = [
  {label: "1 kg U-238/m³ PTFE (TRISO)", points: cases.filter(point => !point.material && point.loading === 1)},
  {label: "1,000 kg U-238/m³ PTFE (TRISO)", points: cases.filter(point => !point.material && point.loading === 1000)},
  {label: "1,000 kg U-238/m³ PTFE (DU)", material: "DU", points: cases.filter(point => point.material === "DU")},
].filter(({points}) => points.length);
const duLoadings = [...new Set(cases.filter(point => point.material === "DU").map(point => point.loading))];
if (duLoadings.length) {
  const achieved = new Intl.NumberFormat("en", {maximumFractionDigits: 3});
  document.getElementById("du-loading").textContent =
    `The 1,000 kg (DU) label is nominal. Saved DU runs used ${duLoadings.map(value => achieved.format(value)).join(", ")} kg U-238/m³ PTFE. `
    + "DU layouts give cube counts along face width (Y), face height (Z), and pile depth (X).";
}
const panels = document.getElementById("panels");
const tip = document.getElementById("tip");
const scenes = [];
let yaw = -.58, elevation = .43, drag;

function element(parent, tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

function project([x, y, z]) {
  x -= .5; y -= .5; z -= .5;
  const horizontal = x * Math.cos(yaw) - y * Math.sin(yaw);
  const back = x * Math.sin(yaw) + y * Math.cos(yaw);
  return [164 + 142 * horizontal,
          118 - 142 * (z * Math.cos(elevation) - back * Math.sin(elevation)),
          back * Math.cos(elevation) + z * Math.sin(elevation)];
}

function line(svg, start, end, color) {
  const [x1, y1] = project(start), [x2, y2] = project(end);
  element(svg, "line", {x1, y1, x2, y2, stroke: color});
}

function color(rate, rateMin, rateMax) {
  const t = rateMax > rateMin ? (rate - rateMin) / (rateMax - rateMin) : 0;
  const i = palette.findIndex(([stop], index) => index && stop >= t);
  const [lo, left] = palette[i - 1], [hi, right] = palette[i];
  const channels = [1, 3, 5].map(offset => {
    const a = parseInt(left.slice(offset, offset + 2), 16);
    const b = parseInt(right.slice(offset, offset + 2), 16);
    return Math.round(a + (b - a) * (t - lo) / (hi - lo));
  });
  return `rgb(${channels.join(",")})`;
}

function draw({svg, points, rateMin, rateMax}) {
  svg.replaceChildren();
  for (let axis = 0; axis < 3; axis++) {
    const others = [0, 1, 2].filter(index => index !== axis);
    for (const a of [0, 1]) for (const b of [0, 1]) {
      const start = [0, 0, 0];
      start[others[0]] = a; start[others[1]] = b;
      const end = start.slice();
      end[axis] = 1;
      line(svg, start, end, a || b ? "#dce4eb" : "#6e8799");
    }
    for (const fraction of [0, .5, 1]) {
      const point = [0, 0, 0];
      point[axis] = fraction;
      const [x, y] = project(point);
      const [lo, hi] = bounds[axis];
      if (axis && fraction === 0) continue;
      const dx = axis === 2 ? -8 : axis === 0 ? 5 : -4;
      const dy = axis === 2 ? 3 : axis === 0 ? -7 : 15;
      element(svg, "text", {x: x + dx, y: y + dy, "text-anchor": axis === 2 ? "end" : "middle"},
              format.format(lo + fraction * (hi - lo)));
    }
    const center = [0, 0, 0];
    center[axis] = .52;
    const [x, y] = project(center);
    const offsets = [[19, -24], [17, 31], [-31, -1]];
    const labelX = x + offsets[axis][0], labelY = y + offsets[axis][1];
    const label = element(svg, "text", {x: labelX, y: labelY,
                          "text-anchor": "middle", class: "axis-label"}, axisNames[axis]);
    if (axis === 2) label.setAttribute("transform", `rotate(-90 ${labelX} ${labelY})`);
  }
  const projected = points.map(point => ({
    point, xyz: project(axes.map((axis, i) => (point[axis] - bounds[i][0]) / (bounds[i][1] - bounds[i][0])))
  }));
  projected.sort((a, b) => b.xyz[2] - a.xyz[2]);
  for (const {point, xyz: [cx, cy]} of projected) {
    const dot = element(svg, "circle", {cx, cy, r: 6, fill: color(point.rate, rateMin, rateMax), stroke: "#284051",
                                       "stroke-width": 1, tabindex: 0});
    const label = `Depth ${point.x} cm · Width ${point.y} cm · Height ${point.z} cm\n`
      + `${rateFormat.format(point.rate)} fissions/s · SE ${rateFormat.format(point.error)} fissions/s`;
    dot.setAttribute("aria-label", label);
    function show(x, y) {
      tip.textContent = label;
      tip.style.display = "block";
      tip.style.left = Math.max(4, Math.min(x + 12, innerWidth - tip.offsetWidth - 4)) + "px";
      tip.style.top = Math.max(4, y - tip.offsetHeight - 10) + "px";
    }
    dot.addEventListener("pointermove", event => { if (!drag) show(event.clientX, event.clientY); });
    dot.addEventListener("pointerleave", hideTip);
    dot.addEventListener("focus", () => {
      const rect = dot.getBoundingClientRect();
      show(rect.right, rect.top);
    });
    dot.addEventListener("blur", hideTip);
  }
}

function hideTip() { tip.style.display = "none"; }
function redraw() { scenes.forEach(draw); }

function appendText(parent, tag, text = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

function addScale(rateMin, rateMax) {
  const legend = appendText(panels, "div");
  legend.className = "legend";
  appendText(legend, "strong", "U-238 fissions/s");
  const scale = appendText(legend, "div");
  scale.className = "scale";
  const stops = palette.map(([stop, hex]) => hex + " " + stop * 100 + "%");
  scale.style.background = rateMax === rateMin ? palette[0][1] : "linear-gradient(to right, " + stops.join(", ") + ")";
  const ticks = appendText(legend, "div");
  ticks.className = "ticks";
  for (const fraction of (rateMax > rateMin ? [0, .25, .5, .75, 1] : [0])) {
    appendText(ticks, "span", rateFormat.format(rateMin + fraction * (rateMax - rateMin)));
  }
}

function formatDuLayout(point) {
  const [depth, width, height] = point.cube_grid_shape_xyz;
  return `${width} × ${height} × ${depth}`;
}

function addRanking({label: loadingLabel, points, material}) {
  const showLayout = material === "DU";
  const geometries = new Map();
  for (const point of points) {
    const key = [point.x, point.y, point.z].join(",");
    const geometry = geometries.get(key);
    if (!geometry || point.rate > geometry.rate) {
      geometries.set(key, {rate: point.rate, best: [point]});
    } else if (point.rate === geometry.rate) {
      geometry.best.push(point);
    }
  }
  const results = [...geometries.values()].sort((a, b) => b.rate - a.rate);
  const section = appendText(document.getElementById("rankings"), "section");
  section.className = "ranking";
  appendText(section, "h3", loadingLabel);
  const table = appendText(section, "table");
  table.setAttribute("aria-label", "Geometry ranking at " + loadingLabel);
  const head = appendText(appendText(table, "thead"), "tr");
  for (const title of ["Rank", "Depth × width × height (cm)", ...(showLayout ? [duLayoutTitle] : []),
                       "Face area (cm²)", "Best standoff (cm)",
                       "U-238 fissions/s", "Standard error (fissions/s)", "Uncertainty (%)"]) {
    appendText(head, "th", title).scope = "col";
  }
  const body = appendText(table, "tbody");
  let rank = 0;
  results.forEach(({rate, best}, index) => {
    if (!index || rate !== results[index - 1].rate) rank = index + 1;
    const row = appendText(body, "tr");
    const {x, y, z} = best[0];
    const dimensions = [x, y, z].map(value => format.format(value)).join(" × ");
    best.sort((a, b) => a.gap - b.gap);
    const standoffs = [...new Set(best.map(point => point.gap))].join(", ");
    const errors = [...new Set(best.map(point => rateFormat.format(point.error)))].join(", ");
    const faceArea = format.format(y * z);
    const uncertainty = rate > 0
      ? [...new Set(best.map(point => format.format(100 * point.error / rate)))].join(", ")
      : "—";
    appendText(row, "td", rank);
    appendText(row, "td", dimensions);
    if (showLayout) {
      const layouts = new Set(best.map(formatDuLayout));
      appendText(row, "td", [...layouts].join(", "));
    }
    for (const value of [faceArea, standoffs, rateFormat.format(rate), errors, uncertainty]) {
      appendText(row, "td", value);
    }
  });
}

function addSharedFaceRanking() {
  const comparisons = groups.map(({label, points, material}) => {
    const bestByFace = new Map();
    for (const point of points) {
      if (point.gap !== 2) continue;
      const face = [point.y, point.z].join(",");
      const best = bestByFace.get(face);
      if (!best || point.rate > best.rate) bestByFace.set(face, point);
    }
    const maxRate = Math.max(0, ...Array.from(bestByFace.values(), point => point.rate));
    return {label, bestByFace, maxRate, material};
  });
  const references = document.getElementById("shared-face-references");
  if (comparisons.length < 2 || comparisons.some(({maxRate}) => maxRate === 0)) {
    references.textContent = "A ranking requires at least two cases, each with a positive reference rate at 2 cm.";
    return;
  }

  const results = [];
  for (const face of comparisons[0].bestByFace.keys()) {
    if (!comparisons.every(({bestByFace}) => bestByFace.has(face))) continue;
    const entries = comparisons.map(({bestByFace, maxRate}) => {
      const point = bestByFace.get(face);
      return {point, fraction: point.rate / maxRate};
    });
    const {y, z} = entries[0].point;
    results.push({y, z, entries, score: Math.min(...entries.map(({fraction}) => fraction))});
  }
  if (!results.length) {
    references.textContent = "A ranking requires a width and height tested in every case at 2 cm.";
    return;
  }
  results.sort((a, b) => b.score - a.score || a.y - b.y || a.z - b.z);

  const referenceFormat = new Intl.NumberFormat("en", {maximumFractionDigits: 4});
  const percentFormat = new Intl.NumberFormat("en", {
    style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2
  });
  references.textContent = "The best rates at 2 cm are " + comparisons.map(({label, maxRate}) =>
    `${referenceFormat.format(maxRate)} fissions/s for ${label}`).join(", ") + ".";
  const table = document.getElementById("shared-face-table");
  const head = table.querySelector("thead");
  const groupRow = document.getElementById("shared-face-groups");
  const columnRow = document.getElementById("shared-face-columns");
  function addColumnGroup(span) {
    const colgroup = document.createElement("colgroup");
    colgroup.span = span;
    table.insertBefore(colgroup, head);
  }
  addColumnGroup(2);
  for (const {label, material} of comparisons) {
    const titles = ["Depth (cm)", ...(material === "DU" ? [duLayoutTitle] : []), "Rate ± SE", "Retained rate"];
    addColumnGroup(titles.length);
    const heading = appendText(groupRow, "th", label);
    heading.scope = "colgroup";
    heading.colSpan = titles.length;
    for (const title of titles) {
      appendText(columnRow, "th", title).scope = "col";
    }
  }
  addColumnGroup(1);
  const scoreHeading = appendText(groupRow, "th", "Score");
  scoreHeading.scope = "col";
  scoreHeading.rowSpan = 2;
  const body = document.getElementById("shared-face-rows");
  let rank = 0;
  results.forEach(({y, z, entries, score}, index) => {
    if (!index || score !== results[index - 1].score) rank = index + 1;
    const row = appendText(body, "tr");
    appendText(row, "td", rank);
    appendText(row, "th", `${format.format(y)} × ${format.format(z)}`).scope = "row";
    for (const {point, fraction} of entries) {
      appendText(row, "td", format.format(point.x));
      if (point.material === "DU") appendText(row, "td", formatDuLayout(point));
      appendText(row, "td", `${rateFormat.format(point.rate)} ± ${rateFormat.format(point.error)}`);
      appendText(row, "td", percentFormat.format(fraction));
    }
    appendText(row, "td", percentFormat.format(score));
  });
  table.hidden = false;
}

panels.style.gridTemplateColumns = `repeat(${gaps.length}, minmax(290px, 1fr))`;
for (const group of groups) {
  const {label: loadingLabel, points} = group;
  const rateMin = Math.min(...points.map(point => point.rate));
  const rateMax = Math.max(...points.map(point => point.rate));
  appendText(panels, "h2", loadingLabel);
  for (const [column, gap] of gaps.entries()) {
    const atGap = points.filter(point => point.gap === gap);
    if (!atGap.length) continue;
    const card = document.createElement("section");
    card.className = "card";
    card.style.gridColumn = column + 1;
    const heading = document.createElement("h3");
    heading.textContent = `${gap} cm standoff`;
    card.append(heading);
    panels.append(card);
    const svg = element(card, "svg", {viewBox: "0 0 328 240", role: "group",
      "aria-label": `${gap} cm standoff, ${loadingLabel}`});
    scenes.push({svg, rateMin, rateMax, points: atGap});
    svg.addEventListener("pointerdown", event => {
      hideTip();
      drag = {x: event.clientX, y: event.clientY};
      svg.setPointerCapture(event.pointerId);
    });
    svg.addEventListener("pointermove", event => {
      if (!drag || !svg.hasPointerCapture(event.pointerId)) return;
      yaw += (event.clientX - drag.x) * .012;
      elevation = Math.max(-1.2, Math.min(1.2, elevation + (event.clientY - drag.y) * .012));
      drag = {x: event.clientX, y: event.clientY};
      redraw();
    });
    svg.addEventListener("lostpointercapture", () => { drag = undefined; });
  }
  addScale(rateMin, rateMax);
  addRanking(group);
}
addSharedFaceRanking();
document.getElementById("reset").addEventListener("click", () => {
  yaw = -.58; elevation = .43; hideTip(); redraw();
});
redraw();
</script>
</html>
"""


def main():
    cases = read_cases()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE.write_text(HTML.replace("__CASE_DATA__", json.dumps(cases, allow_nan=False)), encoding="utf-8")
    print(f"Wrote {FIGURE} with {len(cases)} cases.")


if __name__ == "__main__":
    main()
