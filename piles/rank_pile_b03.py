"""Combine completed B03 case results into a U-238 fission-rate ranking."""

import csv
from html import escape
import json
import math
from pathlib import Path
import sys
from urllib.parse import quote


PILE_DIR = Path(__file__).resolve().parent
RUN_DIR = PILE_DIR / "outputs" / "b03"
REPORT = PILE_DIR / "figures" / "b03_ranking.html"


def read_case(inputs_path, rates_path):
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    with rates_path.open(encoding="utf-8", newline="") as stream:
        matches = [
            row for row in csv.DictReader(stream, strict=True)
            if (row.get("material"), row.get("nuclide"), row.get("score"))
            == ("DU", "U238", "fission")
        ]
    if len(matches) != 1:
        raise ValueError("expected one DU U238 fission row")
    rate = float(matches[0]["reactions_per_s"])
    error = float(matches[0]["std_err_reactions_per_s"])
    if not all(math.isfinite(value) and value >= 0 for value in (rate, error)):
        raise ValueError("expected a finite, nonnegative fission rate and standard error")

    dimensions = " × ".join(f"{inputs[f'{axis}_cm']:.12g}" for axis in ("width", "height", "depth"))
    borders = " × ".join(
        f"{inputs[f'border_{axis}_cm']:.12g}" for axis in ("width", "height", "depth")
    )
    return rate, error, dimensions, borders, f"{inputs['standoff_cm']:g}", f"{inputs['cube_count']:d}"


def main():
    cases = []
    if RUN_DIR.is_dir():
        for case_dir in sorted(RUN_DIR.iterdir()):
            inputs = case_dir / "inputs.json"
            rates = case_dir / "reaction_rates.csv"
            if not inputs.is_file() or not rates.is_file():
                continue
            try:
                cases.append((case_dir.name, *read_case(inputs, rates)))
            except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
                print(f"Skipping {case_dir.name}: {exc}", file=sys.stderr)
    cases.sort(key=lambda case: (-case[1], case[0]))

    best_rate_by_count = {}
    for _, rate, _, _, _, _, count in cases:
        best_rate_by_count[count] = max(rate, best_rate_by_count.get(count, 0.0))

    rows = []
    for rank, (name, rate, error, dimensions, borders, standoff, count) in enumerate(cases, start=1):
        best_rate = best_rate_by_count[count]
        percent_of_best = f"{rate / best_rate:.2%}" if best_rate > 0 else "—"
        href = f"../outputs/b03/{quote(name, safe='')}/reaction_rates.csv"
        rows.append(
            f"      <tr><td>{rank}</td><td>{rate:,.8g}</td><td>{percent_of_best}</td><td>{error:,.8g}</td>"
            f"<td>{borders}</td><td>{dimensions}</td><td>{count}</td><td>{standoff}</td>"
            f'<td><a href="{href}">{escape(name)}</a></td></tr>'
        )
    if not rows:
        rows.append('      <tr><td colspan="9">No completed B03 cases found.</td></tr>')
    table_rows = "\n".join(rows)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>B03 U-238 fission ranking</title>
<style>
  body {{ font: 1rem system-ui, sans-serif; margin: 2rem; color: #18252a; }}
  .results {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ padding: .6rem .75rem; border-bottom: 1px solid #d9e1e4; white-space: nowrap; }}
  th {{ background: #eaf1f3; }}
  th, td {{ text-align: right; }}
  th:last-child, td:last-child {{ text-align: left; }}
  tbody tr:nth-child(even) {{ background: #f6f9fa; }}
</style>
<h1>B03 U-238 fission ranking</h1>
<p>{len(cases)} completed cases ranked by estimated U-238 fissions per second.
   The percentage compares each rate with the highest rate for the same DU cube count.
   Borders are thicknesses per face. Borders and pile dimensions are shown as width × height × depth.</p>
<div class="results">
  <table>
    <thead>
      <tr><th scope="col">Rank</th><th scope="col">U-238 fissions/s</th>
          <th scope="col">% of best for DU count</th>
          <th scope="col">Standard error (fissions/s)</th><th scope="col">PTFE borders (cm)</th>
          <th scope="col">Pile dimensions (cm)</th><th scope="col">DU cubes</th>
          <th scope="col">Standoff (cm)</th><th scope="col">Case</th></tr>
    </thead>
    <tbody>
{table_rows}
    </tbody>
  </table>
</div>
</html>
""", encoding="utf-8")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
