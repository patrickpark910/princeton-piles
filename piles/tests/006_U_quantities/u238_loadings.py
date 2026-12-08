from html import escape
from pathlib import Path

import numpy as np


PTFE_LITERS = 20
PTFE_DENSITY_KG_L = 2.20
FLIBE_DENSITY_KG_L = 1.97
TARGET_KG_M3 = np.array([1, 10, 100, 1000])

# Coated-particle radius and U-238 mass from the pile model.
TRISO_RADIUS_CM = 0.0425
TRISO_U238_G = 3.8254e-4

URANIUM_METAL_G_CM3 = 19.05
NU_EDGE_CM = 1.0
NU_U238_MASS_FRACTION = 1 - 0.00711 
DU_EDGE_CM = 2 * 2.54                # 2" = 5.08 cm
DU_U238_MASS_FRACTION = 1 - 0.002    # 0.998 wt%

HTML_PATH = Path(__file__).with_suffix(".html")


def cube_entry(target_g, u238_g_per_cube, host_liters):
    equivalent = target_g / u238_g_per_cube
    whole = round(equivalent)
    if whole == 0:
        return f"{equivalent:,.5g} (below 1 cube)"
    achieved = whole * u238_g_per_cube / host_liters  # g/L = kg/m³
    return f"{equivalent:,.5g} → {whole:,} ({achieved:,.5g})"


def render_table(host, host_liters):
    target_kg = TARGET_KG_M3 * host_liters / 1000
    target_g = target_kg * 1000
    particle_cm3 = 4 / 3 * np.pi * TRISO_RADIUS_CM**3
    triso_cm3 = target_g / TRISO_U238_G * particle_cm3
    nu_u238_g = URANIUM_METAL_G_CM3 * NU_EDGE_CM**3 * NU_U238_MASS_FRACTION
    du_u238_g = URANIUM_METAL_G_CM3 * DU_EDGE_CM**3 * DU_U238_MASS_FRACTION

    title = f"U-238 loadings for {host_liters:.4g} L of {host}"
    headers = (
        f"Target (kg U-238/m³ {host})",
        "U-238 (kg)",
        "TRISO (cm³)",
        f"{NU_EDGE_CM:g} cm NU cubes",
        f"{DU_EDGE_CM / 2.54:g} in DU cubes",
    )
    rows = [
        (
            f"{loading:,g}",
            f"{kg:,.3f}",
            f"{cm3:,.1f}",
            cube_entry(grams, nu_u238_g, host_liters),
            cube_entry(grams, du_u238_g, host_liters),
        )
        for loading, kg, cm3, grams in zip(TARGET_KG_M3, target_kg, triso_cm3, target_g)
    ]
    note = (
        "Cube columns show the equivalent count, then the nearest whole count "
        f"with achieved loading (kg U-238/m³ {host}) in parentheses. "
        "TRISO volume is the sum of the coated-particle volumes."
    )

    widths = [max(map(len, column)) for column in zip(headers, *rows)]
    print(title, end="\n\n")
    print("  ".join(cell.rjust(width) for cell, width in zip(headers, widths)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(cell.rjust(width) for cell, width in zip(row, widths)))
    print(f"\n{note}\n")

    html_headers = "".join(f"<th scope=\"col\">{escape(cell)}</th>" for cell in headers)
    html_rows = "\n".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"""<h1>{escape(title)}</h1>
<table>
<thead><tr>{html_headers}</tr></thead>
<tbody>
{html_rows}
</tbody>
</table>
<p>{escape(note)}</p>
"""


def main():
    host_mass_kg = PTFE_LITERS * PTFE_DENSITY_KG_L
    flibe_liters = host_mass_kg / FLIBE_DENSITY_KG_L
    ptfe_table = render_table("PTFE", PTFE_LITERS)
    flibe_table = render_table("FLiBe", flibe_liters)
    basis = f"Both tables use {host_mass_kg:g} kg of host material."
    print(basis)
    HTML_PATH.write_text(
        f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>U-238 loadings in PTFE and FLiBe</title>
<style>
  body {{ font: 15px system-ui, sans-serif; }}
  table {{ border-collapse: collapse; }}
  th, td {{ border: 1px solid #aaa; padding: 0.35em 0.6em; text-align: right; }}
</style>
{ptfe_table}{flibe_table}<p>{escape(basis)}</p>
</html>
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
