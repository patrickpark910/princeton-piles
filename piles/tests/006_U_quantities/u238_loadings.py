from html import escape
from math import pi
from pathlib import Path


PTFE_LITERS = 20
PTFE_DENSITY_KG_L = 2.20
FLIBE_DENSITY_KG_L = 1.97
TARGET_KG_M3 = (1, 10, 100, 1000)

# Coated-particle radius and U-238 mass from the pile model.
TRISO_RADIUS_CM = 0.0425
TRISO_U238_G = 3.8254e-4

URANIUM_METAL_G_CM3 = 19.05
NU_EDGE_CM = 1.0
NU_U238_MASS_FRACTION = 1 - 0.00711  # 0.711 wt% U-235
DU_EDGE_CM = 2 * 2.54                # 2" = 5.08 cm
DU_U238_MASS_FRACTION = 1 - 0.002    # 0.2 wt% U-235

HTML_PATH = Path(__file__).with_suffix(".html")


def loading_rows(ptfe_kg, flibe_liters):
    triso_particle_cm3 = 4 / 3 * pi * TRISO_RADIUS_CM**3
    nu_cube_cm3 = NU_EDGE_CM**3
    du_cube_cm3 = DU_EDGE_CM**3
    nu_u238_g = URANIUM_METAL_G_CM3 * nu_cube_cm3 * NU_U238_MASS_FRACTION
    du_u238_g = URANIUM_METAL_G_CM3 * du_cube_cm3 * DU_U238_MASS_FRACTION

    row_groups = []
    for basis_liters in (PTFE_LITERS, flibe_liters):
        rows = []
        for loading in TARGET_KG_M3:
            u238_g = loading * basis_liters  # kg/m³ = g/L
            triso_count = u238_g / TRISO_U238_G
            nu_count = u238_g / nu_u238_g
            du_count = u238_g / du_u238_g
            values = (
                u238_g / PTFE_LITERS,
                u238_g / flibe_liters,
                u238_g / 1000,
                triso_count,
                nu_count,
                du_count,
                triso_count * triso_particle_cm3 / 1000,
                nu_count * nu_cube_cm3 / 1000,
                du_count * du_cube_cm3 / 1000,
            )
            cells = [f"{value:,.5g}" for value in values]
            cells.insert(3, f"{ptfe_kg:g} ({PTFE_LITERS:g})")
            rows.append(cells)
        row_groups.append(rows)
    return row_groups


def render_table(column_groups, row_groups):
    headers = [header for _, columns in column_groups for header in columns]
    rows = [row for group in row_groups for row in group]
    widths = [max(map(len, column)) for column in zip(headers, *rows)]
    rule = "  ".join("-" * width for width in widths)
    group_labels = []
    offset = 0
    for label, columns in column_groups:
        span = len(columns)
        group_width = sum(widths[offset:offset + span]) + 2 * (span - 1)
        group_labels.append(label.center(group_width))
        offset += span
    print("  ".join(group_labels))
    print("  ".join(header.rjust(width) for header, width in zip(headers, widths)))
    for group in row_groups:
        print(rule)
        for row in group:
            print("  ".join(cell.rjust(width) for cell, width in zip(row, widths)))

    colgroups = "\n".join(f'<colgroup span="{len(columns)}"></colgroup>' for _, columns in column_groups)
    html_groups = "".join(
        f'<th scope="colgroup" colspan="{len(columns)}">{escape(label)}</th>'
        if label else f'<td colspan="{len(columns)}"></td>'
        for label, columns in column_groups
    )
    html_headers = "".join(f"<th scope=\"col\">{escape(cell)}</th>" for cell in headers)
    html_bodies = "\n".join(
        "<tbody>\n"
        + "\n".join("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>" for row in group)
        + "\n</tbody>"
        for group in row_groups
    )
    return f"""<table>
{colgroups}
<thead>
<tr>{html_groups}</tr>
<tr>{html_headers}</tr>
</thead>
{html_bodies}
</table>
"""


def main():
    ptfe_kg = PTFE_LITERS * PTFE_DENSITY_KG_L
    flibe_liters = ptfe_kg / FLIBE_DENSITY_KG_L
    material_columns = ("TRISO", f"{NU_EDGE_CM:g}-cm NU", f'{DU_EDGE_CM / 2.54:g}" DU')
    column_groups = (
        ("U-238 Loading", ("kg/m³(PTFE)", "kg/m³(FLiBe)")),
        ("", ("U-238 [kg]", "PTFE [kg (L)]")),
        ("Number", material_columns),
        ("Volume [L]", material_columns),
    )
    title = f"U-238 loadings for {PTFE_LITERS:g} L of PTFE"
    note = (
        f"Each row uses {PTFE_LITERS:g} L of PTFE ({ptfe_kg:g} kg). "
        f"FLiBe loadings use the equal-mass volume of {flibe_liters:.5g} L. "
        "The upper four rows set the PTFE loading and the lower four set the FLiBe loading. "
        "Counts can be fractional so that each material supplies the listed U-238 mass. "
        "Volumes use those counts and include the coatings on TRISO particles."
    )
    print(title, end="\n\n")
    table = render_table(column_groups, loading_rows(ptfe_kg, flibe_liters))
    print(f"\n{note}")
    HTML_PATH.write_text(
        f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>{escape(title)}</title>
<style>
  body {{ font: 15px system-ui, sans-serif; }}
  table {{ border-collapse: collapse; }}
  th, td {{ border: 1px solid #aaa; padding: 0.35em 0.6em; text-align: right; }}
  thead tr:first-child th {{ text-align: center; }}
  tbody + tbody tr:first-child td {{ border-top: 2px solid #444; }}
</style>
<h1>{escape(title)}</h1>
{table}<p>{escape(note)}</p>
</html>
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
