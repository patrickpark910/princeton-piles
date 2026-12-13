from decimal import Decimal
from html import escape
from itertools import product
from math import pi
from pathlib import Path


PTFE_LITERS = 20
PTFE_DENSITY_KG_L = 2.20
FLIBE_DENSITY_KG_L = 1.97
PTFE_TO_FLIBE = FLIBE_DENSITY_KG_L / PTFE_DENSITY_KG_L * 100.02 / 98.88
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


def pile_rows(heights, widths, lengths, cubes):
    for count in cubes:
        du_cm3 = count * DU_EDGE_CM**3
        du_kg = du_cm3 * URANIUM_METAL_G_CM3 / 1000
        u238_kg = du_kg * DU_U238_MASS_FRACTION
        rows = []
        for height, width, length in product(heights, widths, lengths):
            pile_cm3 = height * width * length
            ptfe_cm3 = pile_cm3 - du_cm3
            if ptfe_cm3 <= 0:
                raise ValueError(f"No PTFE volume left for {count} cubes in {pile_cm3} cm³")
            ptfe_kg = ptfe_cm3 / 1000 * PTFE_DENSITY_KG_L
            ptfe_loading = u238_kg * 1e6 / ptfe_cm3
            rows.append([
                f"{width:g}", f"{height:g}", f"{length:g}", str(count),
                f"{du_kg:.4f}", f"{u238_kg:.4f}", f"{ptfe_kg:.4f}",
                f"{u238_kg * 1e6 / pile_cm3:.2f}", f"{ptfe_loading:.2f}",
                f"{ptfe_loading * PTFE_TO_FLIBE:.2f}",
            ])
        yield rows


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
                f"{ptfe_kg:g} ({PTFE_LITERS:g})",
                triso_count,
                nu_count,
                du_count,
                triso_count * triso_particle_cm3 / 1000,
                nu_count * nu_cube_cm3 / 1000,
                du_count * du_cube_cm3 / 1000,
            )
            rows.append(values)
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


def latex_quantity(value, *, whole_number=False):
    if value > 99_999:
        coefficient, exponent = f"{value:.1e}".split("e")
        return f"{coefficient}e{int(exponent)}"
    if whole_number:
        return f"{value:,.0f}"
    return f"{Decimal(f'{value:#.3g}'):,f}"


def render_latex(column_groups, row_groups):
    headers = [header for _, columns in column_groups for header in columns]
    group_labels = [
        rf"\multicolumn{{{len(columns)}}}{{{alignment}}}{{{label}}}"
        for (label, columns), alignment in zip(column_groups, ("c", "c|", "c|", "c"))
    ]
    latex_headers = [header.replace("³", r"\textsuperscript{3}") for header in headers]
    row_end = r" \\"
    lines = [
        "% Requires booktabs.",
        r"\begingroup",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
        r"\begin{tabular}{@{}*{4}{r}|*{3}{r}|*{3}{r}@{}}",
        r"\toprule",
        " & ".join(group_labels) + row_end,
        r"\cline{1-2}\cline{5-7}\cline{8-10}",
        " & ".join(latex_headers) + row_end,
    ]
    for group in row_groups:
        lines.append(r"\hline")
        for ptfe_loading, flibe_loading, u238_kg, ptfe, triso_count, *quantities in group:
            cells = [
                f"{ptfe_loading:,.1f}".removesuffix(".0"),
                f"{flibe_loading:,.1f}".removesuffix(".0"),
                f"{u238_kg:.3g}",
                ptfe,
                latex_quantity(triso_count, whole_number=True),
                *(latex_quantity(value) for value in quantities),
            ]
            lines.append(" & ".join(cells) + row_end)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup"])
    return "\n".join(lines) + "\n"


def main():
    ptfe_kg = PTFE_LITERS * PTFE_DENSITY_KG_L
    flibe_liters = ptfe_kg / FLIBE_DENSITY_KG_L
    material_columns = ("TRISO", f"{NU_EDGE_CM:g}-cm NU", f'{DU_EDGE_CM / 2.54:g}" DU')
    column_groups = (
        ("U-238 loading", ("kg/m³(PTFE)", "kg/m³(FLiBe)")),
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
    row_groups = loading_rows(ptfe_kg, flibe_liters)
    display_groups = [
        [[cell if isinstance(cell, str) else f"{cell:,.5g}" for cell in row] for row in group]
        for group in row_groups
    ]
    table = render_table(column_groups, display_groups)
    print(f"\n{note}")

    widths = [28, 29, 30]
    heights = [24, 25, 26]
    lengths = [29, 30, 31]
    cubes = [9]
    pile_title = "Fertile loading with DU cubes"
    pile_note = (
        f'Each {DU_EDGE_CM / 2.54:g}-inch DU cube contains 0.2 wt% U-235 and 99.8 wt% U-238. '
        f'DU density is {URANIUM_METAL_G_CM3:g} g/cm³. PTFE ({PTFE_DENSITY_KG_L:.2f} kg/L) '
        'fills the pile volume left after subtracting the cubes. '
        'Pile and PTFE loadings use total pile volume and remaining PTFE volume, respectively. '
        f'FLiBe loading equals PTFE loading × ({FLIBE_DENSITY_KG_L:.2f}/{PTFE_DENSITY_KG_L:.2f} × 100.02/98.88).'
    )
    pile_columns = (
        ("Pile dimensions [cm]", ("Width", "Height", "Length")),
        ("DU", ("Cubes",)),
        ("Mass [kg]", ("DU", "U-238", "PTFE")),
        ("U-238 loading", ("kg/m³(pile)", "kg/m³(PTFE)", "kg/m³(FLiBe)")),
    )
    print(pile_title, end="\n\n")
    pile_table = render_table(pile_columns, list(pile_rows(heights, widths, lengths, cubes)))
    print(f"\n{pile_note}\n")

    HTML_PATH.write_text(
        f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>U-238 loadings</title>
<style>
  body {{ font: 15px system-ui, sans-serif; }}
  table {{ border-collapse: collapse; }}
  th, td {{ border: 1px solid #aaa; padding: 0.35em 0.6em; text-align: right; }}
  thead tr:first-child th {{ text-align: center; }}
  tbody + tbody tr:first-child td {{ border-top: 2px solid #444; }}
</style>
<h1>{escape(title)}</h1>
{table}<p>{escape(note)}</p>
<h2>{escape(pile_title)}</h2>
{pile_table}<p>{escape(pile_note)}</p>
</html>
""",
        encoding="utf-8",
    )
    HTML_PATH.with_suffix(".tex").write_text(
        render_latex(column_groups, row_groups),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
