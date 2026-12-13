import re
from io import BytesIO
from math import atan2, cos, degrees, dist, radians, sin
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Polygon
from PIL import Image, ImageChops

# Pile dimensions [cm] in beam depth, width, and height order.
depth, width, height = 28.4, 28.4, 28.4, 
a = 5.08
n = 5
x0, y0, z0 = ((span - n * a) / 2 for span in (depth, width, height))

edge = "#626b75"
active_faces = ("#eb811e", "#c65c13", "#ffaf51")
ptfe_faces = ("#a4afb9", "#9da9b3", "#c4ccd3")
azimuth = radians(25)
elevation = radians(22)
camera_depth = (sin(azimuth) * cos(elevation),
                cos(azimuth) * cos(elevation), -sin(elevation))


def read_layouts(path):
    layouts = {}
    for block in re.split(r"\n\s*\n", path.read_text().strip()):
        label, matrix = block.split("=", 1)
        count = int(label)
        layers = [
            [row.split() for row in layer.strip().splitlines()]
            for layer in re.findall(r"\[([^\[\]]+)\]", matrix)
        ]
        if len(layers) != n or any(len(layer) != n for layer in layers):
            raise ValueError(f"Layout {count} must contain {n} layers of {n} rows.")
        cells = [cell for layer in layers for row in layer for cell in row]
        if any(len(row) != n for layer in layers for row in layer) or any(
            cell not in ("0", "1") for cell in cells
        ):
            raise ValueError(f"Layout {count} must have {n} binary cells per row.")
        if count in layouts or cells.count("1") != count:
            raise ValueError(f"Layout {count} has a duplicate label or incorrect cube count.")
        layouts[count] = layers
    return layouts


def average_pitch(layers):
    active_cells = [
        (column, row_index, level)
        for level, layer in enumerate(layers)
        for row_index, row in enumerate(layer)
        for column, value in enumerate(row)
        if value == "1"
    ]
    if len(active_cells) < 2:
        return None

    return a * mean(
        min(dist(cell, other) for other in active_cells if other != cell)
        for cell in active_cells
    )


def project(x, y, z):
    # Orthographic view with positive x pointing away from the beam face.
    horizontal = x * cos(azimuth) - y * sin(azimuth)
    vertical = (x * sin(azimuth) + y * cos(azimuth)) * sin(elevation)
    return horizontal, vertical + z * cos(elevation)


def draw_box(ax, origin, size, colors, outline, linewidth):
    x, y, z = origin
    dx, dy, dz = size
    front = (x, y, z)
    left = (x, y + dy, z)
    right = (x + dx, y, z)
    top = (x, y, z + dz)
    top_left = (x, y + dy, z + dz)
    top_right = (x + dx, y, z + dz)
    back = (x + dx, y + dy, z + dz)
    faces = (
        (front, left, top_left, top),
        (front, right, top_right, top),
        (top, top_left, back, top_right),
    )
    for face, color in zip(faces, colors):
        ax.add_patch(Polygon(
            [project(*vertex) for vertex in face],
            facecolor=color, edgecolor=outline, linewidth=linewidth,
        ))


def dimension(ax, start, end, label, offset, text_offset):
    x1, y1 = project(*start)
    x2, y2 = project(*end)
    rotation = degrees(atan2(y2 - y1, x2 - x1))
    if rotation > 90:
        rotation -= 180
    ox, oy = offset
    for x, y in ((x1, y1), (x2, y2)):
        ax.plot((x, x + ox), (y, y + oy), color=edge, linewidth=0.55)
    ax.annotate(
        "", xy=(x2 + ox, y2 + oy), xytext=(x1 + ox, y1 + oy),
        arrowprops={"arrowstyle": "<->", "color": edge, "linewidth": 0.75,
                    "shrinkA": 0, "shrinkB": 0},
    )
    tx, ty = text_offset
    ax.text(
        (x1 + x2) / 2 + ox + tx, (y1 + y2) / 2 + oy + ty, label,
        ha="center", va="center", rotation=rotation, color="#35404b", fontsize=9,
    )


def border_dimension(ax, start, end, thickness, label_position):
    x1, y1 = project(*start)
    x2, y2 = project(*end)
    color = "#35404b"
    ax.plot((x1, x2), (y1, y2), color=color, linewidth=1.25)
    ax.annotate(
        f"{thickness:.2f} cm PTFE",
        xy=((x1 + x2) / 2, (y1 + y2) / 2), xytext=label_position,
        ha="center", va="center", fontsize=8, color=color,
        arrowprops={"arrowstyle": "-", "color": edge, "linewidth": 0.65,
                    "shrinkB": 0},
    )


def draw_layout(ax, layers, *, show_labels):
    pile_size = (depth, width, height)
    draw_box(ax, (0, 0, 0), pile_size, ("#edf0f3", "#f4f6f8", "#fafbfc"),
             "#b8c1cb", 0.75)

    # Column zero is nearest the beam. Layer zero is at the bottom.
    cells = [
        ((column, n - 1 - row_index, level), value)
        for level, layer in enumerate(layers)
        for row_index, row in enumerate(layer)
        for column, value in enumerate(row)
    ]
    # Paint back to front so nearer cubes occlude the ones behind them.
    cells.sort(key=lambda cell: sum(i * d for i, d in zip(cell[0], camera_depth)),
               reverse=True)
    transparent_faces = tuple(to_rgba(color, 0.035) for color in ptfe_faces)
    for (column, row, level), value in cells:
        origin = (x0 + column * a, y0 + row * a, z0 + level * a)
        if value == "1":
            draw_box(ax, origin, (a, a, a), active_faces, "#964007", 0.8)
        else:
            draw_box(ax, origin, (a, a, a), transparent_faces,
                     to_rgba("#647481", 0.055), 0.35)

    draw_box(ax, (0, 0, 0), pile_size, ("none",) * 3, "#737f8c", 0.95)
    if show_labels:
        dimension(ax, (0, 0, 0), (depth, 0, 0), f"{depth} cm", (1, -4), (1, -2))
        dimension(ax, (0, 0, 0), (0, width, 0), f"{width} cm", (-1, -4), (-1, -2))
        dimension(ax, (depth, 0, 0), (depth, 0, height), f"{height} cm",
                  (4, 0), (2, 0))
        ax.annotate(
            "Beam face", xy=project(0, width * 0.8, height * 0.55),
            xytext=(-30, 21), ha="left", va="center", fontsize=9, color="#35404b",
            arrowprops={"arrowstyle": "->", "color": edge, "linewidth": 0.75},
        )
        top = height - z0
        border_dimension(ax, (depth - x0, width - y0, top),
                         (depth, width - y0, top), x0, (8, 44))
        border_dimension(ax, (depth - x0, 0, top),
                         (depth - x0, y0, top), y0, (29, 38))
        border_dimension(ax, (x0, width - y0, top),
                         (x0, width - y0, height), z0, (-23, 38))
        ax.set_xlim(-31, 39)
        ax.set_ylim(-8, 47)
    else:
        left, _ = project(0, width, 0)
        _, top = project(depth, width, height)
        right, _ = project(depth, 0, 0)
        ax.set_xlim(left - 1, right + 1)
        ax.set_ylim(-1, top + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def render_layout(layers, output_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_layout(ax, layers, show_labels=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def render_overview(layouts, output_path):
    overview_counts = (1, 2, 3, 4, 5, 6, 8, 9)
    panels = []
    fig, ax = plt.subplots(figsize=(3, 2.5), layout="constrained")
    for count in overview_counts:
        ax.clear()
        draw_layout(ax, layouts[count], show_labels=False)
        with BytesIO() as buffer:
            fig.savefig(buffer, format="png", dpi=200, facecolor="white")
            buffer.seek(0)
            with Image.open(buffer) as rendered:
                panel = rendered.convert("RGB")
        white = Image.new("RGB", panel.size, "white")
        panels.append(panel.crop(ImageChops.difference(panel, white).getbbox()))
    plt.close(fig)

    rows, columns = 2, 4
    gutter, margin = 30, 20
    panel_width, panel_height = panels[0].size
    overview = Image.new("RGB", (
        columns * panel_width + (columns - 1) * gutter + 2 * margin,
        rows * panel_height + (rows - 1) * gutter + 2 * margin,
    ), "white")
    for index, panel in enumerate(panels):
        row, column = divmod(index, columns)
        overview.paste(panel, (
            margin + column * (panel_width + gutter),
            margin + row * (panel_height + gutter),
        ))
    overview.save(output_path, dpi=(200, 200))


if __name__ == "__main__":
    output_dir = Path(__file__).resolve().parent
    layouts = read_layouts(output_dir / "pile_layouts.txt")
    pitch_rows = ["Active cubes\tAverage pitch (cm)"]
    for count, layers in layouts.items():
        pitch = average_pitch(layers)
        pitch_cm = "N/A" if pitch is None else f"{pitch:.3f}"
        pitch_rows.append(f"{count}\t{pitch_cm}")
    pitch_table = "\n".join(pitch_rows) + "\n"
    print(pitch_table, end="")
    (output_dir / "pile_pitches.txt").write_text(
        "# Generated by pile_layouts.py\n"
        "# Mean 3D center-to-center distance to each active cube's nearest active neighbor.\n"
        + pitch_table,
        encoding="utf-8",
    )

    for count, layers in layouts.items():
        render_layout(layers, output_dir / f"cubes_{count}.png")
    render_overview(layouts, output_dir / "cubes_overview.png")
