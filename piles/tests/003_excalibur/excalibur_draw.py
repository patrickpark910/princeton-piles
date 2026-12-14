#!/usr/bin/env python3
"""Draw the Excalibur layout, or pass --apertures for the collimator comparison.

Writes PNG and PDF files in the working directory, using the stem
excalibur_pile_layout or excalibur_apertures. The PDF stores paths and text
as vector graphics. Both drawings use the modeled shielding envelope.
"""

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# Dimensions in cm. X is along the beam, Y is width, and Z is height.
EXCALIBUR_WIDTH = 121.92
EXCALIBUR_LENGTH = 121.92
EXCALIBUR_HEIGHT = 81.28
MOUTH_WIDTH = 18.77
MOUTH_HEIGHT = 5.08
STANDOFF = 6.0
PILE_DEPTH = 28.4
PILE_WIDTH = 28.4
PILE_HEIGHT = 28.4

OUTPUT_STEM = Path("excalibur_pile_layout")
APERTURE_STEM = Path("excalibur_apertures")
PNG_DPI = 300

# Landscape A4 in PDF points. The drawing coordinates increase down and right.
PAGE_WIDTH = 842
PAGE_HEIGHT = 595
FONT_PATH = Path(__file__).resolve().parents[2] / "figures" / "fonts" / "arial.ttf"
INK = "#192b3b"
MUTED = "#536678"
GUIDE = "#8999a8"
RULE = "#ccd6df"
WHITE = "#ffffff"
SHIELD = ("#e2d2f5", "#d1b7ee", "#c4a5e6")
SHIELD_EDGE = "#a48ebd"
STEEL = ("#c9cbd0", "#e5e6e9")
STEEL_EDGE = "#838891"
GENERATOR = ("#9dd4f3", "#c7e9fa")
GENERATOR_EDGE = "#4985a5"
PILE = ("#e9f0ee", "#d4e1dc", "#bfcfc8")
TUBE_COLOR = "#126678"
APERTURE_COLOR = "#a45115"
APERTURE_FILL = "#f4cd9f"

# Internal geometry from excalibur.py.
GEN_TILT_DEG = 10.0
GEN_TARGET_Z = 12.561
SLIT_ANGLE_DEG = 17.5
STEEL_RADIUS = 40.0
STEEL_HALF_HEIGHT = 30.0
GENERATOR_RADIUS = 5.080
GENERATOR_ENDS = (1.8 - GEN_TARGET_Z, 64.29 - GEN_TARGET_Z)


def pdf_color(color):
    rgb = bytes.fromhex(color.lstrip("#"))
    return " ".join(f"{channel / 255:.5f}" for channel in rgb)


def write_vector_pdf(path, operators, opacities):
    """Write one page with a standard Helvetica font and a vector content stream."""
    stream = "\n".join(operators).encode("cp1252") + b"\n"
    graphics_states = " ".join(f"/A{value} << /Type /ExtGState /ca {value / 100:.2f} >>"
                               for value in sorted(opacities))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
         f"/Resources << /Font << /F1 4 0 R >> /ExtGState << {graphics_states} >> >> "
         "/Contents 5 0 R >>").encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")

    xref = len(pdf)
    count = len(objects) + 1
    pdf.extend(f"xref\n0 {count}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(f"trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    path.write_bytes(pdf)


class Sheet:
    """Draw each primitive in Pillow and in PDF page coordinates."""

    def __init__(self):
        self.pixel_scale = PNG_DPI / 72
        size = self.pixel((PAGE_WIDTH, PAGE_HEIGHT))
        self.image = Image.new("RGB", size, WHITE)
        self.draw = ImageDraw.Draw(self.image)
        self.fonts = {}
        self.opacities = set()
        self.operators = [f"1 j 1 1 1 rg 0 0 {PAGE_WIDTH} {PAGE_HEIGHT} re f"]

    def pixel(self, point):
        return tuple(round(coord * self.pixel_scale) for coord in point)

    def pdf_point(self, point):
        x, y = point
        return f"{x:.4f} {PAGE_HEIGHT - y:.4f}"

    def line(self, start, end, color=INK, width=0.65):
        self.draw.line([self.pixel(start), self.pixel(end)], fill=color,
                       width=max(1, round(width * self.pixel_scale)))
        self.operators.append(f"{pdf_color(color)} RG {width} w "
                              f"{self.pdf_point(start)} m {self.pdf_point(end)} l S")

    def line_strip(self, points, color=INK, width=0.65):
        for start, end in zip(points, points[1:]):
            self.line(start, end, color, width)

    def pdf_polygon(self, points):
        return f"{self.pdf_point(points[0])} m " + " ".join(
            f"{self.pdf_point(point)} l" for point in points[1:]) + " h"

    def polygon(self, points, fill, outline=None, *, opacity=100, hole=(), cutout=(), width=1.0):
        rings = (points, hole) if hole else (points,)
        pixel_rings = [[self.pixel(point) for point in ring] for ring in rings]
        stroke_width = max(1, round(width * self.pixel_scale))
        if hole or cutout or opacity < 100:
            xs, ys = zip(*pixel_rings[0])
            x0, y0 = min(xs) - stroke_width, min(ys) - stroke_width
            x1, y1 = max(xs) + stroke_width + 1, max(ys) + stroke_width + 1
            size = (x1 - x0, y1 - y0)
            bounds = (x0, y0, x1, y1)
            mask = Image.new("L", size)
            mask_draw = ImageDraw.Draw(mask)
            local_rings = [[(x - x0, y - y0) for x, y in ring] for ring in pixel_rings]
            for ring, value in zip(local_rings, (round(255 * opacity / 100), 0)):
                mask_draw.polygon(ring, fill=value)
            if cutout:
                local_cutout = [(x - x0, y - y0) for x, y in map(self.pixel, cutout)]
                mask_draw.polygon(local_cutout, fill=0)
            self.image.paste(fill, bounds, mask)
        else:
            self.draw.polygon(pixel_rings[0], fill=fill)

        path = " ".join(self.pdf_polygon(ring) for ring in rings)
        state = (f"0 0 {PAGE_WIDTH} {PAGE_HEIGHT} re {self.pdf_polygon(cutout)} W* n "
                 if cutout else "")
        if opacity < 100:
            self.opacities.add(opacity)
            state += f"/A{opacity} gs "
        if outline:
            if cutout:
                stroke = Image.new("L", size)
                stroke_draw = ImageDraw.Draw(stroke)
                for ring in local_rings:
                    stroke_draw.line(ring + ring[:1], fill=255, width=stroke_width, joint="curve")
                stroke_draw.polygon(local_cutout, fill=0)
                self.image.paste(outline, bounds, stroke)
            else:
                for ring in pixel_rings:
                    self.draw.line(ring + ring[:1], fill=outline, width=stroke_width, joint="curve")
            operation = f"{pdf_color(outline)} RG {width} w {path} B*"
        else:
            operation = f"{path} f*"
        self.operators.append(f"q {state}{pdf_color(fill)} rg {operation} Q")

    def text(self, x, baseline, words, size=10, align="left", color=INK, knockout=False):
        if size not in self.fonts:
            self.fonts[size] = ImageFont.truetype(str(FONT_PATH), round(size * self.pixel_scale))
        font = self.fonts[size]
        width = font.getlength(words) / self.pixel_scale
        x -= width * {"left": 0, "center": 0.5, "right": 1}[align]
        if knockout:
            self.polygon([(x - 2, baseline - size), (x + width + 2, baseline - size),
                          (x + width + 2, baseline + 1.5), (x - 2, baseline + 1.5)], WHITE)
        self.draw.text(self.pixel((x, baseline)), words, font=font, fill=color, anchor="ls")
        escaped = words.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.operators.append(f"{pdf_color(color)} rg BT /F1 {size} Tf "
                              f"1 0 0 1 {self.pdf_point((x, baseline))} Tm ({escaped}) Tj ET")

    def save(self, stem):
        self.image.save(stem.with_suffix(".png"), dpi=(PNG_DPI, PNG_DPI))
        write_vector_pdf(stem.with_suffix(".pdf"), self.operators, self.opacities)


def validate_dimensions():
    lengths = (EXCALIBUR_WIDTH, EXCALIBUR_LENGTH, EXCALIBUR_HEIGHT, MOUTH_WIDTH,
               MOUTH_HEIGHT, PILE_DEPTH, PILE_WIDTH, PILE_HEIGHT)
    if any(not math.isfinite(length) or length <= 0 for length in lengths):
        raise ValueError("All widths, lengths, depths, and heights must be finite and positive.")
    if not math.isfinite(STANDOFF) or STANDOFF < 0:
        raise ValueError("Standoff must be finite and nonnegative.")
    if MOUTH_WIDTH > EXCALIBUR_WIDTH or MOUTH_HEIGHT > EXCALIBUR_HEIGHT:
        raise ValueError("The mouth must fit within the Excalibur front face.")


def rectangle(sheet, left, top, right, bottom, fill):
    sheet.polygon([(left, top), (right, top), (right, bottom), (left, bottom)], fill, INK)


def centerline(sheet, start, end):
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    distance = math.hypot(dx, dy)
    for offset in range(0, math.ceil(distance), 17):
        for dash_start, dash_end in ((offset, offset + 9), (offset + 12, offset + 14)):
            if dash_start < distance:
                dash_end = min(dash_end, distance)
                sheet.line((x + dx * dash_start / distance, y + dy * dash_start / distance),
                           (x + dx * dash_end / distance, y + dy * dash_end / distance), GUIDE, 0.5)


def arrowhead(sheet, x, y, dx, dy):
    base_x, base_y = x + 5 * dx, y + 5 * dy
    sheet.polygon([(x, y), (base_x - 1.7 * dy, base_y + 1.7 * dx),
                   (base_x + 1.7 * dy, base_y - 1.7 * dx)], INK)


def horizontal_dimension(sheet, left, right, y, left_edge, right_edge, label):
    for x, edge in ((left, left_edge), (right, right_edge)):
        direction = math.copysign(1, y - edge)
        sheet.line((x, edge + 2 * direction), (x, y + 3 * direction), GUIDE, 0.45)
    outside = right - left < 16
    direction = -1 if outside else 1
    extra = 7 if outside else 0
    sheet.line((left - extra, y), (right + extra, y))
    arrowhead(sheet, left, y, direction, 0)
    arrowhead(sheet, right, y, -direction, 0)
    sheet.text((left + right) / 2, y - 4, label, align="center", knockout=True)


def vertical_dimension(sheet, top, bottom, x, edge_x, label):
    side = -1 if x < edge_x else 1
    for y in (top, bottom):
        sheet.line((edge_x + 2 * side, y), (x + 3 * side, y), GUIDE, 0.45)
    outside = bottom - top < 16
    direction = -1 if outside else 1
    extra = 7 if outside else 0
    sheet.line((x, top - extra), (x, bottom + extra))
    arrowhead(sheet, x, top, 0, direction)
    arrowhead(sheet, x, bottom, 0, -direction)
    sheet.text(x + 5 * side, (top + bottom) / 2 + 3, label, align="right" if side < 0 else "left")


def projection(sheet, center_x, scale, shield_span, pile_span, mouth_span, plan=False):
    length = EXCALIBUR_LENGTH * scale
    gap, depth = STANDOFF * scale, PILE_DEPTH * scale
    left = center_x - (length + gap + depth) / 2
    mouth_x = left + length
    pile_x = mouth_x + gap
    right = pile_x + depth
    axis_y = 190
    shield_top = axis_y - shield_span * scale / 2
    shield_bottom = axis_y + shield_span * scale / 2
    pile_top = axis_y - pile_span * scale / 2
    pile_bottom = axis_y + pile_span * scale / 2

    rectangle(sheet, left, shield_top, mouth_x, shield_bottom, SHIELD[0])
    rectangle(sheet, pile_x, pile_top, right, pile_bottom, PILE[0])
    centerline(sheet, (left - 10, axis_y), (right + 10, axis_y))
    opening = mouth_span * scale / 2
    sheet.line((mouth_x, axis_y - opening), (mouth_x, axis_y + opening), MUTED, 2.2)
    if length >= 53 and shield_bottom - shield_top >= 28:
        sheet.text((left + mouth_x) / 2, axis_y - 8, "Excalibur", size=11, align="center")
    sheet.text((pile_x + right) / 2, pile_top - 5, "Pile", size=9, align="center")
    sheet.line((mouth_x, shield_top - 5), (mouth_x, shield_top), GUIDE, 0.5)
    vertical_dimension(sheet, shield_top, shield_bottom, left - 12, left, f"{shield_span:g}")
    vertical_dimension(sheet, pile_top, pile_bottom, right + 12, right, f"{pile_span:g}")

    if plan:
        horizontal_dimension(sheet, left, mouth_x, 116, shield_top, shield_top, f"{EXCALIBUR_LENGTH:g}")
        horizontal_dimension(sheet, mouth_x, pile_x, 294, shield_bottom, pile_bottom, f"Standoff {STANDOFF:g}")
        horizontal_dimension(sheet, pile_x, right, 270, pile_bottom, pile_bottom, f"Depth {PILE_DEPTH:g}")


def mouth_detail(sheet):
    scale = min(206 / MOUTH_WIDTH, 104 / MOUTH_HEIGHT)
    half_width, half_height = MOUTH_WIDTH * scale / 2, MOUTH_HEIGHT * scale / 2
    x, y = 650, 457
    left, right = x - half_width, x + half_width
    top, bottom = y - half_height, y + half_height
    rectangle(sheet, left, top, right, bottom, SHIELD[0])
    centerline(sheet, (left - 9, y), (right + 9, y))
    centerline(sheet, (x, top - 9), (x, bottom + 9))
    horizontal_dimension(sheet, left, right, top - 17, top, top, f"{MOUTH_WIDTH:g}")
    vertical_dimension(sheet, top, bottom, right + 16, right, f"{MOUTH_HEIGHT:g}")


def box_faces(x0, x1, y0, y1, z0, z1):
    floor = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]
    roof = [(x, y, z1) for x, y, _ in floor]
    sides = [[floor[i - 1], floor[i], roof[i], roof[i - 1]] for i in range(4)]
    return (floor, sides[0], sides[1]), (roof, sides[3], sides[2])


def shield_faces():
    half_length = EXCALIBUR_LENGTH / 2
    half_width = EXCALIBUR_WIDTH / 2
    half_height = EXCALIBUR_HEIGHT / 2
    return box_faces(-half_length, half_length, -half_width, half_width, -half_height, half_height)


def angled_view(sheet):
    azimuth, elevation = math.radians(12), math.radians(27)
    cos_azimuth, sin_azimuth = math.cos(azimuth), math.sin(azimuth)
    cos_elevation, sin_elevation = math.cos(elevation), math.sin(elevation)

    def project(point):
        x, y, z = point
        across = cos_azimuth * x - sin_azimuth * y
        toward_viewer = sin_azimuth * x + cos_azimuth * y
        return across, sin_elevation * toward_viewer - cos_elevation * z

    front = EXCALIBUR_LENGTH / 2
    _, shield = shield_faces()
    _, pile = box_faces(front + STANDOFF, front + STANDOFF + PILE_DEPTH,
                        -PILE_WIDTH / 2, PILE_WIDTH / 2, -PILE_HEIGHT / 2, PILE_HEIGHT / 2)
    projected = [project(point) for face in shield + pile for point in face]
    us, vs = zip(*projected)
    u_mid, v_mid = (min(us) + max(us)) / 2, (min(vs) + max(vs)) / 2
    scale = min(402 / (max(us) - min(us)), 191 / (max(vs) - min(vs)))

    def page_point(point):
        u, v = project(point)
        return 249 + (u - u_mid) * scale, 451 + (v - v_mid) * scale

    draw_shield_assembly(sheet, page_point, MOUTH_HEIGHT)
    for face, fill in zip(pile, PILE):
        sheet.polygon([page_point(point) for point in face], fill, MUTED, width=0.65)


def material_key(sheet, x, y):
    for offset, label, fill, edge in ((0, "Borated polyethylene", SHIELD[1], SHIELD_EDGE),
                                      (122, "Steel", STEEL[0], STEEL_EDGE),
                                      (173, "DT generator", GENERATOR[0], GENERATOR_EDGE)):
        left = x + offset
        sheet.polygon([(left, y - 7), (left + 9, y - 7), (left + 9, y), (left, y)],
                      fill, edge, width=0.55)
        sheet.text(left + 14, y, label, size=9)


def make_drawing():
    validate_dimensions()
    sheet = Sheet()
    sheet.text(28, 43, "Excalibur and Pile B", size=25)
    sheet.text(28, 61, "General arrangement", size=10, color=MUTED)
    sheet.text(814, 61, "Dimensions in cm", size=10, align="right", color=MUTED)
    for y in (73, 310, 561):
        sheet.line((28, y), (814, y), RULE)

    sheet.text(28, 94, "Plan", size=13)
    sheet.text(28, 108, "X-Y", size=9, color=MUTED)
    sheet.text(447, 94, "Side elevation", size=13)
    sheet.text(447, 108, "X-Z", size=9, color=MUTED)

    span = max(EXCALIBUR_WIDTH, EXCALIBUR_HEIGHT, PILE_WIDTH, PILE_HEIGHT)
    scale = min(260 / (EXCALIBUR_LENGTH + STANDOFF + PILE_DEPTH), 118 / span)
    projection(sheet, 219, scale, EXCALIBUR_WIDTH, PILE_WIDTH, MOUTH_WIDTH, plan=True)
    projection(sheet, 634, scale, EXCALIBUR_HEIGHT, PILE_HEIGHT, MOUTH_HEIGHT)

    sheet.text(28, 335, "Angled view", size=13)
    sheet.text(28, 349, "Axonometric", size=9, color=MUTED)
    angled_view(sheet)
    material_key(sheet, 28, 553)
    sheet.text(486, 335, "Mouth detail", size=13)
    sheet.text(486, 349, "Y-Z at the mouth plane", size=9, color=MUTED)
    mouth_detail(sheet)
    sheet.text(28, 579, "Standoff runs from the mouth plane to the near pile face. Pile centered in Y and Z.",
               size=9, color=MUTED)
    return sheet


def make_aperture_drawing():
    validate_dimensions()
    sheet = Sheet()
    sheet.text(28, 43, "Excalibur collimator apertures", size=25)
    sheet.text(28, 63, "Dimetric view through the shielding envelope", size=10, color=MUTED)
    material_key(sheet, 568, 63)
    sheet.line((28, 76), (814, 76), RULE)

    azimuth = math.radians(58)
    # Equal viewing-direction components along X and Z give equal foreshortening.
    elevation = math.atan(math.sin(azimuth))

    def project(point):
        x, y, z = point
        u = math.cos(azimuth) * x - math.sin(azimuth) * y
        v = math.sin(elevation) * (math.sin(azimuth) * x + math.cos(azimuth) * y)
        return u, v - math.cos(elevation) * z

    front = EXCALIBUR_LENGTH / 2
    projected_width = EXCALIBUR_LENGTH * math.cos(azimuth) + EXCALIBUR_WIDTH * math.sin(azimuth)
    scale = 270 / projected_width
    half_width = front * math.tan(math.radians(SLIT_ANGLE_DEG / 2))

    slit_top_z = MOUTH_HEIGHT / 2
    for center_x, mode, height in ((222, "coll1", MOUTH_HEIGHT), (620, "coll2", 8.00)):
        def page_point(point):
            u, v = project(point)
            return center_x + u * scale, 241 + v * scale

        sheet.text(center_x - 135, 111, mode, size=16)
        draw_shield_assembly(sheet, page_point, height, show_tube_cutaway=True)
        slit_bottom_z = slit_top_z - height
        tx, ty = page_point((0, 0, 0))
        sheet.polygon([(tx - 1.6, ty), (tx, ty - 1.6), (tx + 1.6, ty), (tx, ty + 1.6)], INK)
        sheet.line((tx - 2.5, ty - 0.8), (tx - 27, ty - 9), INK, 0.55)
        sheet.text(tx - 30, ty - 7, "DT target", size=9, align="right")
        mouth = page_point((front, 0, slit_bottom_z))
        sheet.line(mouth, (mouth[0], 387), APERTURE_COLOR, 0.8)
        sheet.text(mouth[0], 402, f"{2 * half_width:.2f} × {height:.2f} cm",
                   size=12, align="center", color=APERTURE_COLOR)

    sheet.line((28, 424), (814, 424), RULE)
    draw_angle_details(sheet)
    return sheet


def draw_cylinder(sheet, project, lower, upper, colors, edge, opacity, *, cap=True, cutout=()):
    lower, upper = [project(point) for point in lower], [project(point) for point in upper]
    dx, dy = upper[0][0] - lower[0][0], upper[0][1] - lower[0][1]
    offsets = [dx * y - dy * x for x, y in upper]
    first, last = sorted((offsets.index(min(offsets)), offsets.index(max(offsets))))
    arcs = (list(range(first, last + 1)),
            list(range(first, -1, -1)) + list(range(len(upper) - 1, last - 1, -1)))
    # The arc toward the projected lower end borders the visible cylinder wall.
    def depth(arc):
        return sum(dx * upper[i][0] + dy * upper[i][1] for i in arc) / len(arc)

    near, far = sorted(arcs, key=depth)
    upper_edge = near if cap else far
    wall = [lower[i] for i in near] + [upper[i] for i in reversed(upper_edge)]
    sheet.polygon(wall, colors[0], edge, opacity=opacity, cutout=cutout, width=0.65)
    if cap:
        sheet.polygon(upper, colors[1], edge, opacity=opacity, width=0.65)


def draw_shield_assembly(sheet, project, slit_height, *, show_tube_cutaway=False):
    """Render the material envelopes and the aperture as a translucent assembly."""
    rear_faces, front_faces = shield_faces()
    for face in rear_faces:
        sheet.polygon([project(point) for point in face], SHIELD[0], SHIELD_EDGE,
                      opacity=13, width=0.55)

    angles = [step * math.tau / 64 for step in range(64)]
    steel_rim = [(STEEL_RADIUS * math.cos(angle), STEEL_RADIUS * math.sin(angle)) for angle in angles]
    steel_bottom = [(x, y, -STEEL_HALF_HEIGHT) for x, y in steel_rim]
    steel_top = [(x, y, STEEL_HALF_HEIGHT) for x, y in steel_rim]
    draw_cylinder(sheet, project, steel_bottom, steel_top, STEEL, STEEL_EDGE, 77)

    front = EXCALIBUR_LENGTH / 2
    half_width = front * math.tan(math.radians(SLIT_ANGLE_DEG / 2))
    top_z = MOUTH_HEIGHT / 2
    bottom_z = top_z - slit_height
    slit_floor, slit_roof = ([(0, 0, z), (front, -half_width, z), (front, half_width, z)]
                            for z in (bottom_z, top_z))
    mouth = [slit_floor[1], slit_floor[2], slit_roof[2], slit_roof[1]]
    slit_side = [slit_floor[0], slit_floor[2], slit_roof[2], slit_roof[0]]
    for face in (slit_roof, slit_side, mouth):
        sheet.polygon([project(point) for point in face], APERTURE_FILL, APERTURE_COLOR,
                      opacity=43, width=0.6)

    tilt = math.radians(GEN_TILT_DEG)
    sine, cosine = math.sin(tilt), math.cos(tilt)
    generator_rim = [(GENERATOR_RADIUS * math.cos(angle), GENERATOR_RADIUS * math.sin(angle))
                     for angle in angles]
    generator_rings = []
    # Split the tilted housing where it crosses the roof so the exposed end
    # can be drawn after the polyethylene.
    for end in (GENERATOR_ENDS[0], None, GENERATOR_ENDS[1]):
        ring = []
        for radial, y in generator_rim:
            offset = (EXCALIBUR_HEIGHT / 2 - radial * sine) / cosine if end is None else end
            ring.append((-offset * sine + radial * cosine, y, offset * cosine + radial * sine))
        generator_rings.append(ring)
    lower, at_roof, upper = generator_rings
    tube_cutout = ()
    if show_tube_cutaway:
        # With the dimetric camera above the +X, +Y sides, these five points
        # trace the silhouette of the roof, near wall and mouth of the opening.
        tube_cutout = [project(point) for point in
                       (slit_roof[0], slit_roof[1], *slit_floor[1:], slit_floor[0])]
    draw_cylinder(sheet, project, lower, at_roof, GENERATOR, GENERATOR_EDGE, 88,
                  cap=False, cutout=tube_cutout)

    for face, fill in zip(front_faces[:2], SHIELD):
        sheet.polygon([project(point) for point in face], fill, SHIELD_EDGE, opacity=31, width=0.7)
    sheet.polygon([project(point) for point in front_faces[2]], SHIELD[2], SHIELD_EDGE,
                  opacity=31, hole=[project(point) for point in mouth], width=0.7)
    draw_cylinder(sheet, project, at_roof, upper, GENERATOR, GENERATOR_EDGE, 88)


def draw_angle_details(sheet):
    sheet.text(28, 451, "DT generator tube · X–Z elevation", size=12, color=TUBE_COLOR)
    gx, gy = 104, 556
    tilt = math.radians(GEN_TILT_DEG)
    centerline(sheet, (gx, gy), (gx, gy - 82))
    sheet.line((gx, gy), (gx - 82 * math.sin(tilt), gy - 82 * math.cos(tilt)),
               TUBE_COLOR, 1.4)
    sheet.line_strip([(gx - 65 * math.sin(tilt * i / 12),
                       gy - 65 * math.cos(tilt * i / 12)) for i in range(13)], TUBE_COLOR)
    sheet.text(gx + 7, 482, "+Z", size=9, color=MUTED)
    sheet.text(145, 510, f"{GEN_TILT_DEG:g}° from vertical toward -X", size=11, color=TUBE_COLOR)

    sheet.text(445, 451, "Aperture opening · X–Y plan", size=12, color=APERTURE_COLOR)
    ax, ay = 466, 517
    half_angle = math.radians(SLIT_ANGLE_DEG / 2)
    centerline(sheet, (ax, ay), (ax + 174, ay))
    for sign in (-1, 1):
        sheet.line((ax, ay), (ax + 159, ay + sign * 159 * math.tan(half_angle)),
                   APERTURE_COLOR, 1.2)
    sheet.line_strip([(ax + 125 * math.cos(half_angle * i / 12),
                       ay + 125 * math.sin(half_angle * i / 12)) for i in range(-12, 13)],
                     APERTURE_COLOR)
    sheet.text(ax + 178, ay + 3, "+X", size=9, color=MUTED)
    sheet.text(683, 511, f"{SLIT_ANGLE_DEG:g}° included angle", size=11, color=APERTURE_COLOR)
    sheet.text(683, 528, f"±{SLIT_ANGLE_DEG / 2:g}° from beam axis", size=9, color=MUTED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apertures", action="store_true", help="Draw the two aperture variants")
    args = parser.parse_args()
    if args.apertures:
        make_aperture_drawing().save(APERTURE_STEM)
    else:
        make_drawing().save(OUTPUT_STEM)
