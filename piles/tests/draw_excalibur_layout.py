#!/usr/bin/env python3
"""Edit the dimensions below, then run this script with Python and Pillow.

Writes excalibur_pile_layout.png and excalibur_pile_layout.pdf in the working
directory. Pillow renders the PNG. The PDF stores the same paths and text as
vector graphics. The drawing uses the modeled shielding envelope.
"""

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
PILE_DEPTH = 18.5
PILE_WIDTH = 36.0
PILE_HEIGHT = 30.0

OUTPUT_STEM = Path("excalibur_pile_layout")
PNG_DPI = 300

# Landscape A4 in PDF points. The drawing coordinates increase down and right.
PAGE_WIDTH = 842
PAGE_HEIGHT = 595
FONT_PATH = Path(__file__).resolve().parents[1] / "figures" / "fonts" / "arial.ttf"
INK = "#192b3b"
MUTED = "#536678"
GUIDE = "#8999a8"
RULE = "#ccd6df"
WHITE = "#ffffff"
SHIELD = ("#f2f5f8", "#dee6ed", "#d2dde7")
PILE = ("#e3eef7", "#c7def0", "#afcde5")


def pdf_color(color):
    rgb = bytes.fromhex(color.lstrip("#"))
    return " ".join(f"{channel / 255:.5f}" for channel in rgb)


def write_vector_pdf(path, operators):
    """Write one page with a standard Helvetica font and a vector content stream."""
    stream = "\n".join(operators).encode("ascii") + b"\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
         "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>").encode("ascii"),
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
        self.image = Image.new("RGB", self.pixel((PAGE_WIDTH, PAGE_HEIGHT)), WHITE)
        self.draw = ImageDraw.Draw(self.image)
        self.fonts = {}
        self.operators = ["1 j"]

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

    def polygon(self, points, fill, outline=None):
        pixels = [self.pixel(point) for point in points]
        self.draw.polygon(pixels, fill=fill)
        path = f"{self.pdf_point(points[0])} m "
        path += " ".join(f"{self.pdf_point(point)} l" for point in points[1:])
        if outline:
            width = 1.0
            self.draw.line(pixels + [pixels[0]], fill=outline,
                           width=round(width * self.pixel_scale), joint="curve")
            self.operators.append(f"{pdf_color(fill)} rg {pdf_color(outline)} RG {width} w {path} h B")
        else:
            self.operators.append(f"{pdf_color(fill)} rg {path} h f")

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
        write_vector_pdf(stem.with_suffix(".pdf"), self.operators)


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


def angled_view(sheet):
    azimuth, elevation = math.radians(12), math.radians(27)
    cos_azimuth, sin_azimuth = math.cos(azimuth), math.sin(azimuth)
    cos_elevation, sin_elevation = math.cos(elevation), math.sin(elevation)

    def project(point):
        x, y, z = point
        across = cos_azimuth * x - sin_azimuth * y
        toward_viewer = sin_azimuth * x + cos_azimuth * y
        return across, sin_elevation * toward_viewer - cos_elevation * z

    def visible_faces(x0, x1, width, height):
        y0, y1 = -width / 2, width / 2
        z0, z1 = -height / 2, height / 2
        return (
            [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
            [(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)],
            [(x1, y0, z1), (x1, y1, z1), (x1, y1, z0), (x1, y0, z0)],
        )

    # The mouth is x=0. The viewer is above the layout on its +X, +Y side.
    shield = visible_faces(-EXCALIBUR_LENGTH, 0, EXCALIBUR_WIDTH, EXCALIBUR_HEIGHT)
    pile = visible_faces(STANDOFF, STANDOFF + PILE_DEPTH, PILE_WIDTH, PILE_HEIGHT)
    projected = [project(point) for face in shield + pile for point in face]
    us, vs = zip(*projected)
    u_mid, v_mid = (min(us) + max(us)) / 2, (min(vs) + max(vs)) / 2
    scale = min(402 / (max(us) - min(us)), 191 / (max(vs) - min(vs)))

    def page_point(point):
        u, v = project(point)
        return 249 + (u - u_mid) * scale, 451 + (v - v_mid) * scale

    for face, fill in zip(shield, SHIELD):
        sheet.polygon([page_point(point) for point in face], fill, INK)
    half_width, half_height = MOUTH_WIDTH / 2, MOUTH_HEIGHT / 2
    mouth = [(0, -half_width, half_height), (0, half_width, half_height),
             (0, half_width, -half_height), (0, -half_width, -half_height)]
    sheet.polygon([page_point(point) for point in mouth], MUTED, INK)
    for face, fill in zip(pile, PILE):
        sheet.polygon([page_point(point) for point in face], fill, INK)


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
    sheet.text(486, 335, "Mouth detail", size=13)
    sheet.text(486, 349, "Y-Z at the mouth plane", size=9, color=MUTED)
    mouth_detail(sheet)
    sheet.text(28, 579, "Standoff runs from the mouth plane to the near pile face. Pile centered in Y and Z.",
               size=9, color=MUTED)
    return sheet


if __name__ == "__main__":
    make_drawing().save(OUTPUT_STEM)
