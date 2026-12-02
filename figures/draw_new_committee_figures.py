"""Build the three committee additions from the author's local inputs.

Usage: python draw_new_committee_figures.py --project-root PROJECT --output FIGURES
Dependencies: Python 3.10+, NumPy, rasterio, pyproj, Pillow, Matplotlib (font
lookup), Times New Roman and Inkscape. No network access is required. Optional
--evaluation-root and --human-results select the two raster input roots directly.
Use --scores-only to recompute counts without graphics, or --report FILE for a
source manifest with all 16 F1 scores, pixel counts and native class-array hashes.

Figure A compares the EMS reference, specified CD, Gemini ReAct r2 and improved
human KI. Panel (e) compares correctness wherever both maps give a binary class.
Figure B presents all 16 scored Harris maps in the committee's specified order.
Figure C follows the two code-correctness phases in the committee revision and
its Round A counts (manuscript Table 11). Phase frames use the Fig. 2 palette.
All figures are 6.3 inches wide. Raster maps retain their native indexed pixels
inside SVG and PDF; all cartography, diagram geometry and text are vector.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

from matplotlib import font_manager
from PIL import Image

from committee_harris_evidence import COLORS, Evidence, GeographicFrame, MapImage, load_evidence, sources


WIDTH = 453.6  # 6.3 in × 72 pt/in
FONT = "Times New Roman"
INK, MUTED, EDGE = "#263747", "#5D6872", "#AAB2BA"
MILE_KM = 1.609344
INSET_SIDE_KM = 8
INSET_LABEL = "Insets span 8 × 8 km (4.97 × 4.97 mi)."
SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", XLINK)


def fmt(value):
    if isinstance(value, (int, float)):
        return f"{value:.5f}".rstrip("0").rstrip(".") or "0"
    return str(value)


def element(parent, tag, **attributes):
    return ET.SubElement(parent, f"{{{SVG}}}{tag}", {
        name.replace("_", "-"): fmt(value) for name, value in attributes.items() if value is not None
    })


class Canvas:
    def __init__(self, height, title, description):
        self.height = height
        self.root = ET.Element(f"{{{SVG}}}svg", {
            "version": "1.1", "width": "6.3in", "height": f"{height / 72:.9f}in",
            "viewBox": f"0 0 {WIDTH} {height}", "font-family": FONT,
        })
        element(self.root, "title").text = title
        element(self.root, "desc").text = description
        self.defs = element(self.root, "defs")
        self.rect(self.root, 0, 0, WIDTH, height, "white")

    @staticmethod
    def rect(parent, x, y, w, h, fill="none", stroke=None, weight=None, radius=None, **extra):
        return element(parent, "rect", x=x, y=y, width=w, height=h, fill=fill, stroke=stroke,
                       stroke_width=weight, rx=radius, **extra)

    @staticmethod
    def line(parent, x1, y1, x2, y2, color=INK, weight=.6, **extra):
        return element(parent, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color,
                       stroke_width=weight, **extra)

    @staticmethod
    def text(parent, x, y, content, size=8, *, color=INK, weight=None, anchor=None,
             italic=False, halo=False, rotate=None):
        return_value = element(parent, "text", x=x, y=y, fill=color, font_family=FONT, font_size=size,
                               font_weight=weight, font_style="italic" if italic else None,
                               text_anchor=anchor, transform=f"rotate({rotate} {x} {y})" if rotate else None,
                               style="paint-order:stroke fill;stroke:white;stroke-width:1.5;stroke-linejoin:round" if halo else None)
        return_value.text = content
        return return_value

    @staticmethod
    def image(parent, data, x, y, w, h, identifier):
        item = element(parent, "image", id=identifier, x=x, y=y, width=w, height=h,
                       preserveAspectRatio="none", style="image-rendering:optimizeSpeed")
        item.set(f"{{{XLINK}}}href", data)

    def write(self, target):
        ET.ElementTree(self.root).write(target, encoding="utf-8", xml_declaration=True)


def arrow(canvas, parent, x1, y1, x2, y2, color, head=3.5, weight=.9):
    length = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    bx, by = x2 - ux * head, y2 - uy * head
    wing = head * .47
    canvas.line(parent, x1, y1, bx, by, color, weight)
    points = ((x2, y2), (bx - uy * wing, by + ux * wing), (bx + uy * wing, by - ux * wing))
    element(parent, "polygon", points=" ".join(f"{x:.4f},{y:.4f}" for x, y in points), fill=color)


def dual_scale(canvas, parent, x, y, points_per_km, miles, *, inset=False, large=False):
    # The continuous bar and both end ticks describe one physical distance;
    # the lower end label is rounded only after conversion from integer miles.
    endpoint = x + miles * MILE_KM * points_per_km
    size = (5.6 if inset else 6.25) if not large else (6.75 if inset else 7.2)
    tick = 1.15 if not large else 1.55
    width = .68 if not large else .85
    group = element(parent, "g", aria_label=f"0 to {miles} miles, 0 to {miles * MILE_KM:.2f} kilometres")
    for color, stroke in (("white", width + 1.65), (INK, width)):
        canvas.line(group, x, y, endpoint, y, color, stroke)
        for xx in (x, endpoint):
            canvas.line(group, xx, y - tick, xx, y + tick, color, stroke)
    for baseline, label in ((y - tick - 1.05, f"{miles} mi"), (y + size + .15, f"{miles * MILE_KM:.2f} km")):
        canvas.text(group, x, baseline, "0", size, anchor="middle", halo=True)
        canvas.text(group, endpoint, baseline, label, size, anchor="middle", halo=True)


def map_panel(canvas, geometry, image: MapImage, label, x, y, size, *, label_lon, label_lat):
    group = element(canvas.root, "g", id=f"panel-{label}")
    canvas.image(group, image.full, x, y, size, size, f"{label}-native-4096")
    scale = size / (geometry.east - geometry.west)

    def px(value):
        return x + (value - geometry.west) * scale

    def py(value):
        return y + (geometry.north - value) * scale

    clip = element(canvas.defs, "clipPath", id=f"clip-{label}")
    canvas.rect(clip, x, y, size, size)
    grid = element(group, "g", clip_path=f"url(#clip-{label})", fill="none", stroke="#8495A1",
                   stroke_width=.35, stroke_opacity=.28, stroke_dasharray="1.05 1.05")
    for projected_x, projected_y in geometry.graticules:
        points = " ".join(f"{px(xx / 1000):.3f},{py(yy / 1000):.3f}" for xx, yy in zip(projected_x, projected_y))
        element(grid, "polyline", points=points)
    big = size > 130
    font = 7.45 if big else 6.85
    for value, position in geometry.lon:
        xx = px(position)
        canvas.line(group, xx, y + size, xx, y + size + 2.0, MUTED, .54)
        if label_lon:
            canvas.text(group, xx, y + size + 2.0 + font, f"{abs(value):.1f}°W", font, anchor="middle", color=MUTED)
    for value, position in geometry.lat:
        yy = py(position)
        canvas.line(group, x - 2.0, yy, x, yy, MUTED, .54)
        if label_lat:
            canvas.text(group, x - 3.2, yy + font * .32, f"{value:.1f}°N", font, anchor="end", color=MUTED)
    canvas.rect(group, x, y, size, size, stroke=EDGE, weight=.65)

    north_dx, north_dy = geometry.north_vector
    tx, ty = x + (.91 + north_dx) * size, y + (.17 - north_dy) * size
    arrow(canvas, group, x + .91 * size, y + .17 * size, tx, ty, INK,
          head=3.8 if big else 2.9, weight=.75 if big else .65)
    canvas.text(group, tx, ty - size * .018, "N", 8.0 if big else 6.8, anchor="middle", halo=True)
    dual_scale(canvas, group, x + 2 * scale, y + size - max(2.5 * scale, 8.5), scale, 5, large=big)

    # Same 8 km-square source rectangle and [0.035, 0.64, 0.32, 0.32]
    # inset placement as Fig. 13; SVG coordinates start at the top left.
    canvas.rect(group, x + 30 * scale, y + size - 16 * scale, INSET_SIDE_KM * scale,
                INSET_SIDE_KM * scale, stroke=INK, weight=.70 if big else .54)
    ix, iy, isize = x + .035 * size, y + .04 * size, .32 * size
    canvas.image(group, image.inset, ix, iy, isize, isize, f"{label}-inset-native-800")
    canvas.rect(group, ix, iy, isize, isize, stroke=INK, weight=.65 if big else .5)
    dual_scale(canvas, group, ix + 2.4, iy + isize - (9.0 if big else 7.65),
               isize / INSET_SIDE_KM, 2, inset=True, large=big)


def swatch(canvas, group, x, baseline, color_code, label, size=8.3):
    h = 6.2
    canvas.rect(group, x, baseline - h + .65, 10.1, h, COLORS[color_code],
                EDGE if color_code in (0, 1) else None, .58)
    canvas.text(group, x + 14.1, baseline, label, size)


AGREEMENT = [(2, "Flood / true positive"), (3, "False positive"), (4, "False negative"),
             (1, "Non-flood / true negative")]
SHARED = [(6, "Permanent water (excluded)"), (5, "Other unknown / unscored"), (0, "Outside county")]
DIFFERENCE = [(2, "Only the agent map is correct"), (3, "Only the specified CD map is correct"),
              (1, "Same correctness")]


def row_geometry():
    left, right, gap = 36.5, 5.2, 8.9
    side = (WIDTH - left - right - 3 * gap) / 4
    return [left + i * (side + gap) for i in range(4)], side


def figure_a(evidence: Evidence):
    canvas = Canvas(363, "Harris County result maps", "EMS reference, agreement of three maps, and paired correctness differences.")
    geometry = GeographicFrame(evidence.extent)
    xs, side = row_geometry()
    top = 29.2
    titles = [("ems", "EMS reference", "EMSR229 MONIT01"), ("cd", "Specified CD", ""),
              ("ge2", "Gemini ReAct r2", ""), ("human_ki", "Improved human KI", "")]
    for idx, (key, title, detail) in enumerate(titles):
        letter, x = chr(97 + idx), xs[idx]
        canvas.text(canvas.root, x, 11.4, f"({letter}) {title}", 8.35, weight="bold")
        second = detail or f"F1 = {evidence.report['maps'][key]['f1']:.3f}"
        canvas.text(canvas.root, x, 21.5, second, 7.65)
        map_panel(canvas, geometry, evidence.maps[key], letter, x, top, side, label_lon=True, label_lat=idx == 0)
    canvas.text(canvas.root, 9.65, top + side / 2, "Latitude", 8.0, anchor="middle", rotate=-90)
    canvas.text(canvas.root, (xs[0] + xs[-1] + side) / 2, top + side + 19, "Longitude", 8.0, anchor="middle")

    x, y, big_side = xs[0], 166.5, 174.8
    canvas.text(canvas.root, x, y - 6.8, "(e) Agent versus specified CD", 9.2, weight="bold")
    map_panel(canvas, geometry, evidence.maps["difference"], "e", x, y, big_side, label_lon=True, label_lat=True)
    canvas.text(canvas.root, 9.65, y + big_side / 2, "Latitude", 8.3, anchor="middle", rotate=-90)
    canvas.text(canvas.root, x + big_side / 2, y + big_side + 19.5, "Longitude", 8.3, anchor="middle")

    labels = element(canvas.root, "g", id="legend")
    left = 227.0
    canvas.text(labels, left, 167.9, "Harris County, Texas", 10.3, weight="bold")
    canvas.line(labels, left, 172.6, 448.4, 172.6, EDGE, .55)
    blocks = [("EMS reference and agreement (a–d)", AGREEMENT),
              ("Correctness difference (e)", DIFFERENCE), ("All panels", SHARED)]
    base = 185.0
    for heading, items in blocks:
        canvas.text(labels, left, base, heading, 8.65, weight="bold")
        for i, (code, title) in enumerate(items):
            swatch(canvas, labels, left + .2, base + (i + 1) * 10.8, code, title, 8.1)
        base += (len(items) + 1) * 10.8 + 4.3
    canvas.text(labels, left, 345.7, INSET_LABEL, 7.45, color=MUTED)
    canvas.text(labels, left, 355.4, "Panel (e) compares pixels classified by both maps.", 7.45, color=MUTED)
    return canvas


def figure_b(evidence: Evidence):
    canvas = Canvas(568, "All 16 scored Harris County maps", "Agreement with EMS for three specified methods, ten agent maps and three human maps.")
    geometry = GeographicFrame(evidence.extent)
    xs, side = row_geometry()
    top, row_pitch = 25.7, 121.8
    for idx, source in enumerate(sources()):
        row, col = divmod(idx, 4)
        x, y = xs[col], top + row * row_pitch
        letter = chr(97 + idx)
        canvas.text(canvas.root, x, y - 14.3, f"({letter}) {source.title}", 8.15, weight="bold")
        score = f"F1 = {evidence.report['maps'][source.key]['f1']:.3f}"
        if source.key == "bo":
            score += " (no classified pixels)"
        canvas.text(canvas.root, x, y - 4.7, score, 7.0 if source.key == "bo" else 7.45)
        map_panel(canvas, geometry, evidence.maps[source.key], letter, x, y, side,
                  label_lon=row == 3, label_lat=col == 0)
    grid_bottom = top + 3 * row_pitch + side
    canvas.text(canvas.root, 9.65, (top + grid_bottom) / 2, "Latitude", 8.25, anchor="middle", rotate=-90)
    canvas.text(canvas.root, (xs[0] + xs[-1] + side) / 2, grid_bottom + 19.5, "Longitude", 8.25, anchor="middle")
    labels = element(canvas.root, "g", id="legend")
    y = grid_bottom + 33.0
    canvas.text(labels, xs[0], y, "Harris County, Texas", 9.55, weight="bold")
    canvas.line(labels, xs[0], y + 4.1, WIDTH - 5.2, y + 4.1, EDGE, .55)
    legend_cols = (xs[0], 171, 312)
    for idx, (code, title) in enumerate(AGREEMENT + SHARED):
        row, col = divmod(idx, 3)
        swatch(canvas, labels, legend_cols[col], y + 15.2 + 11.55 * row, code, title, 8.05)
    canvas.text(labels, legend_cols[1], y + 38.3, INSET_LABEL, 7.65, color=MUTED)
    return canvas


def figure_c():
    canvas = Canvas(165, "Two phases of code-correctness evaluation", "Round A: 360 runs entered, 339 passed automated checks and 301 passed human method review (83.6%).")
    root = canvas.root
    blue, pale_blue = "#2D83AD", "#F1F8FC"
    green, pale_green = "#478768", "#F2F8F4"
    neutral = "#92989D"
    x_in, w_in = 3.0, 59.0
    x_one, w_one = 75.0, 124.5
    x_two, w_two = 212.5, 161.0
    x_out, w_out = 386.5, 64.0
    cy = 67.5

    def centered_lines(group, cx, first, lines, font, spacing, **kwargs):
        for i, line in enumerate(lines):
            canvas.text(group, cx, first + i * spacing, line, font, anchor="middle", **kwargs)

    def terminal(name, x, width, lines):
        g = element(root, "g", id=name)
        canvas.rect(g, x, cy - 20, width, 40, "white", neutral, .9, 3.4)
        first_line = cy + 2.95 - (len(lines) - 1) * 5.35
        centered_lines(g, x + width / 2, first_line, lines, 9.0, 10.7)

    terminal("input-program", x_in, w_in, ("Program", "written by", "the agent"))
    terminal("strict-success", x_out, w_out, ("Strict success",))
    for x1, x2 in ((x_in + w_in, x_one), (x_one + w_one, x_two), (x_two + w_two, x_out)):
        arrow(canvas, root, x1 + 1.1, cy, x2 - 1.25, cy, neutral, 3.9, .9)

    def phase(name, x, width, color, fill, heading, subtitle):
        g = element(root, "g", id=name)
        canvas.rect(g, x, 4.0, width, 121.5, fill, color, .85, 3.8)
        canvas.text(g, x + width / 2, 17.5, heading, 9.35, color=color, weight="bold", anchor="middle")
        canvas.text(g, x + width / 2, 28.4, subtitle, 8.4, color=color, anchor="middle")
        return g

    one = phase("phase-1", x_one, w_one, blue, pale_blue, "Phase 1: Automated checks", "(by programs)")
    checks = (("Public checks",), ("Comparison with the", "reference program"), ("Hidden tests",), ("Data-flow check",))
    row_y = 34.6
    for lines in checks:
        h = 24.0 if len(lines) == 2 else 16.3
        canvas.rect(one, x_one + 5.0, row_y, w_one - 10, h, "white", blue, .61, 2.6)
        first = row_y + h / 2 + 2.85 - (len(lines) - 1) * 4.5
        centered_lines(one, x_one + w_one / 2, first, lines, 8.65, 9.0)
        row_y += h + 3.45

    two = phase("phase-2", x_two, w_two, green, pale_green, "Phase 2: Method review", "(by a human reviewer)")
    canvas.rect(two, x_two + 5.2, 34.6, w_two - 10.4, 83.9, "white", green, .65, 2.6)
    centered_lines(two, x_two + w_two / 2, 61.9, (
        "Program read against the method",
        "rules; AI assistant prepares a",
        "preliminary verdict, the author",
        "makes the final decision",
    ), 8.9, 11.0)

    counts = element(root, "g", id="round-A-counts")
    canvas.line(counts, 3, 132.7, WIDTH - 3, 132.7, neutral, .65)
    if (360 - 339, 339 - 301, f"{301 / 360:.1%}") != (21, 38, "83.6%"):
        raise ValueError("Inconsistent Round A progression")
    entries = ((x_in + w_in / 2, "360 runs", "Round A", INK),
               (x_one + w_one / 2, "339 passed Phase 1", "21 failed Phase 1", blue),
               (x_two + w_two / 2, "301 passed Phase 2", "38 failed Phase 2", green),
               (x_out + w_out / 2, "83.6%", "of 360 runs", INK))
    for x, primary, detail, color in entries:
        canvas.text(counts, x, 145.8, primary, 9.4, weight="bold", color=color, anchor="middle")
        canvas.text(counts, x, 157.7, detail, 8.3, color=MUTED, anchor="middle")
    return canvas


def find_inkscape(explicit):
    if explicit:
        return explicit
    for name in ("inkscape.com", "inkscape"):
        found = shutil.which(name)
        if found:
            return found
    windows = Path(os.environ.get("ProgramFiles", "")) / "Inkscape/bin/inkscape.com"
    if windows.is_file():
        return str(windows)
    raise RuntimeError("Inkscape is required. Supply its command with --inkscape.")


def export(canvas, key, out, executable):
    stem = "Figure_" + key
    previews = out / "previews"
    previews.mkdir(exist_ok=True)
    # Stage every export so an unsuccessful conversion cannot truncate one of
    # the completed formats in the destination.
    with tempfile.TemporaryDirectory(prefix=".committee-render-", dir=out) as temp_dir:
        working = Path(temp_dir)
        svg = working / (stem + ".svg")
        canvas.write(svg)
        for suffix in ("pdf", "png"):
            target = working / f"{stem}.{suffix}"
            cmd = [executable, str(svg), "--export-area-page", f"--export-filename={target}"]
            if suffix == "png":
                cmd.extend(["--export-dpi=600", "--export-background=white", "--export-background-opacity=255"])
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        png = working / (stem + ".png")
        preview = working / "preview.png"
        with Image.open(png) as image:
            if image.width != 3780 or any(abs(dpi - 600) > .02 for dpi in image.info.get("dpi", (0, 0))):
                raise ValueError(f"{stem}: incorrect export width or DPI ({image.size}, {image.info.get('dpi')})")
            image.convert("RGB").resize((1100, round(image.height * 1100 / image.width)), Image.Resampling.LANCZOS).save(preview)
        for suffix in ("svg", "pdf", "png"):
            (working / f"{stem}.{suffix}").replace(out / f"{stem}.{suffix}")
        preview.replace(previews / (stem + ".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--evaluation-root", type=Path)
    parser.add_argument("--human-results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures", nargs="+", choices=list("ABC"), default=list("ABC"))
    parser.add_argument("--inkscape", help="Inkscape executable path or command")
    parser.add_argument("--scores-only", action="store_true")
    parser.add_argument("--report", type=Path, help="Optional JSON manifest and verification report")
    args = parser.parse_args()
    evidence = None
    if args.scores_only or set(args.figures) & {"A", "B"}:
        evaluation = args.evaluation_root or args.project_root / "llm-codegen-eval"
        humans = args.human_results or args.project_root / "deliverables/harris_w0_s1_only/results"
        evidence = load_evidence(evaluation, humans, encode=not args.scores_only)
        for item in evidence.report["maps"].values():
            print(f"{item['title']:<19} {item['f1']:.9f}  ({item['classified']:,} classified)", flush=True)
        print("Paired correctness:", json.dumps(evidence.report["correctness_difference_counts"]), flush=True)
        if args.report:
            args.report.write_text(json.dumps(evidence.report, indent=2) + "\n", encoding="utf-8")
    if args.scores_only:
        return
    if not args.output:
        parser.error("--output is required for figure exports")
    font_manager.findfont(FONT, fallback_to_default=False)
    executable = find_inkscape(args.inkscape)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for key in dict.fromkeys(args.figures):
        canvas = figure_c() if key == "C" else {"A": figure_a, "B": figure_b}[key](evidence)
        export(canvas, key, out, executable)
        print(f"Exported {key} as 6.3-inch SVG, PDF and 600 dpi PNG", flush=True)


if __name__ == "__main__":
    main()
