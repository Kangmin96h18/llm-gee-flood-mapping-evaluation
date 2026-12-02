"""Render the sixteen existing thesis figures from user-supplied local figure assets.

Example: python revise_existing_figures.py --project-root /project --output-dir /new/figures
Requires Inkscape, lxml, matplotlib, numpy and Pillow, and installed Times New Roman fonts.
Only the named source SVGs and the elapsed-time JSON are read. No network or model calls.
"""

import argparse
import base64
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from lxml import etree as ET
from matplotlib import font_manager
from PIL import Image


SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
NS = {"s": SVG}
FAMILY = "Times New Roman"
MILE_KM = 1.609344
WIDTH_IN = 6.3
V26 = Path("deliverables/Flood_Figure_Revision_v26_20261108")
V37 = Path("deliverables/Flood_v37_Figure_Updates_20261109/figures")
V38 = Path("deliverables/Flood_v38_Figure_Updates_20261109/figures")
SOURCES = {
    1: Path(".tmp/study-area-map-revision/figure-edited.svg"),
    2: V37 / "Figure_02.svg",
    3: V26 / "figures/Fig04_prompt_settings_tree.svg",
    4: V37 / "Figure_03.svg",
    5: V37 / "Figure_04.svg",
    6: V37 / "Figure_05.svg",
    7: V38 / "Figure_06.svg",
    8: V37 / "Figure_07.svg",
    9: V37 / "Figure_08.svg",
    10: V37 / "Figure_09.svg",
    11: V37 / "Figure_10.svg",
    12: V37 / "Figure_11.svg",
    13: V37 / "Figure_13.svg",
    14: V37 / "Figure_14.svg",
    15: V38 / "Figure_12_F1_comparison.svg",
    16: V26 / "source_data/efficiency.json",
}


def number(value):
    return f"{value:.8f}".rstrip("0").rstrip(".")


def element(parent, tag, **attributes):
    node = ET.SubElement(parent, f"{{{SVG}}}{tag}")
    for key, value in attributes.items():
        node.set(key.replace("_", "-"), number(value) if isinstance(value, float) else str(value))
    return node


def label(parent, text, x, y, size, *, fill="#263747", anchor="middle", **attrs):
    node = element(parent, "text", x=x, y=y, font_family=FAMILY, font_size=size,
                   text_anchor=anchor, fill=fill, **attrs)
    node.text = text
    return node


def line(parent, x1, y1, x2, y2, color, width, **attrs):
    return element(parent, "line", x1=x1, y1=y1, x2=x2, y2=y2,
                   stroke=color, stroke_width=width, **attrs)


def by_id(root, name):
    return root.xpath(".//*[@id=$name]", name=name)[0]


def path_points(path):
    values = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][+-]?\d+)?", path.get("d"))
    return np.asarray(values, dtype=float).reshape(-1, 2)


def remove(node):
    node.getparent().remove(node)


def typeset(root):
    for node in root.iter():
        if not isinstance(node.tag, str):
            continue
        if node.get("font-family") is not None:
            node.set("font-family", FAMILY)
        style = node.get("style")
        if style:
            node.set("style", re.sub(r"(font-family\s*:\s*)[^;]+", rf"\g<1>'{FAMILY}'",
                                     style, flags=re.IGNORECASE))
    for named_view in root.xpath(".//*[local-name()='namedview']"):
        remove(named_view)


def study_area(root):
    # Rebuild only the eight labels converted to paths by Matplotlib's stroke effect.
    # The original draw_study_area.py places these coordinates in EPSG:5070 kilometres.
    frame = path_points(by_id(root, "patch_2")[0])
    left, bottom = frame[0]
    x_scale = (frame[1, 0] - left) / 185.0   # map x limits are -25 to 160 km
    y_scale = (bottom - frame[2, 1]) / 195.0  # map y limits are 655 to 850 km
    if not math.isclose(x_scale, y_scale, rel_tol=1e-7):
        raise ValueError("Study area map no longer has the expected metric aspect.")
    county_labels = {
        "text_12": ("Harris", 31, 744),
        "text_14": ("Liberty", 124, 772),
        "text_15": ("Chambers", 133, 738),
        "text_16": ("Brazoria", 35, 681),
        "text_17": ("Fort Bend", 14, 715),
        "text_18": ("Waller", -10, 781),
        "text_19": ("San Jacinto", 78, 840),
    }
    for group_id, (name, x, y) in county_labels.items():
        group = by_id(root, group_id)
        if len(group) != 2 or any(n.tag != f"{{{SVG}}}path" for n in group):
            raise ValueError(f"Unexpected outlined label: {name}")
        del group[:]
        label(group, name, left + (x + 25) * x_scale, bottom - (y - 655) * y_scale,
              9.3, fill="#686d6a", font_style="italic", stroke="#fafaf7",
              stroke_opacity=.9, stroke_width=2, style="paint-order:stroke fill")
    group = by_id(root, "text_24")
    del group[:]
    city = by_id(root, "line2d_15").find(".//s:use", NS)
    label(group, "Houston", float(city.get("x")) + 3.7 * x_scale,
          float(city.get("y")) + 2.7 * y_scale, 10.5, anchor="start", fill="#20313f",
          font_weight="bold", stroke="white", stroke_opacity=.95, stroke_width=3,
          style="paint-order:stroke fill")

    legend = by_id(root, "text_34")
    del legend[:]
    nominal_km = 50
    nominal_mi = nominal_km / MILE_KM
    captions = ("Nominal study window", f"{nominal_km} × {nominal_km} km",
                f"({nominal_mi:.2f} × {nominal_mi:.2f} mi)")
    for index, caption in enumerate(captions):
        label(legend, caption, 43.488, 305.28 + index * 10.04066, 8.8,
              anchor="start", fill="#20313f")

    old_a = path_points(by_id(root, "patch_87")[0])
    old_b = path_points(by_id(root, "patch_88")[0])
    center, top, base = old_a[1, 0], old_a[2, 1], old_a[0, 1]
    if not math.isclose(old_b[1, 0] - old_a[0, 0], 40 * x_scale, abs_tol=2e-6):
        raise ValueError("Original 40 km scale does not agree with map coordinates.")
    for name in ("patch_87", "patch_88", "text_25", "text_26", "text_27"):
        remove(by_id(root, name))
    group = element(by_id(root, "axes_1"), "g", id="regional-scale",
                    data_miles=20, data_units_per_km=x_scale)
    segment = 10 * MILE_KM * x_scale
    for i, color in enumerate(("#20313f", "#ffffff")):
        element(group, "rect", x=center + (i - 1) * segment, y=top, width=segment,
                height=base - top, fill=color, stroke="#20313f", stroke_width=.7)
    for i, (miles, km) in enumerate((("0", "0"), ("10", "16.09"), ("20 mi", "32.19 km"))):
        x = center + (i - 1) * segment
        label(group, miles, x, top - 3, 8.5, fill="#20313f")
        label(group, km, x, base + 9, 8.5, fill="#20313f")


def scale_labels(parent, x, y, units_per_km, miles, size, identifier):
    end = x + miles * MILE_KM * units_per_km
    group = element(parent, "g", id=identifier, data_miles=miles, data_units_per_km=units_per_km)
    # White strokes keep text unobscured while covering only the glyphs along the map.
    edge = {"stroke": "white", "stroke_width": 1.8, "stroke_linejoin": "round",
            "style": "paint-order:stroke fill"}
    line(group, x, y, end, y, "white", 3.4)
    line(group, x, y, end, y, "#263747", 1.35)
    for pos, upper, lower in ((x, "0", "0"),
                              (end, f"{miles} mi", f"{miles * MILE_KM:.2f} km")):
        line(group, pos, y - 1.3, pos, y + 1.3, "#263747", .65)
        label(group, upper, pos, y - 2.25, size, **edge)
        label(group, lower, pos, y + size + 1.0, size, **edge)


def map_scales(root, harris):
    texts = root.xpath(".//s:text[normalize-space(.)='10 km']", namespaces=NS)
    if len(texts) != 3:
        raise ValueError("Expected three main-map scale bars.")
    for idx, old_text in enumerate(texts, start=1):
        old_label = old_text.getparent()
        axes = old_label.getparent()
        frame = path_points(axes[0][0])
        units_per_km = (frame[1, 0] - frame[0, 0]) / 40.96
        bars = []
        for group in axes.findall("s:g", NS):
            if not (group.get("id") or "").startswith("line2d_"):
                continue
            path = group.find("s:path", NS)
            if path is None:
                continue
            pts = path_points(path)
            if len(pts) == 2 and math.isclose(pts[0, 1], pts[1, 1]) and math.isclose(
                    pts[1, 0] - pts[0, 0], units_per_km * 10, abs_tol=2e-6):
                bars.append(group)
        if len(bars) != 2:
            raise ValueError("The two paths for the original 10 km bar could not be matched.")
        x, y = path_points(bars[0][0])[0]
        for node in (*bars, old_label):
            remove(node)
        scale_labels(axes, x, y - .8, units_per_km, 5, 7.0, f"main-scale-{idx}")

    if harris:
        insets = root.xpath(".//s:text[normalize-space(.)='8 × 8 km']", namespaces=NS)
        if len(insets) != 3:
            raise ValueError("Expected three 8 km Harris insets.")
        for idx, old_text in enumerate(insets, start=1):
            old_label = old_text.getparent()
            axes = old_label.getparent()
            frame = path_points(axes[0][0])
            left, bottom = frame[0]
            right, top = frame[2]
            remove(old_label)
            scale_labels(axes, left + 3.8, bottom - 9.0, (right - left) / 8.0,
                         2, 6.8, f"inset-scale-{idx}")
            # The blank corner of the main map is contiguous with the inset. Put the
            # dimensions there so the two added unit labels do not obscure flood pixels.
            caption = element(axes, "g", id=f"inset-extent-{idx}")
            label(caption, "4.97 × 4.97 mi", right + 3, top + 6.5, 6.8, anchor="start")
            label(caption, "(8 × 8 km)", right + 3, top + 14.0, 6.8, anchor="start")


def vector_heatmap(root):
    """Replace the simple embedded heatmap bitmap with its exact thirty flat cells."""
    image, = root.xpath(".//s:image", namespaces=NS)
    encoded = image.get(f"{{{XLINK}}}href").split(",", 1)[1]
    rgba = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGBA"))
    if np.any(rgba[:, :, 3] != 255):
        raise ValueError("Unexpected alpha values in the Round A heatmap.")
    x_edges = np.r_[0, np.flatnonzero(np.any(rgba[:, 1:] != rgba[:, :-1], axis=(0, 2))) + 1,
                    rgba.shape[1]]
    y_edges = np.r_[0, np.flatnonzero(np.any(rgba[1:] != rgba[:-1], axis=(1, 2))) + 1,
                    rgba.shape[0]]
    if (len(x_edges), len(y_edges)) != (7, 6):
        raise ValueError("Round A heatmap no longer has a 5 × 6 uniform-cell encoding.")
    group = ET.Element(f"{{{SVG}}}g", id="round-a-heatmap-cells",
                       transform=image.get("transform"))
    image.getparent().replace(image, group)
    x, y, w, h = (float(image.get(a)) for a in ("x", "y", "width", "height"))
    for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
        for x0, x1 in zip(x_edges[:-1], x_edges[1:]):
            rgb = rgba[y0, x0, :3]
            if np.any(rgba[y0:y1, x0:x1, :3] != rgb):
                raise ValueError("Round A heatmap cell is not uniform.")
            # Subpixel overlap underneath the next tile prevents hairlines in PDF viewers.
            extra_x = .02 if x1 < rgba.shape[1] else 0
            extra_y = .02 if y1 < rgba.shape[0] else 0
            element(group, "rect", x=x + w * x0 / rgba.shape[1], y=y + h * y0 / rgba.shape[0],
                    width=w * (x1 - x0) / rgba.shape[1] + extra_x,
                    height=h * (y1 - y0) / rgba.shape[0] + extra_y,
                    fill="#" + "".join(f"{c:02x}" for c in rgb))


def diamond(group, x, y, radius, **attrs):
    vertices = [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)]
    return element(group, "polygon", points=" ".join(f"{a:.6f},{b:.6f}" for a, b in vertices),
                   fill="#222222", **attrs)


def timing_figure(source):
    """Recreate the single-panel timing plot. Source pixel coordinates set the layout."""
    data = json.loads(source.read_text(encoding="utf-8"))
    runs = defaultdict(list)
    for record in data["A"]:
        runs[(record["model_id"], record["condition"])].append(record["elapsed_seconds"] / 60)
    for record in data["C1"]:
        runs[record["cell"]].append(record["elapsed_seconds"] / 60)
    for method, seconds in data["human"].items():
        runs[method].append(seconds / 60)
    rows = [
        ("Round A · Gemini ReAct-1", ("C-GE", "P5")), ("Round A · GPT Fixed-1", ("C-OA", "P2")),
        ("Round A · GPT Fixed-3", ("C-OA", "P3")), ("Round A · GPT ReAct-0", ("C-OA", "P4")),
        ("Round C · Gemini ReAct", "C-GE/react"), ("Round C · GPT Fixed", "C-OA/fixed"),
        ("Round C · GPT ReAct", "C-OA/react"), ("Human · KI", "KI"),
        ("Human · BO", "BO"), ("Human · CD", "CD"),
    ]
    if [len(runs[key]) for _, key in rows] != [6] * 4 + [5] * 3 + [1] * 3:
        raise ValueError("Timing data differ from the original ten row denominators.")

    root = ET.Element(f"{{{SVG}}}svg", nsmap={None: SVG}, viewBox="0 0 1359 739")
    element(root, "rect", x=0, y=0, width=1359, height=739, fill="white")
    grid = element(root, "g", id="original-timing-grid")
    x_axis, y_axis = 361.0, 589.0
    x_end = 1245.5
    # The 1- and 360-minute major ticks are 853 source pixels apart, on a log axis.
    def x_at(minutes):
        return 369.0 + 853.0 * math.log(minutes) / math.log(360)

    def y_at(row):
        return 68.4 + row * 55.115

    for row, (name, _) in enumerate(rows):
        y = y_at(row)
        line(grid, x_axis, y, x_end, y, "#eeeeee", 2.0)
        line(grid, x_axis - 10.0, y, x_axis, y, "#444444", 2.25)
        label(grid, name, 341.5, y + 9.4, 26.4, anchor="end", fill="#444444")
    line(grid, x_axis, 42.7, x_axis, y_axis, "#888888", 2.2)
    line(grid, x_axis, y_axis, x_end, y_axis, "#888888", 2.2)
    major_ticks = [1, 2, 5, 10, 30, 60, 180, 360]
    minor_ticks = [3, 4, 6, 7, 8, 9, 20, 40, 50, 70, 80, 90, 200, 300, 400]
    for minutes in minor_ticks:
        x = x_at(minutes)
        line(grid, x, y_axis, x, y_axis + 5.8, "#444444", 1.55)
    for minutes in major_ticks:
        x = x_at(minutes)
        line(grid, x, y_axis, x, y_axis + 10.0, "#444444", 2.15)
        label(grid, str(minutes), x, 628.0, 26.4, fill="#444444")
    label(grid, "Time per run or per task (minutes, logarithmic scale)", 803, 664,
          26.4, fill="#333333")
    limit = x_at(180)
    line(grid, limit, 48.9, limit, y_axis, "#7a7a75", 2.8, stroke_dasharray="10,5")
    label(grid, "3-hour limit", limit + 7.2, 35.5, 22.2, fill="#555555", anchor="start")
    blue, green, orange = "#2a78d6", "#1baf7a", "#eb6834"
    for row, (_, key) in enumerate(rows):
        group = element(root, "g", id=f"timing-row-{row + 1}")
        values = runs[key]
        color = blue if row < 4 else green if row < 7 else orange
        y = y_at(row)
        for minutes in values:
            element(group, "circle", cx=x_at(minutes), cy=y, r=7.75, fill=color,
                    stroke="white", stroke_width=2.35, data_minutes=minutes)
        if row < 7:
            average = statistics.mean(values)
            diamond(group, x_at(average), y, 12.25, stroke="white", stroke_width=2.5,
                    data_mean_minutes=average)
    legend = element(root, "g", id="timing-legend")
    for x, color, text in ((119.5, blue, "Round A run (specified method)"),
                           (551.5, green, "Round C run (own method)"),
                           (932.5, None, "Mean"), (1089.5, orange, "Human coding time")):
        if color:
            element(legend, "circle", cx=x, cy=698.5, r=9.8, fill=color)
        else:
            diamond(legend, x, 698.5, 14.4)
        label(legend, text, x + 37.0, 706.0, 22.2, anchor="start", fill="#000000")
    return root


def find_inkscape(override):
    if override:
        return str(override)
    found = shutil.which("inkscape.com") or shutil.which("inkscape")
    if found:
        return found
    program_files = os.environ.get("ProgramFiles")
    if program_files:
        candidate = Path(program_files) / "Inkscape/bin/inkscape.com"
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("Specify the Inkscape executable with --inkscape.")


def render(no, project, output, inkscape):
    source = project / SOURCES[no]
    if no == 16:
        root = timing_figure(source)
    else:
        parser = ET.XMLParser(huge_tree=True, resolve_entities=False, no_network=True)
        root = ET.parse(str(source), parser).getroot()
        typeset(root)
        if no == 1:
            study_area(root)
        elif no == 5:
            vector_heatmap(root)
        elif no in (9, 10, 13, 14):
            map_scales(root, harris=no in (13, 14))
    _, _, width, height = map(float, root.get("viewBox").split())
    root.set("width", f"{WIDTH_IN}in")
    root.set("height", f"{number(WIDTH_IN * height / width)}in")
    svg = output / f"Figure_{no:02d}.svg"
    svg.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    for ext in ("pdf", "png"):
        export = subprocess.run([inkscape, str(svg), "--export-area-page", "--export-dpi=600",
                                 f"--export-filename={svg.with_suffix('.' + ext)}"],
                                capture_output=True)
        if export.returncode:
            raise RuntimeError(export.stderr.decode(errors="replace"))
    print(f"Figure {no:02d} rendered.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--figures", type=int, nargs="+", choices=range(1, 17),
                        default=range(1, 17))
    parser.add_argument("--inkscape", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    for style, weight in (("normal", "normal"), ("normal", "bold"), ("italic", "normal")):
        font_manager.findfont(font_manager.FontProperties(family=FAMILY, style=style, weight=weight),
                              fallback_to_default=False)
    output, project = args.output_dir.resolve(), args.project_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if output in {(project / p).parent for p in SOURCES.values()}:
        parser.error("Choose a separate output directory.")
    inkscape = find_inkscape(args.inkscape)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(render, no, project, output, inkscape) for no in dict.fromkeys(args.figures)]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
