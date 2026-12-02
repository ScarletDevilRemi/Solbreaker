"""Score a single-frame Blitz color heuristic against the archived T-22 replay pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import yaml

from .dvpl import read
from .neural_tank_board_teacher import clear_patch
from .neural_aim_lesson import ROWS, COLS
from .neural_tank_scope_hud import displayed_dispersion_ring


# These rectangles were reviewed on the original recorder's view. They apply
# only to the hashed frames below. The outer box deliberately includes the wall.
GREEN_ENVELOPE = (530, 505, 1455, 926)
OUTLINE_CONTROL = {"upper_surface": (1007, 641, 1092, 664), "side_band": (1233, 731, 1320, 742)}
ACTIVE_HASH = "c044af5d451c733210d83c309c59b1f6322847aecc2d8cd29cf60eed4f10d8e6"
INACTIVE_HASH = "79b681e9a5650d988b8020abd954363c18e70d2031404cd8713bd7ed5843b5cf"
SECOND_BASIC_HASH = "86cf0dee643d93131f9880a67b6203b28ce7c5a9c7a66c656ed2761b02c67b0d"
SECOND_GREEN_HASH = "2e7ed55dd10303f91449cb8b10cac14c52f8ab7abf832ac56b45e1d1a955eccd"
# Independently reviewed in basic-fine-17. Each is transformed to green-07.
SECOND_REGIONS = {"side_band": (1230, 725, 1340, 731), "upper_surface": (1092, 644, 1122, 654),
                  "wheel": (1292, 814, 1318, 826), "wall": (814, 746, 879, 769)}


def palette_margin(rgba):
    red, green, blue, alpha = rgba
    if any(not 0 <= value <= 1 for value in rgba) or green <= max(red, blue) or alpha == 0:
        raise ValueError("Expected the normal ShootInGreen Blitz palette")
    return math.ceil(255 * alpha * (green - max(red, blue)) / 2)


def dominant_green(rgb, margin):
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    return g - np.maximum(r, b) >= margin


def frame(root, name, expected_hash):
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Frame does not match the reviewed replay: {name}")
    with Image.open(path) as im:
        if im.size != (2560, 1440):
            raise ValueError("Expected the 2560×1440 stock replay frame")
        return np.array(im.convert("RGB"))


def interior(size, polygons):
    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        draw.polygon([tuple(point) for point in polygon], fill=255)
    return np.asarray(mask.filter(ImageFilter.MinFilter(7))) > 0


def count_rect(values, box):
    x0, y0, x1, y1 = box
    patch = values[y0:y1, x0:x1]
    return {"green": int(patch.sum()), "pixels": int(patch.size)}


def registered_pixels(x, y, model):
    """Map pixel centers by the measured Basic-to-Green displacement field."""
    points = np.stack([x, y, np.ones_like(x)], axis=-1)
    offsets = points @ np.asarray(model)
    return np.rint(x + offsets[..., 0]).astype(int), np.rint(y + offsets[..., 1]).astype(int)


def patch_annotation(predicted, edges_x, edges_y, model, ring):
    """Apply the existing tile teacher at the reviewed replay resolution."""
    if not predicted or ring is None:
        return None
    row0 = min(row for row, _ in predicted)
    col0 = min(col for _, col in predicted)
    if any(row >= row0 + ROWS or col >= col0 + COLS for row, col in predicted):
        return None  # A single fine-scale teacher window would lose candidates.
    tiles = tuple(''.join('C' if (row0 + row, col0 + col) in predicted else '?'
                          for col in range(COLS)) for row in range(ROWS))
    patch = clear_patch(tiles)
    row = row0 + patch.center[0]
    col = col0 + patch.center[1]
    point = np.array([(edges_x[col] + edges_x[col+1] - 1)/2,
                      (edges_y[row] + edges_y[row+1] - 1)/2])
    shown = point + np.append(point, 1) @ np.asarray(model)
    return {"fine_grid_row_col": [row, col], "area_cells": patch.area,
            "green_display_center_px": shown.round(2).tolist(),
            "offset_from_sight_px": (shown - ring["center_px"]).round(2).tolist()}


def second_check(root, margin, change_threshold):
    motion = json.loads((root / "fine17-green07-motion.json").read_text())
    basic = frame(root, motion["a"], SECOND_BASIC_HASH).astype(np.int16)
    green = frame(root, motion["b"], SECOND_GREEN_HASH).astype(np.int16)
    regions = {}
    for name, box in SECOND_REGIONS.items():
        x0, y0, x1, y1 = box
        y, x = np.mgrid[y0:y1, x0:x1]
        fit = motion["summary"]["wall" if name == "wall" else "target"]
        xx, yy = registered_pixels(x, y, fit["model"])
        radius = math.ceil(max(fit["leave_one_out_errors"]))
        candidate = dominant_green(green[yy, xx], margin)
        paired = np.ones_like(candidate)
        for dx in range(-radius, radius+1):
            for dy in range(-radius, radius+1):
                delta = green[yy+dy, xx+dx] - basic[y, x]
                paired &= dominant_green(delta, change_threshold)
        regions[name] = {"basic_box_xyxy": box, "alignment_guard_px": radius,
                         "pixels": int(candidate.size), "single_frame_candidates": int(candidate.sum()),
                         "paired_green_at_all_offsets": int(paired.sum()),
                         "candidates_also_supported_by_pair": int((candidate & paired).sum())}
    return {"basic_sha256": SECOND_BASIC_HASH, "green_sha256": SECOND_GREEN_HASH,
            "registration": "fine17-green07-motion.json", "regions": regions,
            "source": "Later independent pauses of the same encounter. Extra green was checked across "
                      "all integer shifts through the largest held-out regional landmark error."}


def analyze(root, palette):
    def receipt(name):
        return json.loads((root / name).read_text())

    ref = receipt("reference.json")
    pair = receipt(ref["active_pair"]["measurement"])
    cfg = receipt(ref["active_pair"]["analysis_regions_declared_on_basic"])
    rgba = yaml.safe_load(read(palette))["keyedArchive"]["Armor visualization"]["keyedArchive"][
        "02) Green - can penetrate (Shoot in green)"]["keyedArchive"]["value"]["Color"]
    margin = palette_margin(rgba)
    active_rgb = frame(root, ref["active_pair"]["green"]["file"], ACTIVE_HASH)
    measured_ring = displayed_dispersion_ring(Image.fromarray(active_rgb))
    green = dominant_green(active_rgb, margin)
    inactive = dominant_green(frame(root, ref["inactive_pair"]["green"], INACTIVE_HASH), margin)

    # Evaluate the one-frame cue in the original grid coordinates. Only the
    # landmark transform and manually reviewed Basic-frame surface regions are
    # reused here. Neither the Basic RGB nor the paired difference is an input.
    h, w = green.shape
    crop = tuple(cfg["grid_box"])
    x0, y0, x1, y1 = crop
    y, x = np.mgrid[y0:y1, x0:x1]
    model = np.asarray(pair["target_alignment"]["model"])
    xx, yy = registered_pixels(x, y, model)
    mask = interior((w, h), cfg["focused_interior"])[y0:y1, x0:x1]
    candidate = green[yy, xx] & mask
    cols, rows = cfg["grid_shape"]
    xs = np.linspace(0, x1-x0, cols+1, dtype=int)
    ys = np.linspace(0, y1-y0, rows+1, dtype=int)
    predicted = set()
    fractions = {}
    for row in range(rows):
        for col in range(cols):
            region = np.s_[ys[row]:ys[row+1], xs[col]:xs[col+1]]
            share = float(candidate[region].mean())
            fractions[(row, col)] = share
            if mask[region].mean() >= .95 and share >= .80:
                predicted.add((row, col))
    expected = {tuple(rc) for rc in ref["active_pair"]["green_supported_row_col_zero_based"]}
    annotation = patch_annotation(predicted, xs + x0, ys + y0, model, measured_ring)

    # The manual ring is in Green-frame coordinates. Re-rasterize the Basic
    # polygons there to count native Green pixels without sampling duplicates.
    green_polygons = []
    for polygon in cfg["focused_interior"]:
        xs, ys = np.asarray(polygon).T
        green_polygons.append(np.column_stack(registered_pixels(xs, ys, model)).tolist())
    native_mask = interior((w, h), green_polygons)
    ring = pair["reticle"]["green"]["manual_display_review"]
    cx, cy = ring["center_px"]
    py, px = np.ogrid[:h, :w]
    disk = (px-cx)**2 + (py-cy)**2 <= ring["radius_px"]**2
    n = int(disk.sum())
    reviewed = int((disk & native_mask).sum())
    x0, y0, x1, y1 = GREEN_ENVELOPE
    upper = int(disk[y0:y1, x0:x1].sum())
    plausible = int((disk & native_mask & green).sum())
    controls = {name: count_rect(inactive, box) for name, box in OUTLINE_CONTROL.items()}
    x0, y0, x1, y1 = cfg["controls"]["occluding_wall"]
    wall_y, wall_x = np.mgrid[y0:y1, x0:x1]
    wall_x, wall_y = registered_pixels(wall_x, wall_y, pair["occluding_wall_alignment"]["model"])
    wall = green[wall_y, wall_x]
    return {
        "recording": ref["source"]["data_wotreplay_sha256"], "client": ref["stock_mac_build"],
        "active": ACTIVE_HASH, "outline_only": INACTIVE_HASH, "ammo_slot": ref["capture"]["selected_slot_1_based"],
        "palette_rgba": rgba, "palette_file_sha256": hashlib.sha256(palette.read_bytes()).hexdigest(),
        "green_margin_8bit": margin,
        "grid_rows_cols": [rows, cols], "expected_positive": len(expected),
        "matched": sorted(predicted & expected), "missed": sorted(expected - predicted),
        "ungraded_extra": sorted(predicted - expected),
        "green_pixel_fraction_per_reference_cell": [
            {"row": r, "column": c, "fraction": fractions[(r, c)]} for r, c in sorted(expected)],
        "controls": {"wall_active": {"green": int(wall.sum()), "pixels": int(wall.size)},
                     "outline_only": controls},
        "later_active_pair": second_check(root, margin, pair["green_chroma_threshold"]),
        "offline_patch_annotation": annotation,
        "ring": {"measured_geometry": measured_ring, "manual_geometry": ring, "pixels": n, "in_reviewed_interiors": reviewed,
                 "unreviewed": n-reviewed, "green_candidates_in_review": plausible,
                 "candidate_fraction_of_disk": plausible/n,
                 "center_in_reviewed_interiors": bool(native_mask[round(cy), round(cx)]),
                 "manually_reviewed_full_target_envelope_xyxy": GREEN_ENVELOPE,
                 "upper_bound_green_pixels": upper, "upper_bound_green_fraction": upper/n,
                 "eighty_percent_possible": 5*upper > 4*n},
        "readiness_verified": False, "settling_verified": False, "human_trigger_label": None,
        "teacher_press_label": None,
        "scope": "One archived ShootInGreen frame, with manually verified geometry and target interiors. "
                 "The single-frame heuristic can confuse ordinary green texture with the overlay. "
                 "Unlabeled cells have unknown reference status. The outer box bounds displayed target area.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--palette", type=Path, required=True, help="Installed Data/optionsGlobal.yaml.dvpl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.evidence, args.palette)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
