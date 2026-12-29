#!/usr/bin/env python3
"""Render crisp labeled side-by-side comparison PNGs and an overview contact sheet.

Example:
    python tools/make-compare-grid.py \
        --left work/autocam/before/jp_japan \
        --right work/autocam/after/jp_japan \
        --left-label BEFORE \
        --right-label AFTER \
        --out work/autocam/compare/jp_japan
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np


BG_COLOR = (18, 20, 26)
HEADER_BG = (28, 32, 41)
BORDER_COLOR = (56, 63, 78)
TEXT_PRIMARY = (238, 242, 248)
TEXT_MUTED = (165, 174, 192)
LEFT_BADGE_BG = (158, 52, 52)
RIGHT_BADGE_BG = (38, 128, 86)
DIVIDER_COLOR = (255, 255, 255)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "consolab.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "consola.ttf"]
    )
    font_dirs = [Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts")]
    for name in candidates:
        for base in font_dirs:
            path = base / name
            if path.is_file():
                try:
                    return ImageFont.truetype(str(path), size=size)
                except OSError:
                    pass
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_shot_meta(shotlist_path: Path | None, left_dir: Path, right_dir: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
    order: list[str] = []
    meta: dict[str, dict[str, Any]] = {}

    def ingest_shots(shots: list[dict[str, Any]]) -> None:
        for s in shots:
            sid = str(s.get("id", "")).strip()
            if not sid:
                continue
            if sid not in meta:
                order.append(sid)
                meta[sid] = {}
            for k in ("category", "description", "route_s_m", "agl_m"):
                if k in s and s[k] is not None and k not in meta[sid]:
                    meta[sid][k] = s[k]

    if shotlist_path and shotlist_path.is_file():
        data = json.loads(shotlist_path.read_text(encoding="utf-8"))
        ingest_shots(data.get("shots", []))

    for d in (left_dir, right_dir):
        manifest = d / "capture_manifest.json"
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                ingest_shots(data.get("shots", []))
            except (OSError, ValueError):
                pass
    return order, meta


def discover_pngs(folder: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for p in sorted(folder.glob("*.png")):
        stem = p.stem
        if stem.lower().startswith(("overview", "compare_")):
            continue
        found[stem] = p
    return found


def fit_panel(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    rgb = img.convert("RGB")
    if rgb.size == (target_w, target_h):
        return rgb
    return ImageOps.pad(rgb, (target_w, target_h), method=Image.Resampling.LANCZOS, color=BG_COLOR)


def compute_mae(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    if aa.shape != bb.shape:
        b_resized = b.resize(a.size, Image.Resampling.BILINEAR)
        bb = np.asarray(b_resized, dtype=np.float32)
    return float(np.mean(np.abs(aa - bb)))


def draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    align_right: bool = False,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 10, 4
    w = tw + pad_x * 2
    h = th + pad_y * 2
    rx = x - w if align_right else x
    draw.rounded_rectangle([rx, y, rx + w, y + h], radius=5, fill=bg)
    draw.text((rx + pad_x, y + pad_y - bbox[1]), text, fill=TEXT_PRIMARY, font=font)


def truncate_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> str:
    if not text:
        return ""
    if draw.textlength(text, font=font) <= max_width:
        return text
    ell = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid].rstrip() + ell, font=font) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ell


def render_pair(
    shot_id: str,
    left_path: Path,
    right_path: Path,
    left_label: str,
    right_label: str,
    meta: dict[str, Any],
    panel_width: int | None,
    show_diff: bool,
    compact: bool = False,
) -> Image.Image:
    with Image.open(left_path) as li, Image.open(right_path) as ri:
        lw, lh = li.size
        rw, rh = ri.size
        if panel_width is None:
            pw = max(lw, rw)
            aspect = max(lh / max(lw, 1), rh / max(rw, 1))
            ph = max(1, int(round(pw * aspect)))
        else:
            pw = panel_width
            aspect = (lh / max(lw, 1)) if lw > 0 else (9.0 / 16.0)
            ph = max(1, int(round(pw * aspect)))

        left_img = fit_panel(li, pw, ph)
        right_img = fit_panel(ri, pw, ph)

    header_h = 34 if compact else 56
    divider = 2 if compact else 4
    total_w = pw * 2 + divider
    total_h = header_h + ph

    canvas = Image.new("RGB", (total_w, total_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, total_w, header_h], fill=HEADER_BG)

    canvas.paste(left_img, (0, header_h))
    canvas.paste(right_img, (pw + divider, header_h))
    draw.rectangle([pw, header_h, pw + divider - 1, total_h], fill=DIVIDER_COLOR)

    title_font = load_font(15 if compact else 22, bold=True)
    sub_font = load_font(12 if compact else 15, bold=False)
    badge_font = load_font(12 if compact else 16, bold=True)

    cat = str(meta.get("category", "")).strip()
    desc = str(meta.get("description", "")).strip()
    title = f"{shot_id}  [{cat}]" if cat else shot_id

    pad = 10 if compact else 16
    diff_text = ""
    if show_diff:
        mae = compute_mae(left_img, right_img)
        diff_text = f"MAE {mae:.2f}"

    right_reserve = int(draw.textlength(diff_text, font=sub_font)) + 24 if diff_text else 0
    if compact:
        title_s = truncate_text(draw, title, title_font, total_w - pad * 2 - right_reserve)
        draw.text((pad, 8), title_s, fill=TEXT_PRIMARY, font=title_font)
        if diff_text:
            dw = draw.textlength(diff_text, font=sub_font)
            draw.text((total_w - pad - dw, 10), diff_text, fill=TEXT_MUTED, font=sub_font)
    else:
        title_s = truncate_text(draw, title, title_font, total_w - pad * 2 - right_reserve)
        draw.text((pad, 6), title_s, fill=TEXT_PRIMARY, font=title_font)
        if diff_text:
            dw = draw.textlength(diff_text, font=sub_font)
            draw.text((total_w - pad - dw, 10), diff_text, fill=TEXT_MUTED, font=sub_font)
        sub_parts = []
        if desc:
            sub_parts.append(desc)
        sub_parts.append(f"{left_label} {lw}x{lh}  |  {right_label} {rw}x{rh}")
        sub_s = truncate_text(draw, "   •   ".join(sub_parts), sub_font, total_w - pad * 2)
        draw.text((pad, 33), sub_s, fill=TEXT_MUTED, font=sub_font)

    badge_y = header_h + (8 if compact else 12)
    draw_badge(draw, pad, badge_y, left_label, LEFT_BADGE_BG, badge_font, align_right=False)
    draw_badge(draw, total_w - pad, badge_y, right_label, RIGHT_BADGE_BG, badge_font, align_right=True)
    return canvas


def build_overview(
    pairs: list[Image.Image],
    title: str,
    subtitle: str,
    cols: int,
) -> Image.Image:
    assert pairs
    pair_w, pair_h = pairs[0].size
    cols = max(1, min(cols, len(pairs)))
    rows = (len(pairs) + cols - 1) // cols
    gap = 14
    top_bar = 68
    canvas_w = gap + cols * (pair_w + gap)
    canvas_h = top_bar + gap + rows * (pair_h + gap)

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas_w, top_bar], fill=HEADER_BG)

    h_font = load_font(26, bold=True)
    s_font = load_font(16, bold=False)
    draw.text((gap, 10), title, fill=TEXT_PRIMARY, font=h_font)
    draw.text((gap, 42), subtitle, fill=TEXT_MUTED, font=s_font)

    for idx, img in enumerate(pairs):
        r = idx // cols
        c = idx % cols
        x = gap + c * (pair_w + gap)
        y = top_bar + gap + r * (pair_h + gap)
        draw.rectangle([x - 1, y - 1, x + pair_w, y + pair_h], outline=BORDER_COLOR, width=1)
        canvas.paste(img, (x, y))
    return canvas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create labeled side-by-side comparison PNGs and contact sheet.")
    parser.add_argument("--left", required=True, type=Path, help="Left capture directory (e.g. before)")
    parser.add_argument("--right", required=True, type=Path, help="Right capture directory (e.g. after)")
    parser.add_argument("--left-label", default="BEFORE", help="Badge label for left frames")
    parser.add_argument("--right-label", default="AFTER", help="Badge label for right frames")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for comparison PNGs")
    parser.add_argument("--shotlist", type=Path, default=None, help="Optional shotlist JSON for ordering and captions")
    parser.add_argument("--panel-width", type=int, default=1280, help="Per-side width for individual comparisons (0 = native)")
    parser.add_argument("--overview-panel-width", type=int, default=480, help="Per-side width for overview contact sheet tiles")
    parser.add_argument("--overview-cols", type=int, default=2, help="Number of side-by-side pairs per row in overview")
    parser.add_argument("--show-diff", action="store_true", help="Annotate headers with pixel MAE")
    args = parser.parse_args(argv)

    left_dir: Path = args.left
    right_dir: Path = args.right
    out_dir: Path = args.out
    if not left_dir.is_dir():
        print(f"ERROR: --left directory not found: {left_dir}", file=sys.stderr)
        return 1
    if not right_dir.is_dir():
        print(f"ERROR: --right directory not found: {right_dir}", file=sys.stderr)
        return 1

    left_pngs = discover_pngs(left_dir)
    right_pngs = discover_pngs(right_dir)
    order, meta = load_shot_meta(args.shotlist, left_dir, right_dir)

    matched_ids = [sid for sid in order if sid in left_pngs and sid in right_pngs]
    remaining = sorted((set(left_pngs) & set(right_pngs)) - set(matched_ids))
    matched_ids.extend(remaining)

    only_left = sorted(set(left_pngs) - set(right_pngs))
    only_right = sorted(set(right_pngs) - set(left_pngs))
    if only_left:
        print(f"WARN: only in left ({len(only_left)}): {', '.join(only_left)}", file=sys.stderr)
    if only_right:
        print(f"WARN: only in right ({len(only_right)}): {', '.join(only_right)}", file=sys.stderr)
    if not matched_ids:
        print("ERROR: no matching shot PNGs found between --left and --right", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    panel_w = None if args.panel_width <= 0 else args.panel_width
    overview_tiles: list[Image.Image] = []

    for sid in matched_ids:
        smeta = meta.get(sid, {})
        comp = render_pair(
            sid,
            left_pngs[sid],
            right_pngs[sid],
            args.left_label,
            args.right_label,
            smeta,
            panel_width=panel_w,
            show_diff=args.show_diff,
            compact=False,
        )
        out_path = out_dir / f"{sid}_compare.png"
        comp.save(out_path, format="PNG", optimize=False)

        tile = render_pair(
            sid,
            left_pngs[sid],
            right_pngs[sid],
            args.left_label,
            args.right_label,
            smeta,
            panel_width=args.overview_panel_width,
            show_diff=args.show_diff,
            compact=True,
        )
        overview_tiles.append(tile)
        print(f"  wrote {out_path} ({comp.size[0]}x{comp.size[1]})")

    title = f"{args.left_label} vs {args.right_label}  —  {len(matched_ids)} Shots"
    subtitle = f"Left: {left_dir}   |   Right: {right_dir}"
    overview = build_overview(overview_tiles, title, subtitle, cols=args.overview_cols)
    overview_path = out_dir / "overview_compare.png"
    overview.save(overview_path, format="PNG", optimize=False)
    print(f"Wrote overview: {overview_path} ({overview.size[0]}x{overview.size[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
