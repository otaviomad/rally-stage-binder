#!/usr/bin/env python3
"""Generate diverse, collision-checked autocam shotlists directly from WRCG stage assets.

Reads:
  - WRCG .PKG archives (PPKG v4 + LZ4 Frame) -> <LEVEL>.PLM, .PSI -> .P3D MRsc bboxes
  - Loose WIN32/Levels/<LEVEL>/TILE_X00/TILE_X00_Y00/<LEVEL>.PWS 2 m heightfield
  - Optional cooked UE5.6 .umap/.uexp to cross-verify wrcg_shift_m against placed actors

Features:
  - Exact port of wrcg-formats route extraction (Catmull-Rom resample at 1.0 m) &
    compute_route_shift (f64 mean rounded to f32).
  - 10 visual-audit shot categories per stage covering start arch, road-edge/curb,
    retaining wall/cliff, water/bridge/ambulance bay, junction/hairpin, vegetation,
    fast straight sweep, elevated valley overlook, tight-corner embankment, and
    late-stage tunnel/finish arch.
  - Strict terrain AGL (>= 1.8 m), prop AABB containment, and 3D ray-vs-AABB sightline
    obstruction checks.
  - Deterministic --seed <set_name> (e.g. set_a, set_b) and optional --exclude <json>
    to produce completely disjoint unseen shot sets on demand.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
PPKG_PREAMBLE_LEN = 0x180
PPKG_HEADER_LEN = 48
PPKG_ENTRY_TAIL_LEN = 88
PLM_HEADER_LEN = 0x80
PLM_NODE_STRIDE = 65
PLM_PRESET_TABLE_BYTES = 36 * 12
STAGE_SELECTIVE_LOAD_BITS = 0x00FF_FFFF
PWS_HDR_MAGIC = 0xABCD
PWS_HEIGHT_2M_DIM = 2049
PWS_WORLD_MIN_M = -2048.0
PWS_CELL_M = 2.0

MIN_TERRAIN_AGL_M = 1.8
AABB_MARGIN_M = 0.75

# Default stage registry matching installed Rust builds.
STAGE_PRESETS: dict[str, dict[str, Any]] = {
    "jp_japan": {
        "stage": "JP_Japan",
        "acr_stage_variant": "WrcgJpOkazakiFull",
        "wrcg_level": "JP_JAPAN",
        "spline_hint": "JP_SS1_TrackSpline",
        "build_dir": "work/acr/rust-builds/JP_Japan",
        "out_name": "jp_japan.json",
        "prefix": "jp",
    },
    "mx_mexico": {
        "stage": "MX_Mexico",
        "acr_stage_variant": "WrcgMxMediaLunaFull",
        "wrcg_level": "MX_MEXICO",
        "spline_hint": "SS1_TrackSpline",
        "build_dir": "work/acr/rust-builds/MX_Mexico",
        "out_name": "mx_mexico.json",
        "prefix": "mx",
    },
    "de_panzerplatte": {
        "stage": "panzerplatte_rust",
        "acr_stage_variant": "WrcgDePanzerplatteRustFull",
        "wrcg_level": "SSS_DE_PANZERPLATTE",
        "spline_hint": "SS1_TrackSpline",
        "build_dir": "work/acr/rust-builds/panzerplatte_rust",
        "out_name": "de_panzerplatte.json",
        "prefix": "de",
    },
    "ke_kenya": {
        "stage": "KE_KENYA",
        "acr_stage_variant": "WrcgKeNgemaFull",
        "wrcg_level": "KE_KENYA",
        "spline_hint": "KE_SS1_TrackSpline",
        "build_dir": "work/acr/rust-builds/KE_KENYA",
        "out_name": "ke_kenya.json",
        "prefix": "ke",
    },
    "se_ss3": {
        "stage": "se_ss3",
        "acr_stage_variant": "WrcgSeSS3Full",
        "wrcg_level": "SE2_SWEDEN",
        "spline_hint": "SS3_TrackSpline",
        "build_dir": "work/acr/rust-builds/se_ss3",
        "out_name": "se_ss3.json",
        "prefix": "se",
    },
    "tk_ss1": {
        "stage": "tk_ss1",
        "acr_stage_variant": "WrcgTkDatAFull",
        "wrcg_level": "TK_TURKEY",
        "spline_hint": "SS1_TrackSpline",
        "build_dir": "work/acr/rust-builds/tk_ss1",
        "out_name": "tk_ss1.json",
        "prefix": "tk",
    },
    "yp_ss1": {
        "stage": "yp_ss1",
        "acr_stage_variant": "WrcgYpDikkebusFull",
        "wrcg_level": "BE_YPRES",
        "spline_hint": "SS1_TrackSpline",
        "build_dir": "work/acr/rust-builds/yp_ss1",
        "out_name": "yp_ss1.json",
        "prefix": "yp",
    },
    "cr_ss1": {
        "stage": "cr_ss1",
        "acr_stage_variant": "WrcgCrGrdanjciFull",
        "wrcg_level": "HR_CROATIA",
        "spline_hint": "SS1_TrackSpline",
        "build_dir": "work/acr/rust-builds/cr_ss1",
        "out_name": "cr_ss1.json",
        "prefix": "cr",
    },
    "fi_ss3": {
        "stage": "fi_ss3",
        "acr_stage_variant": "WrcgFiArvajaFull",
        "wrcg_level": "FI2_FINLAND",
        "spline_hint": "SS3_TrackSpline",
        "build_dir": "work/acr/rust-builds/fi_ss3",
        "out_name": "fi_ss3.json",
        "prefix": "fi",
    },
    "gb_ss1": {
        "stage": "gb_ss1",
        "acr_stage_variant": "WrcgGbHafrenFull",
        "wrcg_level": "GB_WALESGB",
        "spline_hint": "SS1_TrackSpline",
        "build_dir": "work/acr/rust-builds/gb_ss1",
        "out_name": "gb_ss1.json",
        "prefix": "gb",
    },
}

# Prop name tokens that never represent solid camera/sightline blockers.
NON_SOLID_TOKENS = (
    "DECAL", "SKID", "MARK", "STAIN", "PUDDLE", "PATCH", "PAINT",
    "GRASS", "FLOWER", "HERB", "FERN", "WEED", "MOSS", "CLOVER",
    "LEAF", "LEAVES", "PETAL", "WIRE", "CABLE", "ROPE", "SHADOW",
    "LIGHT", "FLARE", "SMOKE", "DUST", "WATER", "FOAM", "RIVER_PLANE",
    "TAPE", "RIBBON", "RUBALISE", "FLAG", "PAPER", "TRASH", "LINE_",
    "ARROW", "CONFETTI", "SPONSOR_FLAT",
)

# Extra tokens excluded specifically from LOS blockers (e.g. overhead arches/gantries) while
# still preventing camera placement directly inside solid pillars.
ARCH_TOKENS = ("ARCH_", "GANTRY", "PORTAL", "TUNNEL")

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "start_arch": ("ARCH_START", "PLOT02_START", "PLOT01_START", "START_ARCH", "START_GATE", "START"),
    "road_edge_curb": ("KERB", "CURB", "BORDER", "BORDURE", "TROTTOIR", "SIDEWALK", "GUTTER", "CANIVEAU", "DRAIN", "VERGE"),
    "retaining_wall_cliff": (
        "JP_WALL", "WALL_02", "RETAIN", "BUTTRESS", "CLIFF", "ROCKWALL",
        "STONEWALL", "STONE_WALL", "CONCRETE_WALL", "WALL_", "MUR_",
        "SNOWBANK", "SNOW_WALL", "TALUS", "CUT_", "FALAISE", "ROCHER",
    ),
    "water_bridge_ambulance": (
        "AMBULANCE", "BRIDGE", "VIADUCT", "PONT", "RIVER", "STREAM",
        "LAKE", "WATER", "POND", "DAM", "CULVERT", "AQUEDUCT", "CANAL",
        "DOCK", "PIER", "BOAT", "KAYAK", "FOUNTAIN", "FORD",
    ),
    "trees_bushes_flowers": (
        "MESQUITE", "CACTUS", "BANANAPLANT", "AGAVE", "YUCCA", "BUSH", "SHRUB", "HEDGE",
        "FLOWER", "BLOSSOM", "SAKURA", "MAPLE", "PINE", "SPRUCE", "BIRCH",
        "OAK", "TREE", "PALM", "ACACIA", "BAMBOO", "THUJA", "CEDAR", "FAGUS",
        "CYPRESS", "OLIVE", "WILLOW", "POPLAR", "ELDER", "NICOTIANAGLAUCA",
        "TREELOG", "ARBRE", "BUISSON",
    ),
    "straight_furniture": ("POLE", "PYLON", "UTILITY", "LAMP", "GUARDRAIL", "RAIL_", "BARRIER", "SIGN"),
    "embankment_rock_foliage": (
        "ROCK", "BOULDER", "STONE", "CLIFF", "SLOPE", "BANK", "TALUS",
        "BUSH", "SHRUB", "GRASS", "FERN", "SNOWBANK", "ROOT",
    ),
    "tunnel_finish": ("TUNNEL", "GALLERY", "PORTAL", "ARCH_FINISH", "ARCH_END", "FINISH", "STOP_SIGN", "PLOT_END", "PLOT02_END"),
    "buildings": ("HOUSE", "BUILDING", "BARN", "SHED", "GARAGE", "WAREHOUSE", "HUT", "CABIN", "SHOP", "TOWER", "CHAPEL", "CHURCH", "MAISON", "IMMEUBLE", "FARM"),
}


# --- Binary helpers: PPKG v4 & LZ4 Frame -----------------------------------

def normalize_vpath(p: str) -> str:
    s = p.strip().replace("\\", "/")
    while "//" in s:
        s = s.replace("//", "/")
    if s.startswith("/"):
        s = s[1:]
    return s.upper()


def resolve_data_uri(uri: str) -> str:
    u = uri.strip()
    if u.upper().startswith("DATA:/"):
        u = u[6:]
    elif u.upper().startswith("DATA:\\"):
        u = u[6:]
    return normalize_vpath(u)


def decompress_lz4_frame(src: bytes) -> bytes:
    pos = 0
    out = bytearray()
    n = len(src)
    while pos < n:
        magic = struct.unpack_from("<I", src, pos)[0]
        pos += 4
        if 0x184D2A50 <= magic <= 0x184D2A5F:
            skip = struct.unpack_from("<I", src, pos)[0]
            pos += 4 + skip
            continue
        if magic != 0x184D2204:
            raise ValueError(f"Invalid LZ4 frame magic: 0x{magic:08X}")
        flg = src[pos]
        pos += 2  # FLG + BD
        has_bc = (flg & 0x10) != 0
        has_cs = (flg & 0x08) != 0
        has_cc = (flg & 0x04) != 0
        has_di = (flg & 0x01) != 0
        if has_cs:
            pos += 8
        if has_di:
            pos += 4
        pos += 1  # HC
        while True:
            bh = struct.unpack_from("<I", src, pos)[0]
            pos += 4
            if bh == 0:
                break
            uncomp = (bh & 0x80000000) != 0
            bsz = bh & 0x7FFFFFFF
            bd = src[pos:pos + bsz]
            pos += bsz
            if has_bc:
                pos += 4
            if uncomp:
                out.extend(bd)
            else:
                ip = 0
                blen = len(bd)
                while ip < blen:
                    tok = bd[ip]
                    ip += 1
                    ll = tok >> 4
                    if ll == 15:
                        while True:
                            ex = bd[ip]
                            ip += 1
                            ll += ex
                            if ex != 255:
                                break
                    out.extend(bd[ip:ip + ll])
                    ip += ll
                    if ip == blen:
                        break
                    off = bd[ip] | (bd[ip + 1] << 8)
                    ip += 2
                    ml = (tok & 0x0F) + 4
                    if (tok & 0x0F) == 15:
                        while True:
                            ex = bd[ip]
                            ip += 1
                            ml += ex
                            if ex != 255:
                                break
                    start = len(out) - off
                    if off >= ml:
                        out.extend(out[start:start + ml])
                    else:
                        for i in range(ml):
                            out.append(out[start + i])
        if has_cc:
            pos += 4
    return bytes(out)


class PkgCollection:
    def __init__(self, wrcg_root: Path) -> None:
        self.wrcg_root = wrcg_root
        self.pkg_root = wrcg_root / "WIN32" / "PKG"
        # norm_path -> (pkg_path, offset, csz, usz, comp)
        self.index: dict[str, tuple[Path, int, int, int, int]] = {}
        self._load_all_tocs()

    def _load_all_tocs(self) -> None:
        if not self.pkg_root.is_dir():
            raise FileNotFoundError(f"WRCG PKG directory not found: {self.pkg_root}")
        for pkg_path in sorted(self.pkg_root.glob("*/*.PKG")):
            with pkg_path.open("rb") as f:
                f.seek(PPKG_PREAMBLE_LEN)
                raw_hdr = f.read(PPKG_HEADER_LEN)
                if len(raw_hdr) != PPKG_HEADER_LEN:
                    continue
                key = raw_hdr[32:48] + raw_hdr[16:32]
                dec = bytes(b ^ key[i & 31] for i, b in enumerate(raw_hdr))
                if dec[:4] != b"PPKG":
                    continue
                ver, count, toc_size = struct.unpack_from("<III", dec, 4)
                if ver != 4 or toc_size == 0:
                    continue
                raw_toc = f.read(toc_size)
                toc = bytes(b ^ key[(PPKG_HEADER_LEN + i) & 31] for i, b in enumerate(raw_toc))
                pos = 0
                for _ in range(count):
                    if pos + 4 > len(toc):
                        break
                    nlen = struct.unpack_from("<I", toc, pos)[0]
                    pos += 4
                    if pos + nlen + PPKG_ENTRY_TAIL_LEN > len(toc):
                        break
                    name = toc[pos:pos + nlen].decode("utf-8", "replace")
                    pos += nlen
                    _hash, off, _ft, csz, usz, comp = struct.unpack_from("<IQQQQI", toc, pos)
                    pos += PPKG_ENTRY_TAIL_LEN
                    self.index[normalize_vpath(name)] = (pkg_path, off, csz, usz, comp)

    def find_entry(self, vpath: str) -> tuple[Path, int, int, int, int] | None:
        norm = resolve_data_uri(vpath)
        if norm in self.index:
            return self.index[norm]
        if not norm.startswith(("WIN32/", "COMMON/")):
            for prefix in ("WIN32/", "COMMON/"):
                cand = prefix + norm
                if cand in self.index:
                    return self.index[cand]
        return None

    def read_bytes(self, vpath: str) -> bytes | None:
        norm = resolve_data_uri(vpath)
        # Check loose files first (mirrors WrcgFs priority).
        for candidate in (norm, f"WIN32/{norm}", f"COMMON/{norm}"):
            disk = self.wrcg_root / candidate
            if disk.is_file():
                return disk.read_bytes()
        entry = self.find_entry(norm)
        if entry is None:
            return None
        pkg_path, off, csz, usz, comp = entry
        with pkg_path.open("rb") as f:
            f.seek(off)
            if f.read(4) != b"PKGB":
                return None
            payload = f.read(csz)
        if comp == 0:
            out = payload
        elif comp == 2:
            out = decompress_lz4_frame(payload)
        else:
            raise ValueError(f"Unsupported PPKG compression {comp} for {vpath}")
        if len(out) != usz:
            raise ValueError(f"Size mismatch for {vpath}: expected {usz}, got {len(out)}")
        return out


# --- .PSI / .P3D RIFF bbox reader ------------------------------------------

def iter_riff_chunks(buf: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        cid = buf[pos:pos + 4]
        sz = struct.unpack_from("<I", buf, pos + 4)[0]
        pstart = pos + 8
        pend = min(pstart + sz, end)
        form = buf[pstart:pstart + 4] if cid in (b"RIFF", b"LIST") and pend - pstart >= 4 else None
        yield cid, form, pstart, pend
        pos = pstart + ((sz + 1) & ~1)


def read_psi_p3d_path(raw: bytes) -> str | None:
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"PA__":
        return None
    for cid, _form, ps, pe in iter_riff_chunks(raw, 12, len(raw)):
        if cid == b"SIHe":
            if pe - ps < 6:
                return None
            plen = struct.unpack_from("<I", raw, ps + 2)[0]
            if ps + 6 + plen <= pe:
                return raw[ps + 6:ps + 6 + plen].decode("utf-8", "replace")
            return None
    return None


def read_p3d_bbox(raw: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"PA__":
        return None
    bmin = np.array([math.inf, math.inf, math.inf], dtype=np.float64)
    bmax = np.array([-math.inf, -math.inf, -math.inf], dtype=np.float64)
    found = False
    for cid, form, ps, pe in iter_riff_chunks(raw, 12, len(raw)):
        if cid == b"LIST" and form == b"MeLi":
            for ccid, _cform, cps, cpe in iter_riff_chunks(raw, ps + 4, pe):
                if ccid == b"MRsc" and cpe - cps >= 6:
                    nlen = struct.unpack_from("<I", raw, cps + 2)[0]
                    boff = cps + 6 + nlen + 2
                    if boff + 24 <= cpe:
                        vals = struct.unpack_from("<ffffff", raw, boff)
                        if all(math.isfinite(v) for v in vals):
                            mn = np.array(vals[:3], dtype=np.float64)
                            mx = np.array(vals[3:], dtype=np.float64)
                            bmin = np.minimum(bmin, mn)
                            bmax = np.maximum(bmax, mx)
                            found = True
    return (bmin, bmax) if found else None


# --- .PLM parser (matches wrcg-formats/src/plm.rs) -------------------------

def selective_load_mask_matches(node_unk16: int, stage_mask: int | None) -> bool:
    if stage_mask is None or stage_mask == 0xFFFFFFFF:
        return True
    active = stage_mask & STAGE_SELECTIVE_LOAD_BITS
    if active == 0 or node_unk16 == -1:
        return True
    node_bits = (node_unk16 & 0xFFFFFFFF) & STAGE_SELECTIVE_LOAD_BITS
    return node_bits == 0 or (node_bits & active) != 0


def read_cstr(table: bytes, off: int) -> str | None:
    if off < 0 or off >= len(table):
        return None
    end = table.find(b"\x00", off)
    if end == -1:
        return None
    return table[off:end].decode("utf-8", "replace")


def is_plausible_class_name(cname: str) -> bool:
    if len(cname) < 4 or len(cname) > 128 or not ("A" <= cname[0] <= "Z"):
        return False
    if not all(c.isalnum() or c in "_:" for c in cname):
        return False
    return ("::" in cname) or any("a" <= c <= "z" for c in cname)


def is_valid_bank_header(raw: bytes, pos: int, str_table: bytes) -> bool:
    if pos + 28 > len(raw):
        return False
    bank_mask, bank_size, n_types = struct.unpack_from("<III", raw, pos)
    if bank_mask == 0 or bank_size < 16 or n_types == 0 or n_types > 512:
        return False
    bank_end = pos + 12 + bank_size
    if bank_end > len(raw):
        return False
    cur = pos + 12
    cname_off, n_total, n_scalar, _flags, n_inst = struct.unpack_from("<IHHII", raw, cur)
    if n_scalar > n_total or n_total > 256 or n_inst == 0 or n_inst > 50_000:
        return False
    if cur + 16 + n_total * 4 > bank_end:
        return False
    cname = read_cstr(str_table, cname_off)
    if cname is None or not is_plausible_class_name(cname):
        return False
    for k in range(n_total):
        foff = struct.unpack_from("<I", raw, cur + 16 + k * 4)[0]
        fname = read_cstr(str_table, foff)
        if not fname or len(fname) > 96 or not all(32 <= ord(ch) <= 126 for ch in fname):
            return False
    inst_pos = cur + 16 + n_total * 4
    if inst_pos + 8 > bank_end:
        return False
    payload_len = struct.unpack_from("<I", raw, inst_pos + 4)[0]
    return inst_pos + 8 + payload_len <= bank_end


def locate_component_banks_start(raw: bytes, after_nodes: int, n_comp_banks: int, str_table: bytes) -> int:
    default_start = after_nodes + PLM_PRESET_TABLE_BYTES
    if n_comp_banks == 0:
        return default_start

    def ok(p: int) -> bool:
        if not is_valid_bank_header(raw, p, str_table):
            return False
        if n_comp_banks > 1:
            bsz = struct.unpack_from("<I", raw, p + 4)[0]
            if not is_valid_bank_header(raw, p + 12 + bsz, str_table):
                return False
        return True

    if ok(default_start):
        return default_start
    scan_end = min(len(raw) - 28, after_nodes + 65_536)
    for pos in range(after_nodes, scan_end + 1):
        if ok(pos):
            return pos
    return default_start


def parse_nested_subtables(sub: bytes, str_table: bytes) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    pos = 0
    slen = len(sub)
    while pos + 12 <= slen:
        n_total, n_scalar, _flags, n_inst = struct.unpack_from("<HHII", sub, pos)
        if 1 <= n_total <= 32 and n_scalar <= n_total and 1 <= n_inst <= 65_536 and pos + 12 + n_total * 4 <= slen:
            names: list[str] = []
            valid = True
            for k in range(n_total):
                off = struct.unpack_from("<I", sub, pos + 12 + k * 4)[0]
                s = read_cstr(str_table, off)
                if not s or len(s) > 64 or not all(32 <= ord(ch) <= 126 for ch in s):
                    valid = False
                    break
                names.append(s)
            if valid:
                rpos = pos + 12 + n_total * 4
                parsed: list[dict[str, str]] = []
                ok = True
                for _ in range(n_inst):
                    if rpos + 8 > slen:
                        ok = False
                        break
                    rec_sz = struct.unpack_from("<I", sub, rpos + 4)[0]
                    rpos += 8
                    if rec_sz < n_scalar * 4 or rpos + rec_sz > slen:
                        ok = False
                        break
                    rec: dict[str, str] = {}
                    for k in range(n_scalar):
                        voff = struct.unpack_from("<I", sub, rpos + k * 4)[0]
                        val = read_cstr(str_table, voff)
                        if val is not None:
                            rec[names[k]] = val
                    parsed.append(rec)
                    rpos += rec_sz
                if ok and parsed:
                    out.extend(parsed)
                    pos = rpos
                    continue
        pos += 4
    return out


def parse_semicolon_vec3(text: str) -> np.ndarray | None:
    parts = [p.strip() for p in text.replace(",", ".").split(";")] if ";" in text else [p.strip() for p in text.split(",")]
    if len(parts) < 3:
        return None
    try:
        return np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
    except ValueError:
        return None


def make_local_matrix(pos: np.ndarray, rot_deg: np.ndarray, scale: np.ndarray) -> np.ndarray:
    rx, ry, rz = np.radians(rot_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    R = Rz @ Ry @ Rx
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R * scale[None, :]
    M[:3, 3] = pos
    return M


@dataclass
class PlmNode:
    index: int
    node_id: int
    parent_id: int
    parent_index: int | None
    name: str
    pos: np.ndarray
    rot_deg: np.ndarray
    scale: np.ndarray
    unk16: int


@dataclass
class PlmComp:
    class_name: str
    node_id: int
    fields: dict[str, str]
    sub_records: list[dict[str, str]]


@dataclass
class PlmStaticInst:
    index: int
    name: str
    selective_load_mask: int
    world: np.ndarray


@dataclass
class PlmStaticComp:
    class_name: str
    instance_index: int
    fields: dict[str, str]


class PlmScene:
    def __init__(self, raw: bytes) -> None:
        if len(raw) < PLM_HEADER_LEN or raw[:4] != b"PLMB":
            raise ValueError("Invalid .PLM magic")
        str_size, node_count, node_table_size, n_comp_banks = struct.unpack_from("<IIII", raw, 48)
        pre_node_records = struct.unpack_from("<I", raw, 72)[0]
        str_start = PLM_HEADER_LEN
        str_end = str_start + str_size
        node_start = str_end + pre_node_records * 24
        after_nodes = node_start + node_table_size
        str_table = raw[str_start:str_end]

        self.nodes: list[PlmNode] = []
        self.id_to_index: dict[int, int] = {}
        for i in range(node_count):
            off = node_start + i * PLM_NODE_STRIDE
            name_off, node_id, parent_id, _u12, unk16 = struct.unpack_from("<IIIIi", raw, off)
            px, py, pz, rx, ry, rz, sx, sy, sz = struct.unpack_from("<9f", raw, off + 20)
            self.id_to_index[node_id] = i
            self.nodes.append(
                PlmNode(
                    index=i,
                    node_id=node_id,
                    parent_id=parent_id,
                    parent_index=None,
                    name=read_cstr(str_table, name_off) or "",
                    pos=np.array([px, py, pz], dtype=np.float64),
                    rot_deg=np.array([rx, ry, rz], dtype=np.float64),
                    scale=np.array([sx, sy, sz], dtype=np.float64),
                    unk16=unk16,
                )
            )
        for node in self.nodes:
            if node.parent_id != 0:
                node.parent_index = self.id_to_index.get(node.parent_id)

        self.children_map: dict[int, list[PlmNode]] = {}
        for node in self.nodes:
            if node.parent_id != 0:
                self.children_map.setdefault(node.parent_id, []).append(node)

        self._world_cache: dict[int, np.ndarray] = {}
        comp_pos = locate_component_banks_start(raw, after_nodes, n_comp_banks, str_table)
        self.components: list[PlmComp] = []
        self.node_to_comps: dict[int, list[PlmComp]] = {}

        for _ in range(n_comp_banks):
            if comp_pos + 12 > len(raw):
                break
            _bank_mask, bank_size, n_types = struct.unpack_from("<III", raw, comp_pos)
            comp_pos += 12
            bank_end = comp_pos + bank_size
            cur = comp_pos
            for _ in range(n_types):
                cname_off, n_total, n_scalar, _flags, n_inst = struct.unpack_from("<IHHII", raw, cur)
                cur += 16
                fnames = [read_cstr(str_table, struct.unpack_from("<I", raw, cur + k * 4)[0]) or "" for k in range(n_total)]
                cur += n_total * 4
                cname = read_cstr(str_table, cname_off) or ""
                for _ in range(n_inst):
                    node_id, plen = struct.unpack_from("<II", raw, cur)
                    cur += 8
                    payload = raw[cur:cur + plen]
                    cur += plen
                    sc = min(n_scalar, len(fnames))
                    fields: dict[str, str] = {}
                    for k in range(sc):
                        voff = struct.unpack_from("<I", payload, k * 4)[0]
                        val = read_cstr(str_table, voff)
                        if val is not None:
                            fields[fnames[k]] = val
                    subs = parse_nested_subtables(payload[sc * 4:], str_table) if plen > sc * 4 else []
                    comp = PlmComp(cname, node_id, fields, subs)
                    self.components.append(comp)
                    self.node_to_comps.setdefault(node_id, []).append(comp)
            comp_pos = bank_end

        self.static_instances, self.static_components = self._parse_static_soa(raw, comp_pos, str_table)

    def _parse_static_soa(self, raw: bytes, pos: int, str_table: bytes) -> tuple[list[PlmStaticInst], list[PlmStaticComp]]:
        if pos + 4 > len(raw):
            return [], []
        cnt1 = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        if cnt1 == 0 or pos + cnt1 * 12 + 4 > len(raw):
            return [], []
        name_table: list[tuple[str, int]] = []
        for i in range(cnt1):
            noff, mask, _pidx = struct.unpack_from("<IiI", raw, pos + i * 12)
            name_table.append((read_cstr(str_table, noff) or "", mask))
        pos += cnt1 * 12

        cnt2 = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        if pos + cnt2 * 52 + 4 > len(raw):
            return [], []
        insts: list[PlmStaticInst] = []
        for i in range(cnt2):
            base = pos + i * 52
            tag = struct.unpack_from("<I", raw, base)[0]
            nidx = tag & 0x7FFFFFFF
            if nidx < len(name_table):
                name, mask = name_table[nidx]
            else:
                name, mask = f"Static_{i}", 0
            m = struct.unpack_from("<12f", raw, base + 4)
            W = np.array(
                [
                    [m[0], m[1], m[2], m[3]],
                    [m[4], m[5], m[6], m[7]],
                    [m[8], m[9], m[10], m[11]],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            insts.append(PlmStaticInst(i, name, mask, W))
        pos += cnt2 * 52

        if pos + 4 > len(raw):
            return insts, []
        cnt3 = struct.unpack_from("<I", raw, pos)[0]
        pos += 4 + cnt3 * 8
        if pos + 4 > len(raw):
            return insts, []
        cnt4 = struct.unpack_from("<I", raw, pos)[0]
        pos += 4 + cnt4 * 8
        if pos + 4 > len(raw):
            return insts, []
        n_types = struct.unpack_from("<I", raw, pos)[0]
        pos += 4

        comps: list[PlmStaticComp] = []
        for _ in range(n_types):
            if pos + 8 > len(raw):
                break
            coff, icnt = struct.unpack_from("<II", raw, pos)
            pos += 8
            cname = read_cstr(str_table, coff) or ""
            if pos + icnt * 4 + 4 > len(raw):
                break
            owners = list(struct.unpack_from(f"<{icnt}I", raw, pos))
            pos += icnt * 4
            n_fields = struct.unpack_from("<I", raw, pos)[0]
            pos += 4
            per_inst: list[dict[str, str]] = [{} for _ in range(icnt)]
            ok = True
            for _ in range(n_fields):
                if pos + 8 > len(raw):
                    ok = False
                    break
                foff, bmlen = struct.unpack_from("<II", raw, pos)
                pos += 8
                fname = read_cstr(str_table, foff) or ""
                if pos + bmlen + 4 > len(raw):
                    ok = False
                    break
                bm = raw[pos:pos + bmlen]
                pos += bmlen
                vcnt = struct.unpack_from("<I", raw, pos)[0]
                pos += 4
                if pos + vcnt * 4 > len(raw):
                    ok = False
                    break
                vals = struct.unpack_from(f"<{vcnt}I", raw, pos)
                pos += vcnt * 4
                vi = 0
                for idx in range(icnt):
                    bi = idx >> 3
                    if bi < len(bm) and ((bm[bi] >> (idx & 7)) & 1) and vi < vcnt:
                        s = read_cstr(str_table, vals[vi])
                        if s is not None:
                            per_inst[idx][fname] = s
                        vi += 1
            if not ok:
                break
            for owner, fmap in zip(owners, per_inst):
                comps.append(PlmStaticComp(cname, owner, fmap))
        return insts, comps

    def node_world_matrix(self, node_index: int) -> np.ndarray:
        if node_index in self._world_cache:
            return self._world_cache[node_index]
        chain: list[int] = []
        cur: int | None = node_index
        for _ in range(64):
            if cur is None:
                break
            chain.append(cur)
            cur = self.nodes[cur].parent_index
        mat = np.eye(4, dtype=np.float64)
        for idx in reversed(chain):
            n = self.nodes[idx]
            mat = mat @ make_local_matrix(n.pos, n.rot_deg, n.scale)
        self._world_cache[node_index] = mat
        return mat

    def stage_mask_for_node(self, node_id: int) -> int | None:
        idx = self.id_to_index.get(node_id)
        if idx is None:
            return None
        unk16 = self.nodes[idx].unk16
        if unk16 == -1:
            return None
        bits = (unk16 & 0xFFFFFFFF) & STAGE_SELECTIVE_LOAD_BITS
        return bits if bits != 0 else None

    def extract_spline(self, node_index: int) -> tuple[int, int, str, bool, list[np.ndarray]] | None:
        node = self.nodes[node_index]
        world = self.node_world_matrix(node_index)
        closed = False
        cps: list[np.ndarray] = []
        for comp in self.node_to_comps.get(node.node_id, []):
            if comp.class_name.endswith("::Spline") or comp.class_name == "Spline":
                c = comp.fields.get("Closed", "")
                if c in ("1", "true", "TRUE", "True"):
                    closed = True
                for rec in comp.sub_records:
                    ps = rec.get("Position")
                    if ps:
                        v = parse_semicolon_vec3(ps)
                        if v is not None:
                            cps.append((world @ np.array([v[0], v[1], v[2], 1.0]))[:3])
        if cps:
            return (node_index, node.node_id, node.name, closed, cps)
        children = self.children_map.get(node.node_id, [])
        if not children:
            return None
        has_sp = any("Spline" in c.class_name for c in self.node_to_comps.get(node.node_id, [])) or any(
            ch.name.startswith("Ctrl_") for ch in children
        )
        if not has_sp:
            return None
        pts = [self.node_world_matrix(ch.index)[:3, 3].copy() for ch in children]
        return (node_index, node.node_id, node.name, closed, pts)


# --- Route extraction (matches wrcg-formats/src/route.rs + stage_extract.rs) ---

def is_stage_tag(token: str) -> bool:
    if token.startswith("SS") or token.startswith("ES"):
        rest = token[2:]
    else:
        return False
    digits = rest[:-1] if rest.endswith("R") else rest
    return bool(digits) and digits.isdigit()


def is_pair_tag(token: str) -> bool:
    return token.startswith("P") and len(token) > 1 and token[1:].isdigit()


def classify_lane_marker(node_name: str) -> tuple[str | None, bool] | None:
    markers = (
        ("STARTING_LANE", True), ("ENDING_LANE", False),
        ("STARTINGLANE", True), ("ENDINGLANE", False),
        ("START_LANE", True), ("END_LANE", False),
        ("STARTLANE", True), ("ENDLANE", False),
        ("START_LINE", True), ("END_LINE", False),
        ("STARTLINE", True), ("ENDLINE", False),
    )
    upper = node_name.upper()
    hit = None
    for m, is_start in markers:
        idx = upper.find(m)
        if idx != -1:
            hit = (idx, m, is_start)
            break
    if hit is None:
        return None
    pos, marker, is_start = hit
    prefix = upper[:pos]
    suffix = upper[pos + len(marker):]
    if not prefix:
        prefix_tag = None
    elif prefix.endswith("_"):
        cand = prefix[:-1].rsplit("_", 1)[-1]
        prefix_tag = cand if is_stage_tag(cand) else None
    elif is_stage_tag(prefix):
        prefix_tag = prefix
    else:
        return None
    suffix_tag = None
    if suffix:
        if not suffix.startswith("_"):
            return None
        parts = suffix[1:].split("_")
        if len(parts) > 2:
            return None
        first = parts[0]
        second = parts[1] if len(parts) == 2 else None
        if second is not None and not (len(second) == 1 and "1" <= second <= "9"):
            return None
        if is_stage_tag(first):
            suffix_tag = first
        elif first in ("ES", "ESR", "SS", "SSR") or is_pair_tag(first):
            suffix_tag = None
        elif second is None and len(first) == 1 and "1" <= first <= "9":
            suffix_tag = None
        else:
            return None
    return (prefix_tag or suffix_tag, is_start)


def catmull_rom_knot_arc_lengths(control: list[np.ndarray], closed: bool) -> list[float]:
    sub = 16
    if len(control) <= 1:
        return [0.0] * len(control)
    n = len(control)
    seg_count = n if closed else n - 1

    def get(i: int) -> np.ndarray:
        return control[i % n] if closed else control[max(0, min(n - 1, i))]

    knots = [0.0]
    cum_s = 0.0
    prev = control[0]
    for seg in range(seg_count):
        p0, p1, p2, p3 = get(seg - 1), get(seg), get(seg + 1), get(seg + 2)
        for k in range(1, sub + 1):
            t = k / sub
            t2 = t * t
            t3 = t2 * t
            pos = 0.5 * (
                2.0 * p1
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            cum_s += float(np.linalg.norm(pos - prev))
            prev = pos
        knots.append(cum_s)
    return knots


def catmull_rom_resample(control: list[np.ndarray], closed: bool, s_start: float, s_end: float, spacing_m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    sub = 16
    n = len(control)
    seg_count = n if closed else n - 1

    def get(i: int) -> np.ndarray:
        return control[i % n] if closed else control[max(0, min(n - 1, i))]

    dense_s = [0.0]
    dense_p = [control[0]]
    cum_s = 0.0
    prev = control[0]
    for seg in range(seg_count):
        p0, p1, p2, p3 = get(seg - 1), get(seg), get(seg + 1), get(seg + 2)
        for k in range(1, sub + 1):
            t = k / sub
            t2 = t * t
            t3 = t2 * t
            pos = 0.5 * (
                2.0 * p1
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            cum_s += float(np.linalg.norm(pos - prev))
            dense_s.append(cum_s)
            dense_p.append(pos)
            prev = pos
    lo = max(0.0, s_start)
    hi = min(cum_s, s_end)
    out_s: list[float] = []
    out_p: list[np.ndarray] = []
    s = lo
    cursor = 0
    while s <= hi + 1e-6:
        target = min(s, hi)
        while cursor + 1 < len(dense_s) and dense_s[cursor + 1] < target:
            cursor += 1
        if cursor + 1 < len(dense_s):
            a_s, b_s = dense_s[cursor], dense_s[cursor + 1]
            f = max(0.0, min(1.0, (target - a_s) / max(b_s - a_s, 1e-12)))
            pos = dense_p[cursor] * (1.0 - f) + dense_p[cursor + 1] * f
        else:
            pos = dense_p[-1]
        out_s.append(target - lo)
        out_p.append(pos)
        if abs(target - hi) < 1e-6:
            break
        s += spacing_m
    return np.array(out_s, dtype=np.float64), np.stack(out_p, axis=0)


def extract_route_centerline(scene: PlmScene, spline_hint: str | None) -> tuple[str, np.ndarray, np.ndarray, int | None, str | None, str | None]:
    track_cands = []
    for idx, node in enumerate(scene.nodes):
        is_track = any("TrackSpline" in c.class_name for c in scene.node_to_comps.get(node.node_id, [])) or "TRACKSPLINE" in node.name.upper()
        if is_track:
            sp = scene.extract_spline(idx)
            if sp and len(sp[4]) >= 2:
                track_cands.append(sp)
    if not track_cands:
        for idx in range(len(scene.nodes)):
            if any("Spline" in c.class_name for c in scene.node_to_comps.get(scene.nodes[idx].node_id, [])):
                sp = scene.extract_spline(idx)
                if sp and len(sp[4]) >= 2:
                    track_cands.append(sp)
    if not track_cands:
        raise RuntimeError("No route spline found in .PLM scene")

    def plen(sp) -> float:
        pts = sp[4]
        return float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))

    selected = None
    if spline_hint:
        h = spline_hint.strip()
        hu = h.upper()
        exact = [s for s in track_cands if s[2].upper() == hu]
        if exact:
            selected = exact[0]
        else:
            tok = [s for s in track_cands if hu in s[2].upper().split("_")]
            if tok:
                selected = max(tok, key=plen)
            else:
                sub = [s for s in track_cands if hu in s[2].upper()]
                if sub:
                    selected = max(sub, key=plen)
    if selected is None:
        selected = max(track_cands, key=plen)

    node_idx, node_id, sp_name, closed, cps = selected
    spline_mask = scene.stage_mask_for_node(node_id)
    knots = catmull_rom_knot_arc_lengths(cps, closed)
    total_s = knots[-1] if knots else 0.0
    s_start, s_end = 0.0, total_s
    start_name = end_name = None
    if not closed:
        children = scene.children_map.get(node_id, [])
        if len(children) == len(cps):
            first_start = None
            last_end = None
            for i, ch in enumerate(children):
                m = classify_lane_marker(ch.name)
                if m is not None:
                    _, is_start = m
                    if is_start and first_start is None:
                        first_start = (i, ch.name)
                    elif not is_start:
                        last_end = (i, ch.name)
            if first_start and last_end and first_start[0] < last_end[0] and last_end[0] < len(knots):
                s_start, start_name = knots[first_start[0]], first_start[1]
                s_end, end_name = knots[last_end[0]], last_end[1]

    route_s, route_xyz = catmull_rom_resample(cps, closed, s_start, s_end, 1.0)
    return sp_name, route_s, route_xyz, spline_mask, start_name, end_name


def compute_route_shift(route_xyz: np.ndarray) -> list[float]:
    sx = float(np.sum(route_xyz[:, 0], dtype=np.float64))
    sy = float(np.sum(route_xyz[:, 1], dtype=np.float64))
    sz = float(np.sum(route_xyz[:, 2], dtype=np.float64))
    n = float(len(route_xyz))
    # Match Rust f32 rounding in pipeline_pkg.rs:compute_route_shift
    return [float(np.float32(sx / n)), float(np.float32(sy / n)), float(np.float32(sz / n))]


# --- .PWS 2 m heightfield reader -------------------------------------------

class PwsHeightfield:
    def __init__(self, wrcg_root: Path, level: str) -> None:
        pws_path = None
        for root_sub in ("WIN32", "Common"):
            base = wrcg_root / root_sub / "Levels"
            if not base.is_dir():
                continue
            for d in base.iterdir():
                if d.is_dir() and d.name.upper() == level.upper():
                    tdir = d / "TILE_X00" / "TILE_X00_Y00"
                    if tdir.is_dir():
                        hits = sorted(p for p in tdir.iterdir() if p.is_file() and p.suffix.upper() == ".PWS")
                        if hits:
                            pws_path = hits[0]
                            break
            if pws_path:
                break
        if pws_path is None:
            raise FileNotFoundError(f"Loose .PWS terrain file not found for level {level}")
        self.path = pws_path
        with pws_path.open("rb") as f:
            hdr = f.read(32)
            magic = struct.unpack_from("<H", hdr, 30)[0]
            if magic != PWS_HDR_MAGIC:
                raise ValueError(f"Invalid PWS magic 0x{magic:04X} in {pws_path}")
            off_h2m = struct.unpack_from("<I", hdr, 14)[0]
            f.seek(off_h2m)
            buf = f.read(PWS_HEIGHT_2M_DIM * PWS_HEIGHT_2M_DIM * 4)
        self.grid = np.frombuffer(buf, dtype="<f4").reshape((PWS_HEIGHT_2M_DIM, PWS_HEIGHT_2M_DIM))

    def sample(self, x_m: float, y_m: float) -> float:
        fx = (x_m - PWS_WORLD_MIN_M) / PWS_CELL_M
        fy = (y_m - PWS_WORLD_MIN_M) / PWS_CELL_M
        fx = max(0.0, min(PWS_HEIGHT_2M_DIM - 1.001, fx))
        fy = max(0.0, min(PWS_HEIGHT_2M_DIM - 1.001, fy))
        ix = int(fx)
        iy = int(fy)
        wx = fx - ix
        wy = fy - iy
        h00 = float(self.grid[iy, ix])
        h10 = float(self.grid[iy, ix + 1])
        h01 = float(self.grid[iy + 1, ix])
        h11 = float(self.grid[iy + 1, ix + 1])
        h0 = h00 + (h10 - h00) * wx
        h1 = h01 + (h11 - h01) * wx
        return h0 + (h1 - h0) * wy


# --- Props & spatial collision / ray-vs-AABB checks ------------------------

@dataclass
class PlacedProp:
    name: str
    psi_path: str
    pos: np.ndarray
    aabb_min: np.ndarray
    aabb_max: np.ndarray
    local_min: np.ndarray
    local_max: np.ndarray
    inv_world: np.ndarray
    is_solid: bool
    is_los_blocker: bool
    route_s: float
    route_dist: float
    route_idx: int

    @property
    def height_m(self) -> float:
        return float(self.aabb_max[2] - self.aabb_min[2])

    @property
    def footprint_m(self) -> float:
        return float(max(self.aabb_max[0] - self.aabb_min[0], self.aabb_max[1] - self.aabb_min[1]))

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.aabb_min + self.aabb_max)

    @property
    def psi_stem(self) -> str:
        return Path(self.psi_path).stem

    @property
    def display_name(self) -> str:
        stem = self.psi_stem
        if not stem or stem.upper() == self.name.upper():
            return self.name
        if self.name.upper() in ("MIDDLE", "START", "END") or self.name.upper().startswith("ACTOR_"):
            return f"{self.name}[{stem}]"
        return f"{self.name}[{stem}]" if len(stem) <= 32 else self.name


def compile_kw_pattern(keywords: tuple[str, ...]) -> re.Pattern[str]:
    joined = "|".join(re.escape(k) for k in keywords)
    return re.compile(rf"(?:^|[^A-Z0-9])(?:{joined})(?:$|[^A-Z0-9])")


def match_kw(text: str, pattern: re.Pattern[str]) -> bool:
    return bool(pattern.search(text.upper()))


def mesh_uri_from_fields(fields: dict[str, str]) -> str | None:
    for k in ("ResourceID", "Mesh", "FileName"):
        v = fields.get(k)
        if v and v.strip() and v.strip().upper() not in ("NONE", "NULL", "0"):
            return v.strip()
    return None


def classify_prop_solidity(name: str, psi_path: str, local_span: np.ndarray) -> tuple[bool, bool]:
    hay = f"{name} {psi_path}".upper()
    if any(tok in hay for tok in NON_SOLID_TOKENS):
        return False, False
    # Ignore completely flat ground mats / road tiles (< 0.25 m tall).
    if local_span[2] < 0.25:
        return False, False
    if any(tok in hay for tok in ARCH_TOKENS):
        # Overhead arches are kept as solid (don't place camera inside pillar), but allow aiming under/through.
        return False, False
    return True, True


def extract_props_and_aabbs(
    pkgs: PkgCollection,
    scene: PlmScene,
    stage_mask: int | None,
    route_xyz: np.ndarray,
    route_s: np.ndarray,
) -> list[PlacedProp]:
    raw_items: list[tuple[str, str, np.ndarray]] = []
    for comp in scene.components:
        if not (comp.class_name.endswith("::Mesh") or comp.class_name == "Mesh"):
            continue
        if comp.fields.get("Visible", "").strip() == "0":
            continue
        uri = mesh_uri_from_fields(comp.fields)
        if not uri:
            continue
        nidx = scene.id_to_index.get(comp.node_id)
        if nidx is None:
            continue
        node = scene.nodes[nidx]
        if not selective_load_mask_matches(node.unk16, stage_mask):
            continue
        W = scene.node_world_matrix(nidx)
        if float(np.linalg.norm(W[:3, 3])) < 1e-2:
            continue
        raw_items.append((node.name, resolve_data_uri(uri), W))

    for comp in scene.static_components:
        if not (comp.class_name.endswith("::Mesh") or comp.class_name == "Mesh"):
            continue
        if comp.fields.get("Visible", "").strip() == "0":
            continue
        uri = mesh_uri_from_fields(comp.fields)
        if not uri or comp.instance_index >= len(scene.static_instances):
            continue
        inst = scene.static_instances[comp.instance_index]
        if not selective_load_mask_matches(inst.selective_load_mask, stage_mask):
            continue
        raw_items.append((inst.name, resolve_data_uri(uri), inst.world))

    # Cache unique .PSI -> .P3D local MRsc bbox.
    bbox_cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    unique_uris = sorted({uri for _, uri, _ in raw_items})
    for uri in unique_uris:
        raw_psi = pkgs.read_bytes(uri)
        if not raw_psi:
            bbox_cache[uri] = None
            continue
        p3d_uri = read_psi_p3d_path(raw_psi)
        if not p3d_uri:
            bbox_cache[uri] = None
            continue
        raw_p3d = pkgs.read_bytes(p3d_uri)
        bbox_cache[uri] = read_p3d_bbox(raw_p3d) if raw_p3d else None

    # Pre-subsample route for fast nearest-point lookup, then refine locally.
    coarse_step = 5
    coarse_xy = route_xyz[::coarse_step, :2]
    corners_unit = np.array(
        [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)],
        dtype=np.float64,
    )

    props: list[PlacedProp] = []
    for name, uri, W in raw_items:
        pos = W[:3, 3].copy()
        bb = bbox_cache.get(uri)
        if bb is not None:
            lmin, lmax = bb
            pts = lmin[None, :] + (lmax - lmin)[None, :] * corners_unit
            wpts = (W[:3, :3] @ pts.T).T + W[:3, 3][None, :]
            wmin = wpts.min(axis=0)
            wmax = wpts.max(axis=0)
            lspan = wmax - wmin
            try:
                inv_w = np.linalg.inv(W)
            except np.linalg.LinAlgError:
                inv_w = np.eye(4, dtype=np.float64)
                inv_w[:3, 3] = -pos
                lmin, lmax = wmin - pos, wmax - pos
        else:
            lmin = np.array([-1.0, -1.0, 0.0], dtype=np.float64)
            lmax = np.array([1.0, 1.0, 2.0], dtype=np.float64)
            wmin = pos + lmin
            wmax = pos + lmax
            lspan = wmax - wmin
            inv_w = np.eye(4, dtype=np.float64)
            inv_w[:3, 3] = -pos

        d2c = np.sum((coarse_xy - pos[:2]) ** 2, axis=1)
        ci = int(np.argmin(d2c)) * coarse_step
        lo = max(0, ci - coarse_step * 2)
        hi = min(len(route_xyz), ci + coarse_step * 2 + 1)
        d2 = np.sum((route_xyz[lo:hi, :2] - pos[:2]) ** 2, axis=1)
        ri = lo + int(np.argmin(d2))
        rdist = float(math.sqrt(float(d2[ri - lo])))
        is_solid, is_los = classify_prop_solidity(name, uri, lspan)
        props.append(
            PlacedProp(
                name=name,
                psi_path=uri,
                pos=pos,
                aabb_min=wmin,
                aabb_max=wmax,
                local_min=lmin,
                local_max=lmax,
                inv_world=inv_w,
                is_solid=is_solid,
                is_los_blocker=is_los,
                route_s=float(route_s[ri]),
                route_dist=rdist,
                route_idx=ri,
            )
        )
    return props


class SpatialAabbIndex:
    """Fast AABB broadphase + exact OBB (local-space) containment & ray obstruction checker."""

    def __init__(self, props: list[PlacedProp]) -> None:
        self.props = [
            p
            for p in props
            if p.is_solid
            and p.footprint_m <= 500.0
            and "FAR_MESH" not in f"{p.name} {p.psi_path}".upper()
        ]
        if self.props:
            self.bmin = np.stack([p.aabb_min for p in self.props], axis=0)
            self.bmax = np.stack([p.aabb_max for p in self.props], axis=0)
            self.los_mask = np.array([p.is_los_blocker for p in self.props], dtype=bool)
        else:
            self.bmin = np.zeros((0, 3), dtype=np.float64)
            self.bmax = np.zeros((0, 3), dtype=np.float64)
            self.los_mask = np.zeros((0,), dtype=bool)

    def _local_point_inside(self, p: PlacedProp, pt: np.ndarray, margin: float) -> bool:
        lp = p.inv_world[:3, :3] @ pt + p.inv_world[:3, 3]
        scale = np.maximum(np.linalg.norm(p.inv_world[:3, :3], axis=1), 1e-4)
        lm = margin * scale
        return bool(np.all((lp >= p.local_min - lm) & (lp <= p.local_max + lm)))

    def inside_solid(self, pt: np.ndarray, margin: float = AABB_MARGIN_M) -> bool:
        if len(self.props) == 0:
            return False
        broad = np.all((pt[None, :] >= self.bmin - margin) & (pt[None, :] <= self.bmax + margin), axis=1)
        for idx in np.nonzero(broad)[0]:
            if self._local_point_inside(self.props[idx], pt, margin):
                return True
        return False

    def min_clearance_m(self, pt: np.ndarray) -> float:
        if len(self.props) == 0:
            return 999.0
        dx = np.maximum(np.maximum(self.bmin[:, 0] - pt[0], 0.0), pt[0] - self.bmax[:, 0])
        dy = np.maximum(np.maximum(self.bmin[:, 1] - pt[1], 0.0), pt[1] - self.bmax[:, 1])
        dz = np.maximum(np.maximum(self.bmin[:, 2] - pt[2], 0.0), pt[2] - self.bmax[:, 2])
        broad_d = np.sqrt(dx * dx + dy * dy + dz * dz)
        cand_idxs = np.nonzero(broad_d < 8.0)[0]
        best = float(np.min(broad_d)) if len(broad_d) else 999.0
        if len(cand_idxs) == 0:
            return best
        best_exact = 999.0
        for idx in cand_idxs:
            p = self.props[idx]
            lp = p.inv_world[:3, :3] @ pt + p.inv_world[:3, 3]
            clamped = np.clip(lp, p.local_min, p.local_max)
            diff_l = lp - clamped
            if np.all(np.abs(diff_l) < 1e-6):
                return 0.0
            try:
                diff_w = np.linalg.solve(p.inv_world[:3, :3], diff_l)
                d_w = float(np.linalg.norm(diff_w))
            except np.linalg.LinAlgError:
                d_w = float(broad_d[idx])
            if d_w < best_exact:
                best_exact = d_w
        return best_exact

    def _local_ray_hit(self, p: PlacedProp, origin: np.ndarray, target: np.ndarray, t_max: float, margin: float) -> bool:
        lo = p.inv_world[:3, :3] @ origin + p.inv_world[:3, 3]
        lt = p.inv_world[:3, :3] @ target + p.inv_world[:3, 3]
        ld = lt - lo
        scale = np.maximum(np.linalg.norm(p.inv_world[:3, :3], axis=1), 1e-4)
        bmin = p.local_min - margin * scale
        bmax = p.local_max + margin * scale
        tmin = 0.02
        tmax = t_max
        for ax in range(3):
            if abs(ld[ax]) < 1e-9:
                if lo[ax] < bmin[ax] or lo[ax] > bmax[ax]:
                    return False
            else:
                inv = 1.0 / ld[ax]
                t1 = (bmin[ax] - lo[ax]) * inv
                t2 = (bmax[ax] - lo[ax]) * inv
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmax < tmin:
                    return False
        return True

    def ray_blocked(self, origin: np.ndarray, target: np.ndarray, t_max: float = 0.85, skip_names: set[str] | None = None, margin: float = 0.2) -> tuple[bool, str | None]:
        if len(self.props) == 0:
            return False, None
        d = target - origin
        bmin = self.bmin - margin
        bmax = self.bmax + margin
        tmin = np.zeros(len(self.props), dtype=np.float64)
        tmax = np.full(len(self.props), t_max, dtype=np.float64)
        for ax in range(3):
            if abs(d[ax]) < 1e-9:
                outside = (origin[ax] < bmin[:, ax]) | (origin[ax] > bmax[:, ax])
                tmax[outside] = -1.0
            else:
                inv = 1.0 / d[ax]
                t1 = (bmin[:, ax] - origin[ax]) * inv
                t2 = (bmax[:, ax] - origin[ax]) * inv
                lo = np.minimum(t1, t2)
                hi = np.maximum(t1, t2)
                tmin = np.maximum(tmin, lo)
                tmax = np.minimum(tmax, hi)
        hits = self.los_mask & (tmax >= np.maximum(tmin, 0.02))
        if not np.any(hits):
            return False, None
        for idx in np.nonzero(hits)[0]:
            p = self.props[idx]
            if skip_names and (p.name in skip_names or p.display_name in skip_names or p.psi_stem.upper() in skip_names):
                continue
            if self._local_ray_hit(p, origin, target, t_max, margin):
                return True, p.display_name
        return False, None


def extract_water_planes(scene: PlmScene, stage_mask: int | None) -> list[tuple[str, np.ndarray, float]]:
    out: list[tuple[str, np.ndarray, float]] = []
    for comp in scene.components:
        is_ocean = comp.class_name.endswith("::OceanComponent")
        is_lake = comp.class_name.endswith("::LakeComponent")
        if not (is_ocean or is_lake):
            continue
        if comp.fields.get("Visible", "").strip() == "0":
            continue
        nidx = scene.id_to_index.get(comp.node_id)
        if nidx is None or not selective_load_mask_matches(scene.nodes[nidx].unk16, stage_mask):
            continue
        W = scene.node_world_matrix(nidx)
        pos = W[:3, 3].copy()
        if is_ocean:
            sx = float(comp.fields.get("Size X", "1.0") or 1.0) * 100.0
            sy = float(comp.fields.get("Size Y", "1.0") or 1.0) * 100.0
            ax = W[:3, 0] / max(float(np.linalg.norm(W[:3, 0])), 1e-6)
            ay = W[:3, 1] / max(float(np.linalg.norm(W[:3, 1])), 1e-6)
            pos = pos + ax * (sx * 0.5) + ay * (sy * 0.5)
            rad = 0.5 * max(sx, sy)
        else:
            rad = 0.5 * max(float(np.linalg.norm(W[:3, 0])), float(np.linalg.norm(W[:3, 1])))
        out.append((scene.nodes[nidx].name, pos, rad))
    return out


# --- .umap / .uexp shift cross-verifier ------------------------------------

def read_fstr_ue(buf: bytes, pos: int) -> tuple[str, int]:
    n = struct.unpack_from("<i", buf, pos)[0]
    pos += 4
    if n == 0:
        return "", pos
    if n < 0:
        cnt = -n
        s = buf[pos:pos + cnt * 2].decode("utf-16-le", "replace").rstrip("\x00")
        return s, pos + cnt * 2
    s = buf[pos:pos + n].decode("utf-8", "replace").rstrip("\x00")
    return s, pos + n


def verify_shift_against_umap(
    umap_path: Path,
    shift_m: list[float],
    props: list[PlacedProp],
    raw_items_world: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Cross-check computed wrcg_shift_m against exact RelativeLocation vectors in cooked .umap/.uexp."""
    uexp_path = umap_path.with_suffix(".uexp")
    if not umap_path.is_file() or not uexp_path.is_file():
        return {"verified": False, "reason": "missing .umap/.uexp"}
    data = umap_path.read_bytes()
    uexp = uexp_path.read_bytes()
    tag, leg = struct.unpack_from("<Ii", data, 0)
    if tag != 0x9E2A83C1 or leg not in (-9, -8):
        return {"verified": False, "reason": f"unexpected umap header tag=0x{tag:08X} leg={leg}"}
    if leg == -9:
        total_hdr, cv_count = struct.unpack_from("<ii", data, 44)
        pos = 52 + cv_count * 20
    else:
        cv_count = struct.unpack_from("<i", data, 24)[0]
        hdr_off = 28 + cv_count * 20
        total_hdr = struct.unpack_from("<i", data, hdr_off)[0]
        pos = hdr_off + 4
    _folder, pos = read_fstr_ue(data, pos)
    post_folder = pos
    pkg_flags, name_cnt, name_off = struct.unpack_from("<Iii", data, pos)
    pos += 12
    filter_ed = (pkg_flags & 0x80000000) != 0
    if leg == -9 and filter_ed:
        exp_cnt, exp_off = struct.unpack_from("<ii", data, post_folder + 28)
    else:
        scan = pos + 8
        if not filter_ed:
            _, scan = read_fstr_ue(data, scan)
        exp_cnt, exp_off = struct.unpack_from("<ii", data, scan + 8)

    names: list[str] = []
    np_pos = name_off
    for _ in range(name_cnt):
        s, np_pos = read_fstr_ue(data, np_pos)
        np_pos += 4
        names.append(s)

    # Map actor export index (1-based) -> actor name for WrcgProp_* actors.
    prop_actors: dict[int, str] = {}
    comp_exports: list[tuple[str, int, int]] = []  # (actor_name, rel_off, size)
    for ei in range(exp_cnt):
        eoff = exp_off + ei * 96
        if eoff + 96 > len(data):
            break
        _cls, _sup, _tmpl, outer, nidx, _nnum, _flags, ser_sz, ser_off = struct.unpack_from("<iiiiiiIqq", data, eoff)
        ename = names[nidx] if 0 <= nidx < len(names) else ""
        if ename.startswith("WrcgProp_"):
            prop_actors[ei + 1] = ename
        elif outer in prop_actors and ename == "StaticMeshComponent0":
            rel = ser_off - total_hdr
            if 0 <= rel and rel + ser_sz <= len(uexp):
                comp_exports.append((prop_actors[outer], rel, int(ser_sz)))

    # Index props by sanitized suffix matching prop_cook.rs actor naming.
    by_norm: dict[str, list[PlacedProp]] = {}
    for p in props:
        key = re.sub(r"[^A-Za-z0-9_]", "_", p.name).upper()
        by_norm.setdefault(key, []).append(p)
        by_norm.setdefault(p.name.upper(), []).append(p)

    # Search for exact RelativeLocation FVector(f64*3) match in StaticMeshComponent0 exports.
    shift = np.array(shift_m, dtype=np.float64)
    matches: list[dict[str, Any]] = []
    seen_actors = set()
    # Sample evenly across the actor list for start/mid/end verification.
    step = max(1, len(comp_exports) // 400)
    for actor_name, rel, sz in comp_exports[::step]:
        # Actor names look like WrcgProp_00012_<SANITIZED_NODE_NAME>
        m = re.match(r"^WrcgProp_\d+_(.+)$", actor_name)
        if not m or actor_name in seen_actors:
            continue
        suffix = m.group(1).upper()
        cands = by_norm.get(suffix)
        if not cands:
            # Handle truncated suffix matches
            cands = [p for p in props if re.sub(r"[^A-Za-z0-9_]", "_", p.name).upper().startswith(suffix[:16])]
        if not cands or len(cands) > 16:
            continue
        blob = uexp[rel:rel + sz]
        best = None
        for p in cands:
            ue_expected = np.array(
                [
                    (p.pos[0] - shift[0]) * 100.0,
                    -(p.pos[1] - shift[1]) * 100.0,
                    (p.pos[2] - shift[2]) * 100.0,
                ],
                dtype=np.float64,
            )
    # Scan 24-byte doubles for exact vector match (< 1.0 cm tolerance).
            for o in range(0, len(blob) - 24):
                vx, vy, vz = struct.unpack_from("<ddd", blob, o)
                if not (
                    math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)
                    and abs(vx) < 1e7 and abs(vy) < 1e7 and abs(vz) < 1e7
                ):
                    continue
                err = math.sqrt((vx - ue_expected[0]) ** 2 + (vy - ue_expected[1]) ** 2 + (vz - ue_expected[2]) ** 2)
                if err < 5.0:
                    recovered_shift = np.array([
                        p.pos[0] - vx * 0.01,
                        p.pos[1] + vy * 0.01,
                        p.pos[2] - vz * 0.01,
                    ])
                    if best is None or err < best["pos_err_cm"]:
                        best = {
                            "actor": actor_name,
                            "prop_name": p.name,
                            "route_s_m": round(p.route_s, 1),
                            "expected_ue_cm": [round(float(x), 3) for x in ue_expected],
                            "umap_ue_cm": [round(float(vx), 3), round(float(vy), 3), round(float(vz), 3)],
                            "pos_err_cm": round(float(err), 4),
                            "recovered_shift_m": [round(float(x), 4) for x in recovered_shift],
                        }
        if best is not None:
            seen_actors.add(actor_name)
            matches.append(best)
            if len(matches) >= 8:
                break

    if not matches:
        return {"verified": False, "reason": f"checked {len(comp_exports)} WrcgProp components, no exact match", "wrcg_prop_count": len(comp_exports)}
    errs = sorted(m["pos_err_cm"] for m in matches)
    exact_matches = [m for m in matches if m["pos_err_cm"] < 0.05]
    ref = exact_matches if exact_matches else matches
    avg_shift = np.mean([m["recovered_shift_m"] for m in ref], axis=0)
    return {
        "verified": len(exact_matches) >= 2 or (len(matches) == 1 and errs[0] < 0.05),
        "wrcg_prop_count": len(comp_exports),
        "matched_actors": len(matches),
        "exact_zero_err_actors": len(exact_matches),
        "min_pos_err_cm": round(errs[0], 4),
        "max_pos_err_cm": round(errs[-1], 4),
        "recovered_shift_m": [round(float(x), 4) for x in avg_shift],
        "samples": matches[:3],
    }


# --- Shot selection engine -------------------------------------------------

def route_tangent(route_xyz: np.ndarray, idx: int, window: int = 8) -> np.ndarray:
    a = max(0, idx - window)
    b = min(len(route_xyz) - 1, idx + window)
    d = route_xyz[b] - route_xyz[a]
    xy = np.array([d[0], d[1], 0.0], dtype=np.float64)
    norm = float(np.linalg.norm(xy))
    return xy / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def right_vec(fwd_xy: np.ndarray) -> np.ndarray:
    # RH Z-up: right = fwd x up = (fy, -fx, 0)
    return np.array([fwd_xy[1], -fwd_xy[0], 0.0], dtype=np.float64)


def route_heading_deltas(route_xyz: np.ndarray, chord_m: int = 28) -> np.ndarray:
    n = len(route_xyz)
    out = np.zeros(n, dtype=np.float64)
    if n <= chord_m * 2 + 1:
        return out
    d1 = route_xyz[chord_m:n - chord_m, :2] - route_xyz[:n - chord_m * 2, :2]
    d2 = route_xyz[chord_m * 2:, :2] - route_xyz[chord_m:n - chord_m, :2]
    l1 = np.linalg.norm(d1, axis=1)
    l2 = np.linalg.norm(d2, axis=1)
    valid = (l1 > 1.0) & (l2 > 1.0)
    cosv = np.clip(np.sum(d1[valid] * d2[valid], axis=1) / (l1[valid] * l2[valid]), -1.0, 1.0)
    out[chord_m:n - chord_m][valid] = np.degrees(np.arccos(cosv))
    return out


def validate_pose(
    pos: np.ndarray,
    look: np.ndarray,
    hf: PwsHeightfield,
    collider: SpatialAabbIndex,
    min_agl_m: float = MIN_TERRAIN_AGL_M,
    skip_names: set[str] | None = None,
    t_max: float = 0.85,
) -> tuple[bool, float, float, str | None]:
    tz = hf.sample(float(pos[0]), float(pos[1]))
    agl = float(pos[2] - tz)
    if agl < min_agl_m:
        return False, agl, 0.0, f"agl={agl:.2f}m"
    # Verify surrounding 1.5 m ring so camera never clips a steep embankment beside it.
    for dx, dy in ((1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5)):
        nz = hf.sample(float(pos[0] + dx), float(pos[1] + dy))
        if pos[2] - nz < 0.75:
            return False, agl, 0.0, "side_terrain_clip"
    if collider.inside_solid(pos, margin=AABB_MARGIN_M):
        return False, agl, 0.0, "inside_prop_aabb"
    # Check ray does not dip under terrain before reaching look-at.
    for frac in (0.2, 0.4, 0.6, 0.8):
        p = pos * (1.0 - frac) + look * frac
        if p[2] < hf.sample(float(p[0]), float(p[1])) + 0.35:
            return False, agl, 0.0, "terrain_los_clip"
    blocked, blocker = collider.ray_blocked(pos, look, t_max=t_max, skip_names=skip_names)
    if blocked:
        return False, agl, 0.0, f"los_blocked:{blocker}"
    clear_d = collider.min_clearance_m(pos)
    return True, agl, clear_d, None


def try_pose_variants(
    anchor_pos: np.ndarray,
    look_at: np.ndarray,
    fwd: np.ndarray,
    hf: PwsHeightfield,
    collider: SpatialAabbIndex,
    dists: list[float],
    lats: list[float],
    heights: list[float],
    min_agl_m: float = MIN_TERRAIN_AGL_M,
    skip_names: set[str] | None = None,
    t_max: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    r = right_vec(fwd)
    for h in heights:
        for lat in lats:
            for d in dists:
                cand = anchor_pos - fwd * d + r * lat
                tz = hf.sample(float(cand[0]), float(cand[1]))
                cz = max(float(anchor_pos[2]) + h, tz + max(min_agl_m, 1.85))
                cand_pos = np.array([cand[0], cand[1], cz], dtype=np.float64)
                if float(np.linalg.norm(look_at - cand_pos)) < 4.0:
                    continue
                ok, agl, clear_d, _ = validate_pose(
                    cand_pos, look_at, hf, collider, min_agl_m=min_agl_m, skip_names=skip_names, t_max=t_max
                )
                if ok:
                    return cand_pos, look_at, agl, clear_d
    return None


def is_far_from(s_m: float, chosen_s: list[float], min_sep_m: float) -> bool:
    return all(abs(s_m - cs) >= min_sep_m for cs in chosen_s)


def find_props(props: list[PlacedProp], keywords: tuple[str, ...], max_route_dist: float, min_height: float = 0.0, exclude_keywords: tuple[str, ...] = ()) -> list[PlacedProp]:
    # Token-boundary match so "TREE" never hits "STREET_LAMP" or "WALL" hits "SWALLOW".
    # Also allow trailing digits/underscores (e.g. "JP_WALL_02_MIDDLE", "TREE_SNOW", "CLIFF_06").
    inc = re.compile(r"(?:^|[_\-/.\s])(?:" + "|".join(re.escape(k.rstrip("_")) for k in keywords) + r")(?:$|[_\-/.\s0-9])")
    exc = re.compile(r"(?:^|[_\-/.\s])(?:" + "|".join(re.escape(k.rstrip("_")) for k in exclude_keywords) + r")(?:$|[_\-/.\s0-9])") if exclude_keywords else None
    out = []
    for p in props:
        if p.route_dist > max_route_dist or p.height_m < min_height:
            continue
        hay = f"{p.name} {p.psi_stem}".upper()
        if exc and exc.search(hay):
            continue
        if inc.search(hay):
            out.append(p)
    return out


def pick_ranked(cands: list[tuple[float, Any]], rng: random.Random | None, top_k: int = 8) -> list[Any]:
    cands.sort(key=lambda t: t[0], reverse=True)
    if rng is None or len(cands) <= 1:
        return [item for _, item in cands]
    head = [item for _, item in cands[:top_k]]
    tail = [item for _, item in cands[top_k:]]
    rng.shuffle(head)
    return head + tail


def generate_shots(
    stage_key: str,
    spec: dict[str, Any],
    scene: PlmScene,
    route_s: np.ndarray,
    route_xyz: np.ndarray,
    stage_mask: int | None,
    hf: PwsHeightfield,
    props: list[PlacedProp],
    collider: SpatialAabbIndex,
    seed_name: str,
    exclude_s: list[float],
) -> list[dict[str, Any]]:
    prefix = spec["prefix"]
    use_rng = seed_name.lower() != "set_a"
    digest = hashlib.sha256(f"{spec['stage']}:{seed_name}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big")) if use_rng else None

    total_len = float(route_s[-1])
    turn_deg = route_heading_deltas(route_xyz, chord_m=28)
    gentle_turn = route_heading_deltas(route_xyz, chord_m=70)
    water_planes = extract_water_planes(scene, stage_mask)

    chosen_s: list[float] = list(exclude_s)
    shots: list[dict[str, Any]] = []

    def add_shot(cat: str, desc: str, pos: np.ndarray, look: np.ndarray, s_m: float, agl: float, clear_d: float, target_prop: str | None = None, hfov: float = 75.0) -> None:
        idx = len(shots) + 1
        sid = f"{prefix}_{idx:02d}_{cat}"
        dist_start = float(np.linalg.norm(pos - route_xyz[0]))
        chosen_s.append(s_m)
        shots.append({
            "id": sid,
            "category": cat,
            "description": desc,
            "wrcg_pos_m": [round(float(x), 3) for x in pos],
            "wrcg_look_at_m": [round(float(x), 3) for x in look],
            "hfov_deg": hfov,
            "route_s_m": round(float(s_m), 1),
            "dist_from_start_m": round(dist_start, 1),
            "terrain_z_m": round(hf.sample(float(pos[0]), float(pos[1])), 2),
            "agl_m": round(float(agl), 2),
            "min_prop_clearance_m": round(float(clear_d), 2),
            "target_prop": target_prop,
        })

    # 1. Start straight / start arch
    def make_start() -> bool:
        arches = find_props(props, ("ARCH_START", "PLOT02_START", "PLOT01_START", "START_ARCH", "START_GATE"), max_route_dist=18.0, min_height=2.0)
        arches = [p for p in arches if p.route_s < 160.0 and "LIGHT" not in p.name.upper() and "CONE" not in p.name.upper()]
        if arches and (not exclude_s or is_far_from(arches[0].route_s, exclude_s, 10.0)):
            target_p = sorted(arches, key=lambda p: (0 if "ARCH_START" in f"{p.name} {p.psi_stem}".upper() else 1, p.route_s))[0]
            ri = target_p.route_idx
            fwd = route_tangent(route_xyz, ri)
            look = np.array([route_xyz[ri, 0], route_xyz[ri, 1], max(route_xyz[ri, 2] + 2.1, target_p.center[2] * 0.5 + route_xyz[ri, 2] * 0.5)])
            anchor = route_xyz[ri]
            dists = [20.0, 24.0, 16.0, 28.0, 12.0, -20.0, -24.0] if not use_rng else [26.0, 16.0, 32.0, 20.0, -22.0]
            lats = [0.0, 1.5, -1.5, 2.5, -2.5] if not use_rng else [2.8, -2.8, 1.2, -1.2, 0.0]
            res = try_pose_variants(anchor, look, fwd, hf, collider, dists, lats, [2.6, 3.2, 2.2, 3.8], skip_names={target_p.name, target_p.psi_stem.upper()})
            if res:
                pos, lk, agl, cd = res
                add_shot("start_arch", f"Start approach toward {target_p.display_name} (s={target_p.route_s:.0f}m)", pos, lk, target_p.route_s, agl, cd, target_p.name)
                return True
        if exclude_s:
            # Disjoint set (e.g. Set B): pick an unseen early-stage straight perspective.
            cands = [ri for ri in range(160, min(len(route_xyz) - 120, 750), 35) if is_far_from(float(route_s[ri]), chosen_s, 140.0)]
            if rng:
                rng.shuffle(cands)
            for ri in cands[:20]:
                fwd = route_tangent(route_xyz, ri)
                look = route_xyz[min(len(route_xyz) - 1, ri + 30)] + np.array([0, 0, 1.6])
                res = try_pose_variants(route_xyz[ri], look, fwd, hf, collider, [0.0, 12.0, -12.0], [0.0, 2.0, -2.0], [2.6, 3.2, 2.2])
                if res:
                    pos, lk, agl, cd = res
                    add_shot("start_arch", f"Early-stage alternate perspective (s={route_s[ri]:.0f}m)", pos, lk, float(route_s[ri]), agl, cd)
                    return True
        ri = min(len(route_xyz) - 1, 25 if use_rng else 12)
        fwd = route_tangent(route_xyz, ri)
        anchor = route_xyz[ri]
        look = route_xyz[min(len(route_xyz) - 1, ri + 24)] + np.array([0, 0, 1.6])
        res = try_pose_variants(anchor, look, fwd, hf, collider, [16.0, 20.0, 12.0], [0.0, 1.8, -1.8], [2.6, 3.2, 2.2])
        if res:
            pos, lk, agl, cd = res
            add_shot("start_arch", f"Start straight approach (s={route_s[ri]:.0f}m)", pos, lk, float(route_s[ri]), agl, cd)
            return True
        return False

    # 2. Road-edge & curb closeup (1.85-2.2m height!)
    def make_road_edge() -> bool:
        kerbs = find_props(props, CATEGORY_KEYWORDS["road_edge_curb"], max_route_dist=10.0, min_height=0.05)
        scored: list[tuple[float, tuple[int, str | None, str | None, float]]] = []
        for p in kerbs:
            if not is_far_from(p.route_s, chosen_s, 140.0):
                continue
            if p.route_s < 80.0 or p.route_s > total_len - 120.0:
                continue
            sc = 100.0 - p.route_dist * 3.0 + min(float(turn_deg[p.route_idx]), 40.0)
            scored.append((sc, (p.route_idx, p.name, p.display_name, p.route_s)))
        if not scored:
            for ri in range(120, len(route_xyz) - 150, 35):
                s_m = float(route_s[ri])
                if not is_far_from(s_m, chosen_s, 140.0):
                    continue
                if 0.12 * total_len <= s_m <= 0.65 * total_len:
                    sc = float(turn_deg[ri])
                    scored.append((sc, (ri, None, None, s_m)))
        for ri, pname, pdisp, s_m in pick_ranked(scored, rng, top_k=12)[:25]:
            fwd = route_tangent(route_xyz, ri)
            r = right_vec(fwd)
            side = 1.0 if (not use_rng or rng.random() > 0.5) else -1.0
            for sgn in (side, -side):
                look_ri = min(len(route_xyz) - 1, ri + 14)
                look = route_xyz[look_ri] + r * (sgn * 2.4) + np.array([0, 0, 0.25])
                anchor = route_xyz[ri]
                res = try_pose_variants(anchor, look, fwd, hf, collider, [0.0, 2.0, -2.0], [sgn * 2.8, sgn * 3.4, sgn * 2.2], [1.95, 2.1, 1.85], min_agl_m=1.8, t_max=0.85)
                if res:
                    pos, lk, agl, cd = res
                    if agl <= 2.35:
                        tag = f"near {pdisp} " if pdisp else ""
                        add_shot("road_edge_curb", f"Low road-edge & verge closeup {tag}(s={s_m:.0f}m, agl={agl:.2f}m)", pos, lk, s_m, agl, cd, pname, hfov=72.0)
                        return True
        return False

    # 3. Retaining wall / cliff cut-slope
    def make_wall_cliff() -> bool:
        walls = find_props(props, CATEGORY_KEYWORDS["retaining_wall_cliff"], max_route_dist=24.0, min_height=1.5)
        scored: list[tuple[float, PlacedProp]] = []
        for p in walls:
            if not is_far_from(p.route_s, chosen_s, 140.0):
                continue
            hay = f"{p.name} {p.psi_stem}".upper()
            bonus = 0.0
            if "JP_WALL_02" in hay or "WALL_02" in hay:
                bonus += 70.0
            elif "SNOW_WALL" in hay or "SNOWBANK" in hay:
                bonus += 60.0
            elif "CLIFF" in hay or "FALAISE" in hay:
                bonus += 48.0
            elif "RETAIN" in hay or "BUTTRESS" in hay:
                bonus += 45.0
            elif "STONE" in hay or "ROCKWALL" in hay or "JP_WALL" in hay:
                bonus += 35.0
            sc = bonus + min(p.height_m * 4.0, 35.0) + min(p.footprint_m, 25.0) - p.route_dist * 1.5
            scored.append((sc, p))
        for p in pick_ranked(scored, rng, top_k=14)[:30]:
            ri = p.route_idx
            fwd = route_tangent(route_xyz, ri)
            to_wall = p.center[:2] - route_xyz[ri, :2]
            side = -1.0 if np.dot(to_wall, right_vec(fwd)[:2]) > 0 else 1.0  # put camera on opposite road side
            look = np.array([p.center[0], p.center[1], max(route_xyz[ri, 2] + 1.8, min(p.center[2], route_xyz[ri, 2] + 5.0))])
            anchor = route_xyz[ri]
            res = try_pose_variants(
                anchor, look, fwd, hf, collider,
                [14.0, 18.0, -14.0, 10.0, -18.0],
                [side * 2.5, 0.0, side * 4.0, -side * 1.5],
                [2.4, 3.2, 4.2, 2.0],
                skip_names={p.name},
            )
            if res:
                pos, lk, agl, cd = res
                add_shot("retaining_wall_cliff", f"Retaining wall / cut-slope {p.display_name} (h={p.height_m:.1f}m, s={p.route_s:.0f}m)", pos, lk, p.route_s, agl, cd, p.name)
                return True
        # Fallback for flat/snowy stages without wall props (e.g. Sweden snowbanks): steepest lateral terrain cut!
        best = []
        for ri in range(100, len(route_xyz) - 100, 30):
            s_m = float(route_s[ri])
            if not is_far_from(s_m, chosen_s, 140.0):
                continue
            fwd = route_tangent(route_xyz, ri)
            r = right_vec(fwd)
            hl = hf.sample(float(route_xyz[ri, 0] - r[0] * 10.0), float(route_xyz[ri, 1] - r[1] * 10.0)) - route_xyz[ri, 2]
            hr = hf.sample(float(route_xyz[ri, 0] + r[0] * 10.0), float(route_xyz[ri, 1] + r[1] * 10.0)) - route_xyz[ri, 2]
            slope = max(hl, hr)
            best.append((slope, (ri, 1.0 if hr > hl else -1.0, s_m)))
        for ri, sgn, s_m in pick_ranked(best, rng, top_k=10)[:20]:
            fwd = route_tangent(route_xyz, ri)
            r = right_vec(fwd)
            look = route_xyz[min(len(route_xyz) - 1, ri + 12)] + r * (sgn * 8.0) + np.array([0, 0, 2.0])
            res = try_pose_variants(route_xyz[ri], look, fwd, hf, collider, [14.0, 18.0, 10.0], [-sgn * 2.5, 0.0], [2.4, 3.0, 2.0])
            if res:
                pos, lk, agl, cd = res
                add_shot("retaining_wall_cliff", f"Cut-slope / snowbank embankment (s={s_m:.0f}m)", pos, lk, s_m, agl, cd)
                return True
        return False

    # 4. Water / bridge / ambulance bay
    def make_water_bridge_amb() -> bool:
        hits = find_props(
            props, CATEGORY_KEYWORDS["water_bridge_ambulance"],
            max_route_dist=55.0, min_height=0.3,
            exclude_keywords=("WATERTOWER", "WATER_TOWER", "RIVERBIRCH"),
        )
        scored: list[tuple[float, tuple[str, str, np.ndarray, int, float]]] = []
        for p in hits:
            if not is_far_from(p.route_s, chosen_s, 140.0):
                continue
            hay = f"{p.name} {p.psi_stem}".upper()
            bonus = 0.0
            if "AMBULANCE" in hay:
                bonus = 95.0
            elif "BRIDGE" in hay or "VIADUCT" in hay or "PONT" in hay:
                bonus = 82.0
            elif any(k in hay for k in ("RIVER_FORD", "RIVER", "LAKE", "DAM", "PIER", "DOCK")):
                bonus = 72.0
            else:
                bonus = 45.0
            sc = bonus - p.route_dist * 1.2 + min(p.footprint_m, 20.0)
            scored.append((sc, (p.name, p.display_name, p.center, p.route_idx, p.route_s)))

        for wname, wpos, wrad in water_planes:
            d2 = np.sum((route_xyz[:, :2] - wpos[:2]) ** 2, axis=1)
            ri = int(np.argmin(d2))
            dist = max(0.0, math.sqrt(float(d2[ri])) - wrad)
            if dist < 80.0 and is_far_from(float(route_s[ri]), chosen_s, 140.0):
                scored.append((85.0 - dist * 0.8, (wname, wname, wpos, ri, float(route_s[ri]))))

        # Fallback if stage has zero water/bridge/ambulance props near route: service/marshal bay or village tent
        if not scored:
            bays = find_props(props, ("TENT", "SERVICE", "MARSHAL", "PARKING", "GARAGE", "SHED", "TRUCK", "VAN"), max_route_dist=28.0, min_height=1.2)
            for p in bays:
                if is_far_from(p.route_s, chosen_s, 140.0):
                    scored.append((30.0 - p.route_dist + min(p.footprint_m, 12.0), (p.name, p.display_name, p.center, p.route_idx, p.route_s)))

        for tname, tdisp, tcenter, ri, s_m in pick_ranked(scored, rng, top_k=12)[:30]:
            fwd = route_tangent(route_xyz, ri)
            look = np.array([tcenter[0], tcenter[1], max(route_xyz[ri, 2] + 0.8, float(tcenter[2]))])
            # Clamp look target slightly toward road if water plane center is very far away.
            vec = look[:2] - route_xyz[ri, :2]
            vlen = float(np.linalg.norm(vec))
            if vlen > 65.0:
                look[:2] = route_xyz[ri, :2] + vec * (65.0 / vlen)
            res = try_pose_variants(
                route_xyz[ri], look, fwd, hf, collider,
                [16.0, -16.0, 22.0, -22.0, 10.0, -10.0, 28.0, -28.0],
                [0.0, 2.5, -2.5, 4.5, -4.5],
                [2.8, 3.8, 5.5, 2.1, 7.5],
                skip_names={tname},
            )
            if res:
                pos, lk, agl, cd = res
                add_shot("water_bridge_ambulance", f"Water / bridge / bay view of {tdisp} (s={s_m:.0f}m)", pos, lk, s_m, agl, cd, tname)
                return True
        return False

    # 5. Road-to-road junction / hairpin
    def make_junction_hairpin() -> bool:
        # Detect true self-approach junctions (points >= 180m apart in s, <= 35m in XY) + sharpest hairpins.
        n = len(route_xyz)
        step = 10
        sub_xy = route_xyz[::step, :2]
        scored: list[tuple[float, tuple[int, str, float]]] = []
        for i in range(0, len(sub_xy)):
            ri = i * step
            s_m = float(route_s[ri])
            if not is_far_from(s_m, chosen_s, 140.0):
                continue
            # Check distant loop/junction proximity.
            j_min = i + int(180 / step)
            j_max = min(len(sub_xy), i + int(1800 / step))
            if j_min < j_max:
                d = np.linalg.norm(sub_xy[j_min:j_max] - sub_xy[i], axis=1)
                md = float(np.min(d)) if len(d) else 999.0
                if md < 35.0:
                    scored.append((180.0 - md * 2.0, (ri, f"Y-junction/loop ({md:.0f}m gap)", s_m)))
            if 40 <= ri <= n - 40 and turn_deg[ri] >= 55.0:
                scored.append((float(turn_deg[ri]), (ri, f"hairpin ({turn_deg[ri]:.0f}deg)", s_m)))
        # Also boost explicit junction/intersection props.
        jprops = find_props(props, ("JUNCTION", "CROSS", "INTERSECT", "HAIRPIN", "CARREFOUR"), max_route_dist=30.0)
        for p in jprops:
            if is_far_from(p.route_s, chosen_s, 140.0):
                scored.append((110.0 - p.route_dist, (p.route_idx, f"junction near {p.name}", p.route_s)))

        for ri, label, s_m in pick_ranked(scored, rng, top_k=12)[:25]:
            fwd = route_tangent(route_xyz, ri)
            look = route_xyz[ri] + np.array([0, 0, 1.0])
            res = try_pose_variants(
                route_xyz[ri], look, fwd, hf, collider,
                [24.0, 30.0, 18.0, -24.0, 36.0],
                [0.0, 4.0, -4.0, 7.0, -7.0],
                [5.5, 4.0, 7.5, 3.2, 10.0],
            )
            if res:
                pos, lk, agl, cd = res
                add_shot("junction_hairpin", f"Junction / hairpin: {label} (s={s_m:.0f}m)", pos, lk, s_m, agl, cd)
                return True
        return False

    # 6. Trackside trees, bushes & wildflowers
    def make_vegetation() -> bool:
        veg = find_props(
            props, CATEGORY_KEYWORDS["trees_bushes_flowers"],
            max_route_dist=20.0, min_height=0.3,
            exclude_keywords=("TREE_BASKET", "STREET_LAMP"),
        )
        bins: dict[int, list[PlacedProp]] = {}
        for p in veg:
            b = int(p.route_s // 50.0)
            bins.setdefault(b, []).append(p)
        scored: list[tuple[float, tuple[int, str | None, str | None, float]]] = []
        for b, items in bins.items():
            mid = sorted(items, key=lambda p: p.route_dist)[0]
            if not is_far_from(mid.route_s, chosen_s, 140.0):
                continue
            sc = len(items) * 8.0 + sum(1.0 for p in items if p.route_dist < 10.0) * 5.0
            scored.append((sc, (mid.route_idx, mid.name, mid.display_name, mid.route_s)))
        if not scored:
            for ri in range(int(0.2 * len(route_xyz)), int(0.8 * len(route_xyz)), 50):
                s_m = float(route_s[ri])
                if is_far_from(s_m, chosen_s, 140.0):
                    scored.append((50.0 - abs(s_m - 0.5 * total_len) / total_len * 20.0, (ri, None, None, s_m)))
        for ri, pname, pdisp, s_m in pick_ranked(scored, rng, top_k=14)[:25]:
            fwd = route_tangent(route_xyz, ri)
            r = right_vec(fwd)
            target_p = next((p for p in veg if p.name == pname), None) if pname else None
            if target_p:
                side = 1.0 if np.dot(target_p.center[:2] - route_xyz[ri, :2], r[:2]) >= 0 else -1.0
                look = route_xyz[min(len(route_xyz) - 1, ri + 16)] + r * (side * 6.0) + np.array([0, 0, 2.0])
            else:
                side = 1.0 if (not use_rng or rng.random() > 0.5) else -1.0
                look = route_xyz[min(len(route_xyz) - 1, ri + 18)] + r * (side * 5.0) + np.array([0, 0, 1.8])
            res = try_pose_variants(
                route_xyz[ri], look, fwd, hf, collider,
                [12.0, 16.0, 8.0, -12.0, -16.0, 20.0],
                [-side * 2.0, 0.0, -side * 3.2, side * 1.0],
                [2.2, 2.6, 2.0, 3.0, 3.5],
            )
            if res:
                pos, lk, agl, cd = res
                tlabel = f"near {pdisp} " if pdisp else ""
                add_shot("trees_bushes_flowers", f"Trackside trees/bushes/foliage {tlabel}(s={s_m:.0f}m)", pos, lk, s_m, agl, cd, pname)
                return True
        return False

    # 7. Mid-stage fast straight / sweep perspective
    def make_fast_straight() -> bool:
        poles = find_props(props, CATEGORY_KEYWORDS["straight_furniture"], max_route_dist=18.0, min_height=1.5)
        pole_bins: dict[int, int] = {}
        for p in poles:
            b = int(p.route_s // 80.0)
            pole_bins[b] = pole_bins.get(b, 0) + 1
        lo_i = int(0.28 * len(route_xyz))
        hi_i = int(0.76 * len(route_xyz))
        scored: list[tuple[float, tuple[int, float]]] = []
        for ri in range(lo_i, hi_i, 30):
            s_m = float(route_s[ri])
            if not is_far_from(s_m, chosen_s, 140.0):
                continue
            straightness = max(0.0, 45.0 - float(gentle_turn[ri]) * 2.0)
            p_bonus = min(pole_bins.get(int(s_m // 80.0), 0) * 3.0, 18.0)
            scored.append((straightness + p_bonus, (ri, s_m)))
        for ri, s_m in pick_ranked(scored, rng, top_k=14)[:25]:
            fwd = route_tangent(route_xyz, ri)
            look_ri = min(len(route_xyz) - 1, ri + 110)
            look = route_xyz[look_ri] + np.array([0, 0, 1.8])
            res = try_pose_variants(
                route_xyz[ri], look, fwd, hf, collider,
                [0.0, 8.0, -8.0],
                [0.0, 1.4, -1.4, 2.5, -2.5],
                [2.8, 3.4, 2.3],
                t_max=0.85,
            )
            if res:
                pos, lk, agl, cd = res
                add_shot("fast_straight_sweep", f"Mid-stage fast straight/sweep horizon (s={s_m:.0f}m)", pos, lk, s_m, agl, cd)
                return True
        return False

    # 8. Elevated panoramic valley overlook (15-30m above road!)
    def make_valley_overlook() -> bool:
        lo_i = int(0.20 * len(route_xyz))
        hi_i = int(0.82 * len(route_xyz))
        scored: list[tuple[float, tuple[int, float, float]]] = []
        for ri in range(lo_i, hi_i, 45):
            s_m = float(route_s[ri])
            if not is_far_from(s_m, chosen_s, 160.0):
                continue
            fwd = route_tangent(route_xyz, ri)
            r = right_vec(fwd)
            # Measure open valley drop on left vs right at 80 m and 160 m.
            left_drop = route_xyz[ri, 2] - 0.5 * (
                hf.sample(float(route_xyz[ri, 0] - r[0] * 80.0), float(route_xyz[ri, 1] - r[1] * 80.0))
                + hf.sample(float(route_xyz[ri, 0] - r[0] * 160.0), float(route_xyz[ri, 1] - r[1] * 160.0))
            )
            right_drop = route_xyz[ri, 2] - 0.5 * (
                hf.sample(float(route_xyz[ri, 0] + r[0] * 80.0), float(route_xyz[ri, 1] + r[1] * 80.0))
                + hf.sample(float(route_xyz[ri, 0] + r[0] * 160.0), float(route_xyz[ri, 1] + r[1] * 160.0))
            )
            best_drop = max(left_drop, right_drop)
            side = -1.0 if left_drop >= right_drop else 1.0
            scored.append((best_drop + float(route_xyz[ri, 2]) * 0.05, (ri, side, s_m)))
        for ri, side, s_m in pick_ranked(scored, rng, top_k=14)[:25]:
            fwd = route_tangent(route_xyz, ri)
            look_ri = min(len(route_xyz) - 1, ri + 65)
            look = route_xyz[look_ri] + np.array([0, 0, -2.0])
            res = try_pose_variants(
                route_xyz[ri], look, fwd, hf, collider,
                [42.0, 32.0, 52.0, -38.0],
                [-side * 18.0, side * 14.0, 0.0, -side * 28.0],
                [22.0, 26.0, 18.0, 29.0],
                min_agl_m=15.0,
                t_max=0.85,
            )
            if res:
                pos, lk, agl, cd = res
                add_shot("valley_overlook", f"Elevated panoramic valley overlook (agl={agl:.1f}m, s={s_m:.0f}m)", pos, lk, s_m, agl, cd, hfov=80.0)
                return True
        return False

    # 9. Tight corner / embankment foliage closeup
    def make_tight_corner_embankment() -> bool:
        cands_p = find_props(props, CATEGORY_KEYWORDS["embankment_rock_foliage"], max_route_dist=18.0, min_height=0.5)
        bin_score: dict[int, float] = {}
        bin_prop: dict[int, PlacedProp] = {}
        for p in cands_p:
            b = int(p.route_s // 40.0)
            bin_score[b] = bin_score.get(b, 0.0) + 1.0
            if b not in bin_prop or p.route_dist < bin_prop[b].route_dist:
                bin_prop[b] = p
        scored: list[tuple[float, tuple[int, str | None, str | None, float]]] = []
        for ri in range(60, len(route_xyz) - 60, 25):
            s_m = float(route_s[ri])
            if not is_far_from(s_m, chosen_s, 160.0):
                continue
            b = int(s_m // 40.0)
            pb = bin_prop.get(b)
            sc = float(turn_deg[ri]) * 1.4 + min(bin_score.get(b, 0.0) * 6.0, 30.0)
            scored.append((sc, (ri, pb.name if pb else None, pb.display_name if pb else None, s_m)))
        for ri, pname, pdisp, s_m in pick_ranked(scored, rng, top_k=14)[:25]:
            fwd = route_tangent(route_xyz, ri)
            r = right_vec(fwd)
            hl = hf.sample(float(route_xyz[ri, 0] - r[0] * 12.0), float(route_xyz[ri, 1] - r[1] * 12.0)) - route_xyz[ri, 2]
            hr = hf.sample(float(route_xyz[ri, 0] + r[0] * 12.0), float(route_xyz[ri, 1] + r[1] * 12.0)) - route_xyz[ri, 2]
            side = 1.0 if hr >= hl else -1.0
            look = route_xyz[min(len(route_xyz) - 1, ri + 16)] + r * (side * 5.0) + np.array([0, 0, 1.0])
            res = try_pose_variants(
                route_xyz[ri], look, fwd, hf, collider,
                [10.0, 14.0, 6.0, -10.0],
                [-side * 2.2, 0.0, -side * 3.5],
                [2.1, 2.5, 1.9, 2.9],
            )
            if res:
                pos, lk, agl, cd = res
                tlabel = f"near {pdisp} " if pdisp else ""
                add_shot("tight_corner_embankment", f"Tight corner embankment/foliage closeup {tlabel}({turn_deg[ri]:.0f}deg, s={s_m:.0f}m)", pos, lk, s_m, agl, cd, pname, hfov=72.0)
                return True
        return False

    # 10. Late-stage / finish arch or tunnel approach
    def make_finish_tunnel() -> bool:
        tunnels = find_props(props, ("TUNNEL", "GALLERY", "PORTAL"), max_route_dist=25.0, min_height=2.0)
        scored: list[tuple[float, tuple[str, str, int, float, np.ndarray]]] = []
        for p in tunnels:
            if is_far_from(p.route_s, chosen_s, 140.0):
                # Prefer tunnel start/portal slightly over middle/end pieces.
                portal_bonus = 20.0 if ("START" in f"{p.name} {p.psi_stem}".upper() or "END" in f"{p.name} {p.psi_stem}".upper()) else 0.0
                scored.append((130.0 + portal_bonus + min(p.footprint_m, 20.0) - p.route_dist, (p.name, p.display_name, p.route_idx, p.route_s, p.center)))
        finishes = find_props(props, ("ARCH_FINISH", "ARCH_END", "FINISH", "PLOT02_END", "PLOT01_END", "PLOT_END"), max_route_dist=20.0, min_height=2.0)
        for p in finishes:
            if p.route_s > total_len * 0.7 and is_far_from(p.route_s, chosen_s, 140.0):
                scored.append((105.0 - p.route_dist, (p.name, p.display_name, p.route_idx, p.route_s, p.center)))
        if not scored:
            blds = find_props(props, CATEGORY_KEYWORDS["buildings"], max_route_dist=35.0, min_height=2.5)
            for p in blds:
                if p.route_s > total_len * 0.78 and is_far_from(p.route_s, chosen_s, 120.0):
                    scored.append((60.0 + min(p.height_m * 2.0, 20.0) - p.route_dist, (p.name, p.display_name, p.route_idx, p.route_s, p.center)))
        for tname, tdisp, ri, s_m, tc in pick_ranked(scored, rng, top_k=10)[:25]:
            fwd = route_tangent(route_xyz, ri)
            hay = tdisp.upper()
            if "TUNNEL" in hay or "ARCH" in hay or "FINISH" in hay:
                look = np.array([route_xyz[ri, 0], route_xyz[ri, 1], max(route_xyz[ri, 2] + 2.0, min(float(tc[2]), route_xyz[ri, 2] + 4.0))])
                skip = {tname}
            else:
                look = np.array([tc[0], tc[1], route_xyz[ri, 2] + 2.5])
                skip = {tname}
            res = try_pose_variants(
                route_xyz[ri], look, fwd, hf, collider,
                [24.0, 30.0, 18.0, 36.0, -24.0, -30.0],
                [0.0, 1.8, -1.8, 3.0, -3.0],
                [2.8, 3.4, 2.2, 4.2],
                skip_names=skip,
            )
            if res:
                pos, lk, agl, cd = res
                add_shot("tunnel_finish_approach", f"Late-stage / tunnel / finish approach to {tdisp} (s={s_m:.0f}m)", pos, lk, s_m, agl, cd, tname)
                return True
        # Final route-end fallback (respects exclude_s when generating disjoint sets).
        end_cands = [max(0, len(route_xyz) - 30)]
        if exclude_s:
            late = [ri for ri in range(int(total_len * 0.72), max(int(total_len * 0.72) + 1, len(route_xyz) - 120), 40) if is_far_from(float(route_s[ri]), chosen_s, 140.0)]
            if rng:
                rng.shuffle(late)
            end_cands = late + end_cands
        for ri in end_cands[:20]:
            if exclude_s and not is_far_from(float(route_s[ri]), chosen_s, 100.0):
                continue
            fwd = route_tangent(route_xyz, ri)
            look = route_xyz[min(len(route_xyz) - 1, ri + 20)] + np.array([0, 0, 1.8])
            res = try_pose_variants(route_xyz[ri], look, fwd, hf, collider, [20.0, 26.0, 14.0, 0.0], [0.0, 2.0, -2.0], [2.8, 3.4, 2.2])
            if res:
                pos, lk, agl, cd = res
                add_shot("tunnel_finish_approach", f"Late-stage finish approach (s={route_s[ri]:.0f}m)", pos, lk, float(route_s[ri]), agl, cd)
                return True
        return False

    builders = [
        ("start_arch", make_start),
        ("road_edge_curb", make_road_edge),
        ("retaining_wall_cliff", make_wall_cliff),
        ("water_bridge_ambulance", make_water_bridge_amb),
        ("junction_hairpin", make_junction_hairpin),
        ("trees_bushes_flowers", make_vegetation),
        ("fast_straight_sweep", make_fast_straight),
        ("valley_overlook", make_valley_overlook),
        ("tight_corner_embankment", make_tight_corner_embankment),
        ("tunnel_finish_approach", make_finish_tunnel),
    ]
    for name, fn in builders:
        ok = fn()
        if not ok:
            print(f"  WARN [{stage_key}]: primary builder failed for {name}, using safe route fallback", file=sys.stderr)
            for ri in range(100, len(route_xyz) - 100, 120):
                s_m = float(route_s[ri])
                if not is_far_from(s_m, chosen_s, 100.0):
                    continue
                fwd = route_tangent(route_xyz, ri)
                look = route_xyz[min(len(route_xyz) - 1, ri + 25)] + np.array([0, 0, 1.6])
                res = try_pose_variants(route_xyz[ri], look, fwd, hf, collider, [0.0, 8.0], [0.0, 2.0, -2.0], [2.6, 3.4])
                if res:
                    pos, lk, agl, cd = res
                    add_shot(name, f"Fallback unobstructed view (s={s_m:.0f}m)", pos, lk, s_m, agl, cd)
                    break
    return shots


def load_wrcg_root(override: Path | None) -> Path:
    if override:
        return override
    cfg_path = REPO_ROOT / "custom" / "installs.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("wrcg"):
            return Path(cfg["wrcg"])
    return Path(r"D:\SteamLibrary\steamapps\common\WRC Generations - The FIA WRC Official Game")


def process_stage(
    pkgs: PkgCollection,
    wrcg_root: Path,
    stage_key: str,
    spec: dict[str, Any],
    out_path: Path,
    seed_name: str,
    exclude_path: Path | None,
    width: int,
    height: int,
    hfov_deg: float,
    settle_ms: int,
) -> dict[str, Any]:
    level = spec["wrcg_level"]
    plm_vpath = f"WIN32/LEVELS/{level}/{level}.PLM"
    raw_plm = pkgs.read_bytes(plm_vpath)
    if not raw_plm:
        raise FileNotFoundError(f"PLM not found in WRCG: {plm_vpath}")
    scene = PlmScene(raw_plm)
    sp_name, route_s, route_xyz, stage_mask, s_mark, e_mark = extract_route_centerline(scene, spec.get("spline_hint"))
    shift_m = compute_route_shift(route_xyz)
    hf = PwsHeightfield(wrcg_root, level)
    props = extract_props_and_aabbs(pkgs, scene, stage_mask, route_xyz, route_s)
    collider = SpatialAabbIndex(props)

    build_dir = REPO_ROOT / spec["build_dir"]
    summary_path = build_dir / "summary.json"
    expected_samples = None
    umap_path = None
    if summary_path.is_file():
        sdata = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_samples = sdata.get("route_samples")
        stage_name = sdata.get("stage_name")
        if stage_name:
            cand = build_dir / "legacy" / "acr" / "Content" / "Levels" / f"{stage_name}.umap"
            if cand.is_file():
                umap_path = cand

    umap_check = verify_shift_against_umap(umap_path, shift_m, props) if umap_path else {"verified": False, "reason": "no umap"}

    exclude_s: list[float] = []
    if exclude_path and exclude_path.is_file():
        ex = json.loads(exclude_path.read_text(encoding="utf-8"))
        exclude_s = [float(s["route_s_m"]) for s in ex.get("shots", []) if "route_s_m" in s]

    shots = generate_shots(stage_key, spec, scene, route_s, route_xyz, stage_mask, hf, props, collider, seed_name, exclude_s)

    # Final hard verification pass across every emitted shot.
    for s in shots:
        pos = np.array(s["wrcg_pos_m"], dtype=np.float64)
        lk = np.array(s["wrcg_look_at_m"], dtype=np.float64)
        ok, agl, cd, reason = validate_pose(pos, lk, hf, collider, skip_names={s["target_prop"]} if s.get("target_prop") else None)
        if not ok:
            print(f"  ALERT [{stage_key}/{s['id']}]: final verify flagged {reason} (agl={agl:.2f}, clear={cd:.2f})", file=sys.stderr)

    doc = {
        "stage": spec["stage"],
        "acr_stage_variant": spec["acr_stage_variant"],
        "wrcg_level": level,
        "spline_node": sp_name,
        "seed": seed_name,
        "route_samples": int(len(route_xyz)),
        "expected_route_samples": expected_samples,
        "start_marker": s_mark,
        "end_marker": e_mark,
        "wrcg_shift_m": [round(float(x), 4) for x in shift_m],
        "umap_shift_check": umap_check,
        "width": width,
        "height": height,
        "hfov_deg": hfov_deg,
        "settle_ms": settle_ms,
        "shots": shots,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate collision-checked autocam shotlists from WRCG assets.")
    parser.add_argument("--stage", choices=sorted(STAGE_PRESETS), default=None, help="Single stage preset to generate")
    parser.add_argument("--all", action="store_true", help="Generate shotlists for all 5 installed Rust stages")
    parser.add_argument("--seed", default="set_a", help="Deterministic set name (set_a = canonical; set_b = alternate unseen)")
    parser.add_argument("--exclude", type=Path, default=None, help="Optional existing shotlist JSON to avoid overlapping route_s_m windows")
    parser.add_argument("--exclude-dir", type=Path, default=None, help="Directory of prior shotlists (matched by filename) when using --all")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (single stage)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to work/autocam/<seed>)")
    parser.add_argument("--wrcg-root", type=Path, default=None, help="Override WRCG install root")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--hfov", type=float, default=75.0)
    parser.add_argument("--settle-ms", type=int, default=2200)
    args = parser.parse_args(argv)

    if not args.all and not args.stage:
        parser.error("Specify --stage <name> or --all")

    wrcg_root = load_wrcg_root(args.wrcg_root)
    print(f"Indexing WRCG PKGs under {wrcg_root / 'WIN32' / 'PKG'} ...")
    pkgs = PkgCollection(wrcg_root)
    print(f"  indexed {len(pkgs.index)} virtual entries")

    targets = list(STAGE_PRESETS.keys()) if args.all else [args.stage]
    out_dir = args.out_dir or (REPO_ROOT / "work" / "autocam" / args.seed)

    for key in targets:
        spec = STAGE_PRESETS[key]
        out_path = args.out if (args.out and not args.all) else (out_dir / spec["out_name"])
        ex_path = args.exclude
        if ex_path is None and args.exclude_dir:
            cand = args.exclude_dir / spec["out_name"]
            if cand.is_file():
                ex_path = cand
        doc = process_stage(
            pkgs, wrcg_root, key, spec, out_path,
            seed_name=args.seed, exclude_path=ex_path,
            width=args.width, height=args.height, hfov_deg=args.hfov, settle_ms=args.settle_ms,
        )
        uc = doc["umap_shift_check"]
        sample_ok = "MATCH" if doc["route_samples"] == doc["expected_route_samples"] else f"DIFF({doc['expected_route_samples']})"
        print(
            f"[{key}] spline={doc['spline_node']} samples={doc['route_samples']}({sample_ok}) "
            f"shift={doc['wrcg_shift_m']} umap_ok={uc.get('verified')} exact={uc.get('exact_zero_err_actors')}/{uc.get('matched_actors')} min_err={uc.get('min_pos_err_cm')}cm "
            f"shots={len(doc['shots'])} -> {out_path}"
        )
        for s in doc["shots"]:
            print(f"    {s['id']:32s} s={s['route_s_m']:6.1f}m agl={s['agl_m']:5.2f}m clr={s['min_prop_clearance_m']:5.2f}m  {s['description']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
