#!/usr/bin/env python3
"""WRCG AutoCam driver for WRC Generations v1.5.26.0 (offline).

Boots WRCG windowed via Steam, injects wrcg_autocam.dll, loads a rally stage
through the engine's Lua API, confirms the PreStage screen, engages the engine
FreeCam, teleports to every wrcg_pos_m / wrcg_look_at_m in an ACR capture
manifest or shotlist, hides HUD/UI, and captures the exact D3D12 backbuffer
(full resolution, no window decorations, no HDR screen blowout).

Only Python standard library is required.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone

TOOL_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parent.parent
DLL_PATH = TOOL_DIR / "bin" / "wrcg_autocam.dll"
INJECTOR_PATH = TOOL_DIR / "bin" / "wrcg_injector.exe"
IPC_DIR = pathlib.Path(os.environ.get("LOCALAPPDATA", os.environ.get("TEMP", "."))) / "WrcgAutoCam"

# WRCG.exe v1.5.26.0 (image base 0x140000000) offsets used by the driver.
RVA_ENGINE = 0x1D49C40
RVA_LUA_SCRIPT = 0x1C9F370
RVA_EVENT_MGR = 0x1C61660
RVA_MSGBOX_MGR = 0x1C8B198
RVA_ON_VALIDATE_BUTTON = 0x671D00
RVA_MSGBOX_CLOSE_ALL = 0xAB7FA0
RVA_TOGGLE_FREECAM = 0xFCB1F0
VT_ENGINE_GET_CAMERA = 0x608
STATIC_BASE = 0x140000000
PRESTAGE_VT_STATIC = 0x141707D20

# Rally_01..Rally_21 order in WRCG's stage database.
RALLY_INDEX = {
    "montecarlo": 0,
    "sweden": 1,
    "croatia": 2,
    "portugal": 3,
    "italia": 4,
    "italy": 4,
    "kenya": 5,
    "estonie": 6,
    "estonia": 6,
    "finland": 7,
    "belgium": 8,
    "greece": 9,
    "newzealand": 10,
    "espana": 11,
    "spain": 11,
    "japan": 12,
    "argentina": 13,
    "chile": 14,
    "deutschland": 15,
    "germany": 15,
    "mexico": 16,
    "sanremo": 17,
    "corse": 18,
    "turkey": 19,
    "wales": 20,
}


def log(msg: str) -> None:
    print(f"[wrcg-autocam] {msg}", flush=True)


def game_install_dir() -> pathlib.Path:
    installs = REPO_ROOT / "custom" / "installs.json"
    if installs.is_file():
        try:
            data = json.loads(installs.read_text(encoding="utf-8"))
            if data.get("wrcg"):
                return pathlib.Path(data["wrcg"])
        except Exception:
            pass
    return pathlib.Path(r"D:\SteamLibrary\steamapps\common\WRC Generations - The FIA WRC Official Game")


def find_wrcg_pids() -> list[int]:
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq WRCG.exe", "/FO", "CSV", "/NH"],
            stderr=subprocess.DEVNULL,
            text=True,
            errors="ignore",
        )
    except Exception:
        return []
    pids = []
    for line in out.splitlines():
        m = re.match(r'\s*"WRCG\.exe"\s*,\s*"(\d+)"', line, re.I)
        if m:
            pids.append(int(m.group(1)))
    return pids


def _unlink_quiet(p: pathlib.Path, attempts: int = 100) -> None:
    # The injected DLL polls autocam_cmd.txt every ~40ms; on Windows an unlink
    # racing with its open() fails with a sharing violation (WinError 32).
    for _ in range(attempts):
        try:
            p.unlink(missing_ok=True)
            return
        except PermissionError:
            time.sleep(0.05)


class WrcgIpc:
    def __init__(self) -> None:
        IPC_DIR.mkdir(parents=True, exist_ok=True)
        for p in IPC_DIR.glob("ack_*.txt"):
            _unlink_quiet(p)
        for p in (IPC_DIR / "autocam_cmd.txt", IPC_DIR / "capture.raw", IPC_DIR / "capture.raw.meta"):
            _unlink_quiet(p)
        self.seq = int(time.time() * 1000) & 0x3FFFFFFF

    def cmd(self, verb: str, args: str = "", timeout: float = 5.0) -> tuple[str, str]:
        self.seq += 1
        seq = self.seq
        tmp = IPC_DIR / f"cmd_{seq}.tmp"
        cmdpath = IPC_DIR / "autocam_cmd.txt"
        tmp.write_text(f"{seq} {verb} {args}\n", encoding="utf-8")
        os.replace(tmp, cmdpath)
        ack = IPC_DIR / f"ack_{seq}.txt"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if ack.exists():
                try:
                    text = ack.read_text(encoding="utf-8", errors="ignore").strip()
                    ack.unlink(missing_ok=True)
                except OSError:
                    time.sleep(0.005)
                    continue
                parts = text.split(" ", 2)
                if len(parts) >= 2 and parts[0] == str(seq):
                    return parts[1], (parts[2] if len(parts) > 2 else "")
            time.sleep(0.005)
        raise TimeoutError(f"no ack for {verb}")

    def base(self) -> int:
        status, body = self.cmd("BASE")
        if status != "OK":
            raise RuntimeError(f"BASE failed: {status} {body}")
        return int(body.split("base=")[1], 16)

    def read_bytes(self, va: int, n: int) -> bytes:
        out = bytearray()
        while n > 0:
            chunk = min(n, 4000)
            status, body = self.cmd("READ", f"{va:x} {chunk}", timeout=5)
            if status != "OK":
                raise OSError(f"READ {va:#x} failed: {body}")
            data = bytes.fromhex(body.split("data=", 1)[1])
            out.extend(data)
            va += len(data)
            n -= len(data)
            if not data:
                break
        return bytes(out)

    def read_u64(self, va: int) -> int:
        raw = self.read_bytes(va, 8)
        if len(raw) != 8:
            raise OSError(f"short read at {va:#x}")
        return struct.unpack("<Q", raw)[0]

    def read_u32(self, va: int) -> int:
        return struct.unpack("<I", self.read_bytes(va, 4))[0]

    def write_bytes(self, va: int, data: bytes) -> None:
        status, body = self.cmd("WRITE", f"{va:x} {data.hex()}")
        if status != "OK":
            raise RuntimeError(f"WRITE {va:#x} failed: {body}")

    def call(self, va: int, a1: int = 0, a2: int = 0, a3: int = 0, a4: int = 0) -> int:
        status, body = self.cmd("CALL", f"{va:x} {a1:x} {a2:x} {a3:x} {a4:x}")
        if status != "OK":
            raise RuntimeError(f"CALL {va:#x} failed: {body}")
        return int(body.split("rax=")[1], 16)

    def vcall(self, obj: int, voff: int, a1: int = 0, a2: int = 0, a3: int = 0) -> int:
        status, body = self.cmd("VCALL", f"{obj:x} {voff:x} {a1:x} {a2:x} {a3:x}")
        if status != "OK":
            raise RuntimeError(f"VCALL {obj:#x}+{voff:#x} failed: {body}")
        return int(body.split("rax=")[1], 16)

    def lua(self, code: str, timeout: float = 6.0) -> int:
        status, body = self.cmd("LUA", code.encode("utf-8").hex(), timeout=timeout)
        if status != "OK":
            raise RuntimeError(f"LUA failed: {body}")
        return int(body.split("rv=")[1].split()[0], 16)

    def capture(self, raw_path: pathlib.Path) -> tuple[int, int, int]:
        status, body = self.cmd("CAPTURE", str(raw_path).encode("utf-8").hex(), timeout=12.0)
        if status != "OK":
            raise RuntimeError(f"CAPTURE failed: {status} {body}")
        meta = pathlib.Path(str(raw_path) + ".meta")
        w, h, fmt = map(int, meta.read_text(encoding="ascii").split())
        return w, h, fmt


def wait_for_process(timeout: float = 30.0) -> int:
    deadline = time.time() + timeout
    while time.time() < deadline:
        pids = find_wrcg_pids()
        if pids:
            return pids[0]
        time.sleep(0.3)
    raise TimeoutError("WRCG.exe did not start")


def launch_game() -> int:
    existing = find_wrcg_pids()
    if existing:
        raise RuntimeError(f"WRCG.exe already running (PID {existing[0]}); close it or pass --attach")
    log("launching WRCG via steam://rungameid/1953520 (windowed, background)")
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Start-Process 'steam://rungameid/1953520'"],
        check=True,
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    pid = wait_for_process(40)
    log(f"WRCG.exe started (PID {pid})")
    return pid


def wait_main_loaded(log_path: pathlib.Path, since_ts: float, timeout: float = 90.0) -> None:
    marker = "LoadCommand Started (Load/Main) : DATA:/LEVELS/MAIN/MAIN.PLM"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if log_path.is_file():
            try:
                st = log_path.stat()
                if st.st_mtime >= since_ts - 2:
                    txt = log_path.read_text(encoding="utf-8", errors="ignore")
                    if marker in txt:
                        time.sleep(1.0)
                        return
            except OSError:
                pass
        time.sleep(0.5)
    raise TimeoutError("WRCG main menu level did not load")


def inject_dll(pid: int) -> None:
    if not DLL_PATH.is_file() or not INJECTOR_PATH.is_file():
        raise FileNotFoundError(f"missing built binaries in {TOOL_DIR / 'bin'}")
    res = subprocess.run(
        [str(INJECTOR_PATH), str(pid), str(DLL_PATH)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res.returncode != 0 or "injected" not in (res.stdout + res.stderr):
        raise RuntimeError(f"injector failed rc={res.returncode}: {res.stdout} {res.stderr}")
    log(res.stdout.strip())


def wait_ipc_and_lua(ipc: WrcgIpc, timeout: float = 20.0) -> int:
    deadline = time.time() + timeout
    base = None
    while time.time() < deadline:
        try:
            status, body = ipc.cmd("PING", timeout=2.0)
            if status == "OK":
                base = ipc.base()
                break
        except Exception:
            time.sleep(0.2)
    if base is None:
        raise TimeoutError("injected DLL IPC did not respond")
    # Wait until the engine Lua state and stage database are initialized.
    while time.time() < deadline:
        try:
            lua_ptr = ipc.read_u64(base + RVA_LUA_SCRIPT)
            ev = ipc.read_u64(base + RVA_EVENT_MGR)
            count = ipc.read_u32(ev + 0x108) if ev else 0
            if lua_ptr and 0 < count < 1000:
                return base
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError("WRCG Lua/stage database not ready")


def static_va(runtime_va: int, base: int) -> int:
    return runtime_va - base + STATIC_BASE


def ux_stack(ipc: WrcgIpc, base: int) -> list[int]:
    engine = ipc.read_u64(base + RVA_ENGINE)
    if not engine:
        return []
    menu_mgr = ipc.read_u64(engine + 0x848)
    if not menu_mgr:
        return []
    ux = ipc.read_u64(menu_mgr + 0x48)
    if not ux:
        return []
    count = ipc.read_u32(ux + 0x14)
    ptr = ipc.read_u64(ux + 0x18)
    if count <= 0 or count > 32 or not ptr:
        return []
    raw = ipc.read_bytes(ptr, count * 8)
    return [struct.unpack_from("<Q", raw, i * 8)[0] for i in range(count)]


def node_is_drive_button(ipc: WrcgIpc, node: int) -> bool:
    if not node:
        return False
    try:
        raw = ipc.read_bytes(node, 0x140)
    except Exception:
        return False
    return (b"Drive.Button" in raw) or (b"Drive" in raw and b"Button" in raw)


def find_drive_button(ipc: WrcgIpc, screen: int) -> int:
    try:
        cand = ipc.read_u64(screen + 0x448)
        if node_is_drive_button(ipc, cand):
            return cand
    except Exception:
        pass
    # Fallback: scan screen fields for the cached Drive.Button node pointer.
    for off in range(0x400, 0xA00, 8):
        try:
            cand = ipc.read_u64(screen + off)
        except Exception:
            continue
        if node_is_drive_button(ipc, cand):
            return cand
    return 0


def close_all_messageboxes(ipc: WrcgIpc, base: int) -> None:
    try:
        mgr = ipc.read_u64(base + RVA_MSGBOX_MGR)
        if mgr:
            ipc.call(base + RVA_MSGBOX_CLOSE_ALL, mgr)
    except Exception:
        pass


def clear_overlays(ipc: WrcgIpc, base: int, max_iter: int = 8) -> bool:
    close_all_messageboxes(ipc, base)
    for _ in range(max_iter):
        try:
            stack = ux_stack(ipc, base)
        except Exception:
            stack = []
        if not stack:
            return True
        screen = stack[-1]
        node = find_drive_button(ipc, screen)
        if not node:
            vt = 0
            try:
                vt = static_va(ipc.read_u64(screen), base)
            except Exception:
                pass
            log(f"overlay screen has no Drive/Resume button (vt={vt:#x})")
            close_all_messageboxes(ipc, base)
            time.sleep(0.4)
            return False
        try:
            ipc.call(base + RVA_ON_VALIDATE_BUTTON, screen, node)
        except Exception as exc:
            log(f"OnValidateButton failed: {exc}")
            return False
        # Wait for the Ux screen to pop before retrying.
        end = time.time() + 2.5
        while time.time() < end:
            time.sleep(0.25)
            try:
                if not ux_stack(ipc, base):
                    break
            except Exception:
                pass
        close_all_messageboxes(ipc, base)
    try:
        return not ux_stack(ipc, base)
    except Exception:
        return False


def hide_hud(ipc: WrcgIpc) -> None:
    code = (
        "pcall(function() Gui.DeactivateEntireHud() end);"
        "pcall(function() Gui.HideHud() end);"
        "pcall(function() Gui.HidePointer() end)"
    )
    try:
        ipc.lua(code, timeout=5.0)
    except Exception as exc:
        log(f"hide_hud warning: {exc}")


def wait_prestage(ipc: WrcgIpc, base: int, timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not find_wrcg_pids():
            raise RuntimeError("WRCG exited while waiting for PreStage screen")
        try:
            stack = ux_stack(ipc, base)
        except Exception:
            stack = []
        if stack:
            try:
                vt = static_va(ipc.read_u64(stack[-1]), base)
            except Exception:
                vt = 0
            if vt == PRESTAGE_VT_STATIC:
                return True
        time.sleep(0.4)
    return False


def look_matrix(pos: list[float], look_at: list[float]) -> list[float]:
    # WRCG KTUCamera stores world-to-camera orientation: the engine looks along
    # -column2, so store (pos - look_at) as column2.
    px, py, pz = pos
    dx, dy, dz = (px - look_at[0], py - look_at[1], pz - look_at[2])
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    fx, fy, fz = dx / n, dy / n, dz / n
    rx, ry, rz = -fy, fx, 0.0
    rn = math.hypot(rx, ry)
    if rn < 1e-6:
        rx, ry, rz = 1.0, 0.0, 0.0
    else:
        rx, ry, rz = rx / rn, ry / rn, rz / rn
    ux = fy * rz - fz * ry
    uy = fz * rx - fx * rz
    uz = fx * ry - fy * rx
    return [
        rx, ux, fx, px,
        ry, uy, fy, py,
        rz, uz, fz, pz,
    ]


def get_camera(ipc: WrcgIpc, base: int) -> int:
    engine = ipc.read_u64(base + RVA_ENGINE)
    return ipc.vcall(engine, VT_ENGINE_GET_CAMERA, 0, 0, 0)


def ensure_freecam(ipc: WrcgIpc, base: int, cam: int) -> int:
    if ipc.read_u64(cam + 0x68) == 0:
        ipc.call(base + RVA_TOGGLE_FREECAM, cam)
    return ipc.read_u64(cam + 0x60)


def set_pose(ipc: WrcgIpc, freecam_mode: int, pos: list[float], look_at: list[float], hfov_deg: float) -> None:
    mat = look_matrix(pos, look_at)
    ipc.write_bytes(freecam_mode + 0x08, struct.pack("<12f", *mat))
    ipc.write_bytes(freecam_mode + 0x80, struct.pack("<f", math.radians(hfov_deg)))
    ipc.write_bytes(freecam_mode + 0x9C, struct.pack("<2f", 0.05, 25000.0))


def encode_png_rgba(width: int, height: int, raw: bytes, fmt: int) -> bytes:
    if len(raw) != width * height * 4:
        raise ValueError(f"raw size mismatch: {len(raw)} != {width * height * 4}")
    # Write opaque RGB (drop the swapchain alpha channel: some stages/WRCG
    # post-effects leave alpha at 0, which makes RGBA PNGs look white in
    # alpha-aware viewers even though the RGB scene data is valid).
    rgb = bytearray(width * height * 3)
    if fmt == 28:  # DXGI_FORMAT_R8G8B8A8_UNORM
        rgb[0::3] = raw[0::4]
        rgb[1::3] = raw[1::4]
        rgb[2::3] = raw[2::4]
    elif fmt == 87:  # DXGI_FORMAT_B8G8R8A8_UNORM
        rgb[0::3] = raw[2::4]
        rgb[1::3] = raw[1::4]
        rgb[2::3] = raw[0::4]
    else:
        raise ValueError(f"unsupported swapchain format {fmt}")

    stride = width * 3
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # PNG filter type 0
        rows.extend(rgb[y * stride:(y + 1) * stride])

    def chunk(typ: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + typ + payload + struct.pack(">I", zlib.crc32(typ + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows), 6))
        + chunk(b"IEND", b"")
    )


def capture_png(ipc: WrcgIpc, out_path: pathlib.Path) -> tuple[int, int, int, int]:
    raw_path = IPC_DIR / "capture.raw"
    meta_path = pathlib.Path(str(raw_path) + ".meta")
    for p in (raw_path, meta_path):
        p.unlink(missing_ok=True)
    w, h, fmt = ipc.capture(raw_path)
    data = raw_path.read_bytes()
    png = encode_png_rgba(w, h, data, fmt)
    out_path.write_bytes(png)
    raw_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)
    return w, h, fmt, len(png)


def resolve_shot(shot: dict, default_hfov: float) -> tuple[list[float], list[float], float]:
    pos = shot.get("wrcg_pos_m")
    look = shot.get("wrcg_look_at_m")
    if not pos or not look:
        raise ValueError(f"shot {shot.get('id')} lacks wrcg_pos_m / wrcg_look_at_m")
    hfov = default_hfov
    req = shot.get("requested_ue5")
    if isinstance(req, dict) and req.get("hfov_deg") is not None:
        hfov = float(req["hfov_deg"])
    elif shot.get("hfov_deg") is not None:
        hfov = float(shot["hfov_deg"])
    return [float(v) for v in pos], [float(v) for v in look], hfov


def resolve_rally(manifest: dict, override: int | None) -> int:
    if override is not None:
        return override
    stage_name = str(manifest.get("stage", ""))
    key = re.sub(r"[^a-z]", "", stage_name.lower())
    for name, idx in RALLY_INDEX.items():
        if name in key:
            return idx
    return 12  # JP_Japan default for this workstation


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, help="ACR capture_manifest.json or shotlist JSON")
    ap.add_argument("--out", required=True, help="output directory for WRCG PNGs + capture_manifest.json")
    ap.add_argument("--attach", action="store_true", help="attach to an already-running WRCG (DLL must already be injected)")
    ap.add_argument("--rally", type=int, default=None, help="rally index (0=MonteCarlo .. 12=Japan .. 20=Wales)")
    ap.add_argument("--stage", type=int, default=1, help="stage index for the rally (JP: 0=Shakedown, 1=SS1, 2=SS1R...)")
    ap.add_argument("--condition", type=int, default=1, help="LaunchSpecial arg3 (JP: 1 -> Noon)")
    ap.add_argument("--variant", type=int, default=5, help="LaunchSpecial arg4 weather index (5 -> Clear static; 1 -> Clear To Storm; 0 -> Realistic)")
    ap.add_argument("--settle", type=float, default=2.2, help="seconds to wait after teleport before capture")
    ap.add_argument("--limit", type=int, default=0, help="only process the first N shots (0=all)")
    args = ap.parse_args()

    manifest_path = pathlib.Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shots = list(manifest.get("shots", []))
    if args.limit > 0:
        shots = shots[: args.limit]
    if not shots:
        log("manifest has no shots")
        return 2
    out_dir = pathlib.Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    install_dir = game_install_dir()
    log_path = install_dir / "WRCG.log"
    rally = resolve_rally(manifest, args.rally)

    started = time.time()
    if args.attach:
        pids = find_wrcg_pids()
        if not pids:
            raise RuntimeError("--attach set but WRCG.exe is not running")
        pid = pids[0]
        log(f"attaching to WRCG.exe PID {pid}")
    else:
        pid = launch_game()
        wait_main_loaded(log_path, started, timeout=90)
        log("main menu loaded")
        time.sleep(6.0)  # avoid LaunchSpecial racing menu/profile init
        inject_dll(pid)

    ipc = WrcgIpc()
    base = wait_ipc_and_lua(ipc)
    log(f"engine base {base:#x}")

    # Load stage + weather variant through the engine's Lua API.
    lua_src = f"WRC.LaunchSpecial({rally},{args.stage},{args.condition},{args.variant})"
    log(f"Lua: {lua_src}")
    if ipc.lua(lua_src, timeout=8) != 0:
        raise RuntimeError("LaunchSpecial Lua call failed")
    log("preparing DX12 backbuffer capture (scanning swapchain)...")
    status, body = ipc.cmd("PREP", timeout=60.0)
    if status != "OK":
        raise RuntimeError(f"PREP failed: {body}")
    log("capture hook ready")

    if not wait_prestage(ipc, base, timeout=60.0):
        log("warning: PreStage screen did not appear; continuing with whatever Ux state exists")
    else:
        log("PreStage screen detected; confirming Start Stage")
    clear_overlays(ipc, base)
    time.sleep(1.2)
    clear_overlays(ipc, base)
    hide_hud(ipc)
    time.sleep(0.4)

    out_shots = []
    capture_res = None
    for i, shot in enumerate(shots):
        sid = str(shot.get("id") or f"shot_{i+1:02d}")
        pos, look, hfov = resolve_shot(shot, 75.0)
        t_shot = time.time()
        log(f"[{i+1}/{len(shots)}] {sid} pos={pos} hfov={hfov:g}")

        # Ensure no pause menu / controller-disconnect modal is sitting on top.
        if not clear_overlays(ipc, base):
            log("  warning: unknown overlay remains")
        hide_hud(ipc)
        cam = get_camera(ipc, base)
        free_mode = ensure_freecam(ipc, base, cam)
        set_pose(ipc, free_mode, pos, look, hfov)
        time.sleep(args.settle)

        # Re-check overlays after streaming settle (controller lost can force-pause).
        clear_overlays(ipc, base)
        hide_hud(ipc)
        cam = get_camera(ipc, base)
        free_mode = ensure_freecam(ipc, base, cam)
        set_pose(ipc, free_mode, pos, look, hfov)
        time.sleep(0.10)
        close_all_messageboxes(ipc, base)

        out_png = out_dir / f"{sid}.png"
        w, h, fmt, png_bytes = capture_png(ipc, out_png)
        capture_res = (w, h, fmt)
        elapsed = time.time() - t_shot
        log(f"  saved {out_png.name} {w}x{h} fmt={fmt} ({png_bytes/1e6:.2f} MB) in {elapsed:.1f}s")

        rec = {
            "id": sid,
            "description": shot.get("description", ""),
            "source_shot": shot,
            "wrcg_pos_m": pos,
            "wrcg_look_at_m": look,
            "hfov_deg": hfov,
            "png_file": str(out_png),
            "png_width": w,
            "png_height": h,
            "swapchain_format": fmt,
            "capture_method": "dx12_backbuffer (IDXGISwapChain::Present hook, readback)",
            "elapsed_sec": round(elapsed, 2),
        }
        out_shots.append(rec)

    doc = {
        "stage": manifest.get("stage", ""),
        "rally_index": rally,
        "stage_index": args.stage,
        "condition": args.condition,
        "variant": args.variant,
        "weather": "Clear (static)" if args.variant == 5 else f"condition={args.condition}, variant={args.variant}",
        "source_manifest": str(manifest_path),
        "resolution": f"{capture_res[0]}x{capture_res[1]}" if capture_res else "",
        "capture_method": "dx12_backbuffer (full game swapchain buffer, windowed, no decorations)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_sec": round(time.time() - started, 2),
        "shots": out_shots,
    }
    (out_dir / "capture_manifest.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    log(f"done: {len(out_shots)} shots -> {out_dir} ({doc['total_sec']}s)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"ERROR: {exc}")
        raise
