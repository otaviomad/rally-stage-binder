#!/usr/bin/env python3
"""Batch WRCG AutoCam runner: one WRCG session, many ACR manifests/maps.

Reuses the single-map driver (`wrcg-autocam.py`) primitives but keeps one
injected game alive across multiple stages, reading the latest ACR
capture_manifest.json files and saving WRCG shots at the same positions.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re
import sys
import time
from datetime import datetime, timezone

TOOL_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parent.parent


def _load_driver():
    spec = importlib.util.spec_from_file_location("wrcg_autocam", TOOL_DIR / "wrcg-autocam.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


wa = _load_driver()

# Verified against WRCG.exe v1.5.26.0 stage database + stage weather nodes.
# normalized manifest stage -> (rally index, stage index, level folder)
KNOWN_MAPS = {
    "panzerplatterust": (15, 7, "SSS_DE_PANZERPLATTE"),
    "kekenya": (5, 1, "KE_KENYA"),
    "mxmexico": (16, 1, "MX_MEXICO"),
    "sess3": (1, 1, "SE2_SWEDEN"),
    "frss1": (18, 1, "FR_FRANCECORSE"),
    "grss3": (9, 5, "GR_ACROPOLIS"),
    "itss1": (17, 1, "IT_SANREMO"),
    "ptss4": (3, 3, "PT2_PORTUGAL"),
    "arss2": (13, 3, "AR_ARGENTINA"),
    "eess2": (6, 3, "EE_ESTONIA"),
    "esss1": (11, 1, "ES2_SPAIN"),
    "mcss3": (0, 5, "MC_MONTECARLO"),
    "nzss2": (10, 3, "NZ_NEW_ZEALAND"),
    "jpjapan": (12, 1, "JP_JAPAN"),
    "crss1": (2, 1, "HR_CROATIA"),
    "fiss3": (7, 1, "FI2_FINLAND"),
    "gbss1": (20, 1, "GB_WALESGB"),
    "tkss1": (19, 1, "TK_TURKEY"),
    "ypss1": (8, 1, "BE_YPRES"),
}


def log(msg: str) -> None:
    print(f"[wrcg-autocam-batch {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def resolve_map(manifest: dict, manifest_path: pathlib.Path, job: dict) -> dict:
    stage_name = str(manifest.get("stage") or manifest_path.parent.name)
    key = norm_key(stage_name)
    known = KNOWN_MAPS.get(key)
    # Optional shotlist metadata (wrcg_level / spline_node).
    shotlist = manifest.get("shotlist")
    sl_data = {}
    if shotlist:
        p = pathlib.Path(shotlist)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.is_file():
            try:
                sl_data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                sl_data = {}
    level_hint = str(sl_data.get("wrcg_level") or manifest.get("wrcg_level") or "").strip()
    if job.get("rally") is not None:
        rally = int(job["rally"])
    elif known:
        rally = known[0]
    else:
        raise RuntimeError(f"unknown map stage={stage_name!r} (add it to KNOWN_MAPS or pass rally/stage)")
    if job.get("stage_index") is not None:
        stage_idx = int(job["stage_index"])
    elif known:
        stage_idx = known[1]
    else:
        raise RuntimeError(f"unknown stage index for stage={stage_name!r}")
    expected_level = level_hint or (known[2] if known else "")
    return {
        "rally": rally,
        "stage_index": stage_idx,
        "expected_level": expected_level,
        "level_hint": level_hint,
        "shotlist": sl_data,
    }


def wait_stage_loaded(log_path: pathlib.Path, expected_level: str, start_size: int, timeout: float = 45.0) -> bool:
    if not expected_level:
        return True
    marker = f"LoadCommand Started (Load/Main) : DATA:/LEVELS/{expected_level}/"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            cur_size = log_path.stat().st_size
            start = start_size if cur_size >= start_size else 0
            txt = log_path.read_text(encoding="utf-8", errors="ignore")[start:]
            if marker in txt:
                return True
        except OSError:
            pass
        time.sleep(0.3)
    return False


def run_job(ipc, base: int, log_path: pathlib.Path, job: dict, global_started: float) -> dict:
    manifest_path = pathlib.Path(job["manifest"])
    if not manifest_path.is_absolute():
        manifest_path = REPO_ROOT / manifest_path
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shots = list(manifest.get("shots", []))
    limit = int(job.get("limit", 0) or 0)
    if limit > 0:
        shots = shots[:limit]
    if not shots:
        raise RuntimeError(f"manifest has no shots: {manifest_path}")
    out_dir = pathlib.Path(job["out"])
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = resolve_map(manifest, manifest_path, job)
    rally = meta["rally"]
    stage_idx = meta["stage_index"]
    condition = int(job.get("condition", 1))
    variant = int(job.get("variant", 5))
    settle = float(job.get("settle", 2.2))
    stage_name = str(manifest.get("stage") or manifest_path.parent.name)
    log(f"=== map {stage_name}: rally={rally} stage={stage_idx} cond={condition} variant={variant} level={meta['expected_level'] or '?'} -> {out_dir}")

    wa.close_all_messageboxes(ipc, base)
    wa.hide_hud(ipc)

    before_size = log_path.stat().st_size if log_path.is_file() else 0
    lua_src = f"WRC.LaunchSpecial({rally},{stage_idx},{condition},{variant})"
    if ipc.lua(lua_src, timeout=8) != 0:
        raise RuntimeError(f"LaunchSpecial failed: {lua_src}")
    if not wait_stage_loaded(log_path, meta["expected_level"], before_size, timeout=45.0):
        raise RuntimeError(f"stage level {meta['expected_level']} did not load (marker missing); check map indices")
    log("  stage loaded")

    if not wa.wait_prestage(ipc, base, timeout=60.0):
        log("  warning: PreStage screen did not appear; continuing")
    else:
        log("  PreStage screen detected; confirming")
    wa.clear_overlays(ipc, base)
    time.sleep(1.2)
    wa.clear_overlays(ipc, base)
    wa.hide_hud(ipc)
    time.sleep(0.4)

    out_shots = []
    capture_res = None
    t_job = time.time()
    for i, shot in enumerate(shots):
        sid = str(shot.get("id") or f"shot_{i+1:02d}")
        pos, look, hfov = wa.resolve_shot(shot, 75.0)
        t_shot = time.time()
        log(f"  [{i+1}/{len(shots)}] {sid} pos={pos} hfov={hfov:g}")
        if not wa.clear_overlays(ipc, base):
            log("    warning: unknown overlay remains")
        wa.hide_hud(ipc)
        cam = wa.get_camera(ipc, base)
        free_mode = wa.ensure_freecam(ipc, base, cam)
        wa.set_pose(ipc, free_mode, pos, look, hfov)
        time.sleep(settle)

        wa.clear_overlays(ipc, base)
        wa.hide_hud(ipc)
        cam = wa.get_camera(ipc, base)
        free_mode = wa.ensure_freecam(ipc, base, cam)
        wa.set_pose(ipc, free_mode, pos, look, hfov)
        time.sleep(0.10)
        # Last-moment overlay cleanup immediately before capture (controller-lost
        # auto-pause/modal can arrive asynchronously during the settle wait).
        wa.close_all_messageboxes(ipc, base)
        try:
            popped = bool(wa.ux_stack(ipc, base))
        except Exception:
            popped = False
        if popped:
            wa.clear_overlays(ipc, base)
            wa.hide_hud(ipc)
            cam = wa.get_camera(ipc, base)
            free_mode = wa.ensure_freecam(ipc, base, cam)
            wa.set_pose(ipc, free_mode, pos, look, hfov)
            time.sleep(0.05)
            wa.close_all_messageboxes(ipc, base)

        out_png = out_dir / f"{sid}.png"
        capture_err = None
        for attempt in range(3):
            try:
                w, h, fmt, png_bytes = wa.capture_png(ipc, out_png)
                capture_err = None
                break
            except Exception as exc:
                capture_err = exc
                log(f"    capture attempt {attempt + 1}/3 failed ({exc})")
                if attempt < 2:
                    # Cold first-time stage loads can stall Present for >10s;
                    # retry the capture in place (do NOT rescan the swapchain:
                    # REPREP walks the whole working set and freezes the game).
                    time.sleep(0.8)
                    wa.clear_overlays(ipc, base)
                    wa.hide_hud(ipc)
                    cam = wa.get_camera(ipc, base)
                    free_mode = wa.ensure_freecam(ipc, base, cam)
                    wa.set_pose(ipc, free_mode, pos, look, hfov)
                    time.sleep(0.15)
                    wa.close_all_messageboxes(ipc, base)
        if capture_err is not None:
            raise capture_err
        capture_res = (w, h, fmt)
        elapsed = time.time() - t_shot
        log(f"    saved {out_png.name} {w}x{h} fmt={fmt} ({png_bytes/1e6:.2f} MB) in {elapsed:.1f}s")
        out_shots.append({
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
        })

    doc = {
        "stage": stage_name,
        "acr_stage_variant": manifest.get("acr_stage_variant", ""),
        "rally_index": rally,
        "stage_index": stage_idx,
        "expected_level": meta["expected_level"],
        "condition": condition,
        "variant": variant,
        "weather": "Clear (static) [LaunchSpecial arg4=5; arg3=1]" if variant == 5 else f"condition={condition}, variant={variant}",
        "source_manifest": str(manifest_path),
        "resolution": f"{capture_res[0]}x{capture_res[1]}" if capture_res else "",
        "capture_method": "dx12_backbuffer (full game swapchain buffer, windowed, no decorations)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "job_sec": round(time.time() - t_job, 2),
        "total_sec": round(time.time() - global_started, 2),
        "shots": out_shots,
    }
    (out_dir / "capture_manifest.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    log(f"  done map {stage_name}: {len(out_shots)} shots ({doc['job_sec']}s)")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", required=True, help="JSON file: list of jobs or {jobs:[...]}")
    ap.add_argument("--attach", action="store_true", help="attach to running WRCG with DLL injected")
    ap.add_argument("--only", default="", help="comma-separated stage keys to run (e.g. sess3,itss1)")
    ap.add_argument("--limit", type=int, default=0, help="override per-job shot limit (0=all)")
    args = ap.parse_args()

    batch_path = pathlib.Path(args.batch)
    if not batch_path.is_absolute():
        batch_path = (pathlib.Path.cwd() / batch_path).resolve()
    data = json.loads(batch_path.read_text(encoding="utf-8"))
    jobs = data.get("jobs", []) if isinstance(data, dict) else data
    if args.only:
        wanted = {norm_key(x) for x in args.only.split(",") if x.strip()}
        jobs = [j for j in jobs if norm_key(str(j.get("stage") or pathlib.Path(j["manifest"]).parent.name)) in wanted
                or norm_key(str(pathlib.Path(j["manifest"]).parent.name)) in wanted]
    if args.limit > 0:
        jobs = [dict(j, limit=args.limit) for j in jobs]
    if not jobs:
        log("no jobs selected")
        return 2

    install_dir = wa.game_install_dir()
    log_path = install_dir / "WRCG.log"
    started = time.time()
    if args.attach:
        pids = wa.find_wrcg_pids()
        if not pids:
            raise RuntimeError("--attach set but WRCG.exe not running")
        pid = pids[0]
        log(f"attaching to WRCG.exe PID {pid}")
    else:
        pid = wa.launch_game()
        wa.wait_main_loaded(log_path, started, timeout=90)
        log("main menu loaded")
        # LaunchSpecial immediately after MAIN can race menu/profile init and
        # produce an empty LoadCommand path -> crash. Let the menu settle.
        time.sleep(6.0)
        wa.inject_dll(pid)
    ipc = wa.WrcgIpc()
    base = wa.wait_ipc_and_lua(ipc)
    log(f"engine base {base:#x}; preparing DX12 capture")
    status, body = ipc.cmd("PREP", timeout=60.0)
    if status != "OK":
        raise RuntimeError(f"PREP failed: {body}")
    log("capture hook ready")

    done = []
    for idx, job in enumerate(jobs):
        log(f"--- job {idx+1}/{len(jobs)} ---")
        try:
            doc = run_job(ipc, base, log_path, job, started)
            done.append({"job": job, "stage": doc["stage"], "ok": True, "shots": len(doc["shots"])})
        except Exception as exc:
            log(f"JOB FAILED {job.get('manifest')}: {exc}")
            done.append({"job": job, "ok": False, "error": str(exc)})
            # keep going: next LaunchSpecial can recover unless the game died
            if not wa.find_wrcg_pids():
                log("game exited; stopping batch")
                break
            try:
                ping_status, _ = ipc.cmd("PING", timeout=2.0)
            except Exception:
                ping_status = ""
            if ping_status != "OK":
                log("game IPC unresponsive; stopping batch")
                break
    ok_count = sum(1 for d in done if d.get("ok"))
    log(f"batch finished: {ok_count}/{len(done)} jobs OK in {time.time()-started:.1f}s")
    return 0 if ok_count == len(jobs) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"ERROR: {exc}")
        raise
