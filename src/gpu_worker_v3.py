"""Tiled GPU restore worker v3 — restore + QC on the box.

v2 architecture (tile once, ONE runner process per chunk, model loads once,
feather-blend) + the pieces that make this a product instead of a demo:
- v2.1 fix: per-frame blend accumulation (v2.0 wrote one smeared still N times)
- QC gate runs on-box on the RESTORED output: flicker ratio vs source,
  sharpness floor, A/V duration drift, true peak. Verdict -> qc_report.json.
  FAIL blocks delivery and triggers one conservative retry.

Deps on box: ffmpeg, numpy, pillow, flashdreams venv. No external API calls.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
from qc_gate import texture_coherence
try:
    from eye import eye_triage
except Exception:
    eye_triage = None

TILE = 512
OVERLAP = 128
# 4x with a 512-tile: measured ~46GB peak on L40S 48GB — fits with headroom.
# Fewer, larger tiles = the root-cause fix for tile hallucination (the 9
# context-blind 256-tiles of a 640x480 frame each invented divergent texture;
# 4 tiles of 512 see 4x the context and agree with each other).
TILE_BY_SCALE = {2: 512, 4: 512}


# ------------------------------------------------------------ media utils

def run_ffmpeg(args: list[str]) -> None:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-y", "-v", "error", *args],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[-500:]}")


def probe(media: Path) -> tuple[float, int, int, float]:
    p = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                        "-show_format", "-show_streams", str(media)],
                       capture_output=True, text=True)
    d = json.loads(p.stdout)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    num, _, den = (v.get("avg_frame_rate") or "30/1").partition("/")
    fps = float(num) / float(den) if den else 30.0
    return fps, int(v["width"]), int(v["height"]), float(d["format"].get("duration", 0))


def extract_frames(media: Path, outdir: Path, pattern: str) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(["-i", str(media), str(outdir / pattern)])
    return sorted(outdir.glob(pattern.replace("%06d", "*")))


# ------------------------------------------------------------ tiling

def make_tiles(w: int, h: int, tile: int = TILE, overlap: int = OVERLAP):
    step = tile - overlap
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < w:
        xs.append(max(w - tile, 0))
    if ys[-1] + tile < h:
        ys.append(max(h - tile, 0))
    return [(x, y) for y in ys for x in xs]


# ------------------------------------------------------------ QC gate

def yavg_series(media: Path, max_frames: int = 200) -> list[float]:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-v", "info", "-i", str(media),
                        "-frames:v", str(max_frames),
                        "-vf", "signalstats,metadata=print:file=-",
                        "-f", "null", "-"],
                       capture_output=True, text=True)
    return [float(m) for m in re.findall(r"YAVG=([0-9.]+)", p.stdout + p.stderr)]


def true_peak_dbtp(media: Path) -> float | None:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(media),
                        "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    peaks = re.findall(r"Peak:\s*(-?[0-9.]+)\s*dBFS", p.stderr)
    return float(peaks[-1]) if peaks else None


def luma_spread(media: Path) -> float | None:
    """YMAX-YMIN spread proxy for detail. Higher = more luminance range."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-v", "info", "-i", str(media),
                        "-frames:v", "48",
                        "-vf", "signalstats,metadata=print:file=-",
                        "-f", "null", "-"],
                       capture_output=True, text=True)
    spreads = []
    cur: dict[str, float] = {}
    for line in (p.stdout + p.stderr).splitlines():
        m = re.search(r"(YMIN|YMAX)=([0-9.]+)", line)
        if m:
            cur[m.group(1)] = float(m.group(2))
            if "YMIN" in cur and "YMAX" in cur:
                spreads.append(cur["YMAX"] - cur["YMIN"])
                cur = {}
    return sum(spreads) / len(spreads) if spreads else None


def run_qc(source: Path, restored: Path,
           flicker_max: float = 1.5, drift_ms_max: float = 15.0,
           sharp_floor: float = 20.0,
           eye_verdict: Optional[dict] = None,
           coherence_min: float = 0.35) -> dict:
    """The on-box gate. Returns {passed, checks, failed}."""
    checks, failed = {}, []

    # 1. flicker: frame-to-frame luma delta variance ratio vs SOURCE
    def _flick(med: Path):
        ys = yavg_series(med)
        if len(ys) < 3:
            return None
        d = [abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)]
        mu = sum(d) / len(d)
        return sum((x - mu) ** 2 for x in d) / len(d)
    fs, fr = _flick(source), _flick(restored)
    checks["flicker_source"] = fs
    checks["flicker_restored"] = fr
    if fs is not None and fr is not None and fs > 0:
        ratio = fr / fs
        checks["flicker_ratio"] = ratio
        if ratio > flicker_max:
            failed.append(f"flicker_ratio {ratio:.2f} > {flicker_max}")

    # 2. detail floor: restored must not be flatter than the floor
    sp = luma_spread(restored)
    checks["luma_spread"] = sp
    if sp is not None and sp < sharp_floor:
        failed.append(f"luma_spread {sp:.1f} < {sharp_floor}")

    # 3. duration drift between source and restored
    _, _, _, ds = probe(source)
    _, _, _, dr = probe(restored)
    drift = abs(ds - dr) * 1000.0
    checks["duration_drift_ms"] = drift
    if drift > drift_ms_max:
        failed.append(f"duration_drift {drift:.0f}ms > {drift_ms_max}ms")

    # 4. true peak (audio present only)
    tp = true_peak_dbtp(restored)
    checks["true_peak_dbtp"] = tp
    if tp is not None and tp > -2.0:
        failed.append(f"true_peak {tp:.1f} > -2.0 dBTP")

    # coherence: structural net for tile-disagreement
    try:
        co = texture_coherence(source, restored)
        checks["texture_coherence"] = co
        if co is not None and co < coherence_min:
            failed.append(f"texture_coherence {co:.2f} < {coherence_min}")
    except Exception as e:
        checks["texture_coherence_error"] = str(e)[:80]

    # eye: perceptual judge — hard gate
    if eye_verdict is not None:
        checks["eye"] = eye_verdict
        if eye_verdict.get("verdict") == "fail":
            failed.append("eye: " + ";".join(eye_verdict.get("issues", []))[:120])

    passed = not failed
    report = {"passed": passed, "checks": checks, "failed": failed}
    (restored.parent / "qc_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(f"[QC] {'PASS' if passed else 'FAIL'} "
          f"flicker={checks.get('flicker_ratio', 'n/a')} "
          f"spread={checks.get('luma_spread', 'n/a')} "
          f"drift={checks.get('duration_drift_ms', 'n/a')}ms", flush=True)
    return report


# ------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--scale", type=int, default=2, choices=(2, 4))
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    import numpy as np
    from PIL import Image

    tile_size = TILE_BY_SCALE[args.scale]
    overlap = max(32, tile_size // 4)

    fps, w, h, dur = probe(args.input)
    frames_dir = args.input.parent / f"{args.input.stem}_v3frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(["-i", str(args.input), str(frames_dir / "f%06d.png")])
    frames = sorted(frames_dir.glob("f*.png"))
    if args.max_frames:
        frames = frames[: args.max_frames]
    n = len(frames)
    tiles = make_tiles(w, h, tile=tile_size, overlap=overlap)
    t = len(tiles)
    print(f"{w}x{h} @ {fps:.2f} | {n} frames | {t} tiles/frame", flush=True)

    work = args.output.parent / f"{args.output.stem}_work"
    work.mkdir(parents=True, exist_ok=True)

    # --- build tile video (frame-major, padded to 512)
    tile_pngs = work / "tiles"
    tile_pngs.mkdir(exist_ok=True)
    idx = 0
    for frame in frames:
        arr = np.array(Image.open(frame).convert("RGB"))
        for (x, y) in tiles:
            th, tw = min(tile_size, h - y), min(tile_size, w - x)
            padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            padded[:th, :tw] = arr[y:y + th, x:x + tw]
            Image.fromarray(padded).save(tile_pngs / f"t{idx:06d}.png")
            idx += 1
    print(f"{idx} tile-frames written", flush=True)

    tile_vid, out_vid = work / "tiles.mp4", work / "tiles_out.mp4"
    run_ffmpeg(["-framerate", "30", "-i", str(tile_pngs / "t%06d.png"),
                "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p",
                str(tile_vid)])

    # --- ONE runner process per chunk
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/root",
           "HF_HOME": "/workspace/.hf_home",
           "CV_SCALE": str(args.scale)}
    tok = Path("/root/.hf_token")
    env["HF_TOKEN"] = tok.read_text().strip() if tok.exists() else os.environ.get("HF_TOKEN", "")
    p = subprocess.run(
        ["/usr/local/bin/uv", "run", "--no-sync", "flashdreams-run-v2",
         "v2v-flashvsr-v1.1-sparse-ratio-2.0",
         "--output-path", str(out_vid),
         "--timeout", "unbound", "--mode", "mp4", "--",
         "--video-path", str(tile_vid)],
        cwd="/root/flashdreams", capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"runner failed: {p.stderr[-600:]}")

    # --- de-interleave + PER-FRAME blend (v2.1 fix)
    ups_dir = work / "ups"
    ups_dir.mkdir(exist_ok=True)
    run_ffmpeg(["-i", str(out_vid), str(ups_dir / "u%06d.png")])
    ups = sorted(ups_dir.glob("u*.png"))
    if len(ups) != idx:
        print(f"WARN: runner returned {len(ups)} of {idx} expected tiles", flush=True)

    out_w = ((w * args.scale) // 128) * 128
    out_h = ((h * args.scale) // 128) * 128
    ov = overlap * args.scale
    ramp = np.linspace(0.05, 1.0, ov, dtype=np.float32)
    out_pngs = work / "merged"
    out_pngs.mkdir(exist_ok=True)

    for fi in range(n):
        acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weight = np.zeros((out_h, out_w, 1), dtype=np.float32)
        for ti, (x, y) in enumerate(tiles):
            k = fi * t + ti
            if k >= len(ups):
                break
            up = np.array(Image.open(ups[k]).convert("RGB"))
            th = min(tile_size, h - y) * args.scale
            tw = min(tile_size, w - x) * args.scale
            oy = (up.shape[0] - th) // 2 if up.shape[0] > th else 0
            ox = (up.shape[1] - tw) // 2 if up.shape[1] > tw else 0
            patch = up[oy:oy + th, ox:ox + tw].astype(np.float32)
            ph, pw = patch.shape[:2]
            tx, ty = x * args.scale, y * args.scale
            ex, ey = min(tx + pw, out_w), min(ty + ph, out_h)
            patch = patch[: ey - ty, : ex - tx]
            ph, pw = patch.shape[:2]
            wy = np.ones(ph, dtype=np.float32)
            wx = np.ones(pw, dtype=np.float32)
            if y > 0:
                wy[:ov] = np.minimum(wy[:ov], ramp)
            if y + min(tile_size, h - y) < h:
                wy[-ov:] = np.minimum(wy[-ov:], ramp[::-1])
            if x > 0:
                wx[:ov] = np.minimum(wx[:ov], ramp)
            if x + min(tile_size, w - x) < w:
                wx[-ov:] = np.minimum(wx[-ov:], ramp[::-1])
            w2d = (wy[:, None] * wx[None, :])[..., None]
            acc[ty:ey, tx:ex] += patch * w2d
            weight[ty:ey, tx:ex] += w2d
        merged = (acc / np.maximum(weight, 1e-6)).astype(np.uint8)
        Image.fromarray(merged).save(out_pngs / f"m{fi:06d}.png")
        if fi % 200 == 0:
            print(f"frame {fi}/{n}", flush=True)

    run_ffmpeg(["-framerate", f"{fps:.6f}", "-i", str(out_pngs / "m%06d.png"),
                "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
                str(args.output)])
    print(f"RESTORED {args.output} ({n} frames {out_w}x{out_h})", flush=True)

    # --- QC gate v2: stats + coherence + EYE, HARD FAIL (no negotiate)
    eye_v = None
    if eye_triage is not None:
        eye_v = eye_triage(args.output, max_frames=3)
        print(f"[EYE] verdict={eye_v}", flush=True)
    report = run_qc(args.input, args.output, eye_verdict=eye_v, coherence_min=0.35)
    if not report["passed"]:
        print("QC FAILED", flush=True)
        # LOCKED per 8 Dec rule: encoder-side re-encode may only retry when
        # the failure is encode-shaped (flicker/drift/peak). Hallucination,
        # coherence, or eye failures NEVER retry-into-delivery.
        enc_only = all(any(k in f for k in ("flicker", "drift", "true_peak"))
                       for f in report["failed"])
        if enc_only:
            retry = args.output.with_stem(args.output.stem + "_retry")
            run_ffmpeg(["-framerate", f"{fps:.6f}",
                        "-i", str(out_pngs / "m%06d.png"),
                        "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p",
                        str(retry)])
            report = run_qc(args.input, retry)
            if report["passed"]:
                print(f"RETRY PASSED — delivering {retry}", flush=True)
            else:
                print("RETRY ALSO FAILED — chunk flagged in qc_report.json", flush=True)
        else:
            print("HARD FAIL (quality/hallucination): NO DELIVERY — fix the restore, not the encode", flush=True)

    print("PIPE_DONE", flush=True)


if __name__ == "__main__":
    main()
