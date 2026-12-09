"""Tiled GPU restore worker v2 — model loads ONCE per chunk.

v1's fatal flaw: spawned the runner per FRAME (35s model-load x 1439 = 14h).
v2: tiles the chunk into one concatenated "tile video" (frame1-tiles,
frame2-tiles, ...), streams it through ONE runner process, de-interleaves,
feather-blends back. Model load paid once per chunk (~1min), inference at
streaming speed.

Layout: chunk (N frames) -> T tiles/frame -> tile-video of N*T frames
        runner output -> de-interleave -> blend -> full frames -> encode
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

TILE = 512
OVERLAP = 128


def run_ffmpeg(args: list[str]) -> None:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-y", "-v", "error", *args],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[-500:]}")


def probe(media: Path) -> tuple[float, int, int]:
    p = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                        "-show_format", "-show_streams", str(media)],
                       capture_output=True, text=True)
    import json as j
    d = j.loads(p.stdout)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    num, _, den = (v.get("avg_frame_rate") or "30/1").partition("/")
    fps = float(num) / float(den) if den else 30.0
    return fps, int(v["width"]), int(v["height"])


def make_tiles(w: int, h: int, tile: int = TILE, overlap: int = OVERLAP):
    step = tile - overlap
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < w:
        xs.append(max(w - tile, 0))
    if ys[-1] + tile < h:
        ys.append(max(h - tile, 0))
    return [(x, y) for y in ys for x in xs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--scale", type=int, default=2, choices=(2, 4))
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    import numpy as np
    from PIL import Image

    fps, w, h = probe(args.input)
    frames_dir = args.input.parent / f"{args.input.stem}_v2frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(["-i", str(args.input), str(frames_dir / "f%06d.png")])
    frames = sorted(frames_dir.glob("f*.png"))
    if args.max_frames:
        frames = frames[: args.max_frames]
    n = len(frames)
    tiles = make_tiles(w, h)
    t = len(tiles)
    print(f"{w}x{h} @ {fps:.2f} | {n} frames | {t} tiles/frame", flush=True)

    work = args.output.parent / f"{args.output.stem}_work"
    work.mkdir(parents=True, exist_ok=True)

    # --- build tile video: pad each tile to 512, concat frame-major
    tile_pngs = work / "tiles"
    tile_pngs.mkdir(exist_ok=True)
    idx = 0
    for fi, frame in enumerate(frames):
        arr = np.array(Image.open(frame).convert("RGB"))
        for ti, (x, y) in enumerate(tiles):
            th = min(TILE, h - y)
            tw = min(TILE, w - x)
            patch = arr[y:y + th, x:x + tw]
            padded = np.zeros((TILE, TILE, 3), dtype=np.uint8)
            padded[:th, :tw] = patch
            Image.fromarray(padded).save(tile_pngs / f"t{idx:06d}.png")
            idx += 1
    print(f"{idx} tile-frames written", flush=True)

    tile_vid = work / "tiles.mp4"
    out_vid = work / "tiles_out.mp4"
    run_ffmpeg(["-framerate", "30", "-i", str(tile_pngs / "t%06d.png"),
                "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p",
                str(tile_vid)])

    # --- ONE runner process, model loads once, streams all tiles
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin",
           "HOME": "/root",
           "HF_HOME": "/workspace/.hf_home"}
    import os
    tok = Path("/root/.hf_token")
    env["HF_TOKEN"] = tok.read_text().strip() if tok.exists() else os.environ.get("HF_TOKEN", "")
    p = subprocess.run(
        ["uv", "run", "--no-sync", "flashdreams-run-v2",
         "v2v-flashvsr-v1.1-sparse-ratio-2.0",
         "--output-path", str(out_vid),
         "--timeout", "unbound", "--mode", "mp4", "--",
         "--video-path", str(tile_vid)],
        cwd="/root/flashdreams", capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"runner failed: {p.stderr[-600:]}")

    # --- extract upscaled tiles, de-interleave, blend
    ups_dir = work / "ups"
    ups_dir.mkdir(exist_ok=True)
    run_ffmpeg(["-i", str(out_vid), str(ups_dir / "u%06d.png")])
    ups = sorted(ups_dir.glob("u*.png"))
    if len(ups) != idx:
        print(f"WARN: runner returned {len(ups)} of {idx} expected tiles", flush=True)

    out_w = ((w * args.scale) // 128) * 128
    out_h = ((h * args.scale) // 128) * 128
    ov = OVERLAP * args.scale
    ramp = np.linspace(0.05, 1.0, ov, dtype=np.float32)
    acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    weight = np.zeros((out_h, out_w, 1), dtype=np.float32)
    out_pngs = work / "merged"
    out_pngs.mkdir(exist_ok=True)

    for fi in range(n):
        # BUGFIX (v2.1): accumulation must be PER FRAME. v2.0 accumulated all
        # frames into one array and wrote that smeared still N times.
        acc[:] = 0
        weight[:] = 0
        for ti, (x, y) in enumerate(tiles):
            k = fi * t + ti
            if k >= len(ups):
                break
            up = np.array(Image.open(ups[k]).convert("RGB"))
            th = min(TILE, h - y) * args.scale
            tw = min(TILE, w - x) * args.scale
            # center-crop 128-aligned runner output to true tile size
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
            if y + min(TILE, h - y) < h:
                wy[-ov:] = np.minimum(wy[-ov:], ramp[::-1])
            if x > 0:
                wx[:ov] = np.minimum(wx[:ov], ramp)
            if x + min(TILE, w - x) < w:
                wx[-ov:] = np.minimum(wx[-ov:], ramp[::-1])
            w2d = (wy[:, None] * wx[None, :])[..., None]
            acc[ty:ey, tx:ex] += patch * w2d
            weight[ty:ey, tx:ex] += w2d

    merged = (acc / np.maximum(weight, 1e-6)).astype(np.uint8)
    Image.fromarray(merged).save(out_pngs / f"m{fi:06d}.png")
    run_ffmpeg(["-framerate", f"{fps:.6f}", "-i", str(out_pngs / "m%06d.png"),
                "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
                str(args.output)])
    print(f"DONE {args.output}: {n} frames {out_w}x{out_h}", flush=True)


if __name__ == "__main__":
    main()
