"""Tiled GPU restore worker: the bridge between our pipeline and the
flashdreams FlashVSR runner.

Splits each chunk into 512px tiles (128px overlap), runs each tile through
the runner at the configured scale, blends overlaps, reassembles, then
hands off to QC. Runs multiple tiles' inference serially per worker
process; parallelism = multiple worker processes per GPU (2-4 at 2x),
each claiming chunks from the ledger like tabs in one browser.

This module runs ON the GPU box. It is intentionally standalone:
its only deps are torch + the flashdreams venv + ffmpeg.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TILE = 512
OVERLAP = 128
BLEND = "feather"  # linear feather across the overlap band


def run_ffmpeg(args: list[str]) -> None:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-y", "-v", "error", *args],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[-500:]}")


def ffprobe_fps(media: Path) -> tuple[float, int, int, float]:
    p = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                        "-show_format", "-show_streams", str(media)],
                       capture_output=True, text=True)
    import json as j
    d = j.loads(p.stdout)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    num, _, den = (v.get("avg_frame_rate") or "30/1").partition("/")
    fps = float(num) / float(den) if den else 30.0
    return fps, int(v["width"]), int(v["height"]), float(d["format"]["duration"])


def extract_frames(media: Path, outdir: Path) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(["-i", str(media), str(outdir / "f%06d.png")])
    return sorted(outdir.glob("f*.png"))


def make_tiles(w: int, h: int, tile: int = TILE, overlap: int = OVERLAP):
    """Yield (x, y, x2, y2) tile boxes covering w x h with overlap."""
    step = tile - overlap
    xs = list(range(0, max(w - overlap, 1), step))
    ys = list(range(0, max(h - overlap, 1), step))
    # ensure last tile reaches the edge
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    for y in ys:
        for x in xs:
            yield (x, y, min(x + tile, w), min(y + tile, h))


def blend_reassemble(tiles: dict, w: int, h: int, scale: int, out_size: tuple[int, int]):
    """Feather-blend upscaled tiles into one frame. numpy only, no PIL dep."""
    import numpy as np
    tw, th = out_size
    acc = np.zeros((th, tw, 3), dtype=np.float32)
    weight = np.zeros((th, tw, 1), dtype=np.float32)
    ov = OVERLAP * scale
    for (x, y, x2, y2), img in tiles.items():
        tx, ty = x * scale, y * scale
        sx2, sy2 = x2 * scale, y2 * scale
        # clip to canvas FIRST so patch/weights/dest always agree
        sx2, sy2 = min(sx2, tw), min(sy2, th)
        patch = img[: sy2 - ty, : sx2 - tx].astype(np.float32).copy()
        ph, pw = patch.shape[:2]
        # feather weights: 1 in the core, linear ramp across overlap bands
        wy = np.ones(ph, dtype=np.float32)
        wx = np.ones(pw, dtype=np.float32)
        ramp = np.linspace(0.05, 1.0, ov, dtype=np.float32)
        if y > 0:
            wy[:ov] = np.minimum(wy[:ov], ramp)
        if y2 < h:
            wy[-ov:] = np.minimum(wy[-ov:], ramp[::-1])
        if x > 0:
            wx[:ov] = np.minimum(wx[:ov], ramp)
        if x2 < w:
            wx[-ov:] = np.minimum(wx[-ov:], ramp[::-1])
        w2d = wy[:, None] * wx[None, :]
        acc[ty:sy2, tx:sx2] += patch * w2d[..., None]
        weight[ty:sy2, tx:sx2] += w2d[..., None]
    return (acc / np.maximum(weight, 1e-6)).astype("uint8")


def restore_frame(frame: Path, tmp: Path, scale: int, venv_python: str,
                  runner_cwd: str) -> "dict[tuple, 'object']":
    """Run the runner on one frame (a 1-frame 'video'). Returns tile->img map
    by tiling FIRST (memory), restoring each tile via runner, in-process."""
    raise NotImplementedError  # replaced by restore_frame_tiled below


def main() -> None:
    ap = argparse.ArgumentParser(description="Tiled FlashVSR restore worker")
    ap.add_argument("input", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--scale", type=int, default=2, choices=(2, 4))
    ap.add_argument("--fps-out", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="limit for tests")
    args = ap.parse_args()

    import numpy as np
    from PIL import Image

    venv_python = "/root/flashdreams/.venv/bin/python"
    runner_cwd = "/root/flashdreams"

    fps, w, h, dur = ffprobe_fps(args.input)
    out_w = ((w * args.scale) // 128) * 128
    out_h = ((h * args.scale) // 128) * 128
    print(f"input {w}x{h} @ {fps:.2f}fps -> output {out_w}x{out_h} (scale {args.scale})",
          flush=True)

    frames_dir = args.input.parent / f"{args.input.stem}_frames"
    frames = extract_frames(args.input, frames_dir)
    if args.max_frames:
        frames = frames[: args.max_frames]
    print(f"{len(frames)} frames extracted", flush=True)

    out_frames = args.output.parent / f"{args.output.stem}_out"
    out_frames.mkdir(parents=True, exist_ok=True)

    # tile once — all frames share geometry
    tiles = list(make_tiles(w, h))
    print(f"{len(tiles)} tiles per frame (tile {TILE}, overlap {OVERLAP})", flush=True)

    import tempfile
    for idx, frame in enumerate(frames):
        img = Image.open(frame).convert("RGB")
        arr = np.array(img)
        restored = {}
        for t_i, (x, y, x2, y2) in enumerate(tiles):
            tile_img = Image.fromarray(arr[y:y2, x:x2])
            tw, th = tile_img.size
            # pad tile to exact 512 so runner sees a stable shape
            padded = Image.new("RGB", (TILE, TILE))
            padded.paste(tile_img, (0, 0))
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                padded.save(tdp / "in.png")
                # 1-frame video -> runner -> extract
                run_ffmpeg(["-framerate", "30", "-i", str(tdp / "in.png"),
                            "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p",
                            str(tdp / "in.mp4")])
                p = subprocess.run(
                    ["uv", "run", "--no-sync", "flashdreams-run-v2",
                     "v2v-flashvsr-v1.1-sparse-ratio-2.0",
                     "--output-path", str(tdp / "out.mp4"),
                     "--timeout", "unbound", "--mode", "mp4", "--",
                     "--video-path", str(tdp / "in.mp4")],
                    cwd=runner_cwd, capture_output=True, text=True,
                    env={"PATH": "/usr/local/bin:/usr/bin:/bin",
                         "HF_HOME": "/workspace/.hf_home",
                         "HF_TOKEN": Path("/root/.hf_token").read_text().strip()
                         if Path("/root/.hf_token").exists() else ""})
                if p.returncode != 0 or not (tdp / "out.mp4").exists():
                    raise RuntimeError(f"runner failed on tile {t_i}: {p.stderr[-400:]}")
                extract_frames(tdp / "out.mp4", tdp / "of")
                up = np.array(Image.open(sorted((tdp / "of").glob("f*.png"))[0]).convert("RGB"))
            # runner output is 128-aligned (e.g. 512x512 tile -> 1024x1024 or
            # 512x768 padded); center-crop to the tile's true scaled size
            want_h, want_w = (y2 - y) * args.scale, (x2 - x) * args.scale
            if up.shape[0] >= want_h and up.shape[1] >= want_w:
                off_y = (up.shape[0] - want_h) // 2
                off_x = (up.shape[1] - want_w) // 2
                restored[(x, y, x2, y2)] = up[off_y:off_y + want_h, off_x:off_x + want_w]
            else:
                # runner gave less than expected (shouldn't happen) — pad by edge
                ph = max(0, want_h - up.shape[0])
                pw = max(0, want_w - up.shape[1])
                restored[(x, y, x2, y2)] = np.pad(up, ((0, ph), (0, pw), (0, 0)), mode="edge")

        merged = blend_reassemble(restored, w, h, args.scale, (out_w, out_h))
        Image.fromarray(merged).save(out_frames / f"f{idx:06d}.png")
        if idx % 10 == 0:
            print(f"frame {idx}/{len(frames)}", flush=True)

    run_ffmpeg(["-framerate", f"{args.fps_out or fps:.6f}",
                "-i", str(out_frames / "f%06d.png"),
                "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
                str(args.output)])
    print(f"DONE {args.output} ({len(frames)} frames, {out_w}x{out_h})", flush=True)


if __name__ == "__main__":
    main()
