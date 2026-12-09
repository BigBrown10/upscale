"""Canary: the QC gate MUST reject today's real failure class.

Builds the exact artifact that shipped tonight (context-blind tiles blended
into one frame -> zone texture disagreement) synthetically, then requires
run_qc_v2 to FAIL it. Also requires the gate to PASS a clean upscaled frame.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

TILE = 128  # simulate tile size in the synthetic canvas


def make_clean_scene(w: int, h: int) -> np.ndarray:
    """A plausible 'film frame': gradient bg + face-ish blob + detail lines."""
    x = np.linspace(0, 4 * np.pi, w)
    y = np.linspace(0, 4 * np.pi, h)
    xx, yy = np.meshgrid(x, y)
    base = (np.sin(xx) * 20 + 40).astype(np.float32)
    # face blob
    cx, cy = w // 2, h // 2
    yy_, xx_ = np.mgrid[0:h, 0:w]
    mask = ((xx_ - cx) ** 2 + (yy_ - cy) ** 2) < (min(w, h) // 5) ** 2
    base[mask] += 60
    detail = (np.sin(xx_ / 7.0) * 6 + np.sin(yy_ / 11.0) * 6)
    img = base + detail
    return np.clip(img, 0, 255).astype(np.uint8)


def shard_like_tiles(img: np.ndarray, tile: int, seed: int) -> np.ndarray:
    """Each tile restored independently with DIFFERENT invented texture
    (different phase/contrast) then blended — the tonight artifact.
    Grayscale (2D) throughout; the real pipeline blends RGB (3D)."""
    h, w = img.shape
    acc = np.zeros((h, w), dtype=np.float32)
    wgt = np.zeros((h, w), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for ty in range(0, h, tile):
        for tx in range(0, w, tile):
            t = img[ty:ty + tile, tx:tx + tile].astype(np.float32)
            phase = rng.uniform(0, 2 * np.pi)
            gain = rng.uniform(0.3, 3.0)
            gx, gy = np.meshgrid(np.linspace(0, 1, t.shape[1]),
                                 np.linspace(0, 1, t.shape[0]))
            invent = np.sin(2 * np.pi * (gx + gy) + phase) * 18 * gain
            up = t + (t - t.mean()) * (gain - 1) * 0.5 + invent * (t > t.mean() + 8).astype(np.float32)
            ys, xs = min(ty + tile, h), min(tx + tile, w)
            patch = up[: ys - ty, : xs - tx]
            ov = min(tile // 4, patch.shape[0], patch.shape[1])
            wy = np.ones(patch.shape[0], dtype=np.float32)
            wx = np.ones(patch.shape[1], dtype=np.float32)
            ramp = np.linspace(0.1, 1.0, ov, dtype=np.float32)
            if ty > 0:
                wy[:ov] = np.minimum(wy[:ov], ramp)
            if ys < h:
                wy[-ov:] = np.minimum(wy[-ov:], ramp[::-1])
            if tx > 0:
                wx[:ov] = np.minimum(wx[:ov], ramp)
            if xs < w:
                wx[-ov:] = np.minimum(wx[-ov:], ramp[::-1])
            w2 = wy[:, None] * wx[None, :]
            acc[ty:ys, tx:xs] += patch * w2
            wgt[ty:ys, tx:xs] += w2
    out = acc / np.maximum(wgt, 1e-6)
    return np.clip(out, 0, 255).astype(np.uint8)


def upscale_ref(img: np.ndarray, scale: int) -> np.ndarray:
    h, w = img.shape
    return np.array(Image.fromarray(img).resize((w * scale, h * scale), Image.BICUBIC))


def write_video(frames: list[np.ndarray], out: Path, fps: float = 30.0) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / (out.stem + "_pngs")
    tmp.mkdir(exist_ok=True)
    for i, f in enumerate(frames):
        Image.fromarray(f).save(tmp / f"m{i:06d}.png")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-v", "error", "-framerate", f"{fps}",
         "-i", str(tmp / "m%06d.png"), "-c:v", "libx264", "-crf", "12",
         "-pix_fmt", "yuv420p", str(out)],
        check=True, capture_output=True)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    from src.qc_gate import run_qc_v2, texture_coherence
    # config is heavy; bypass with a tiny stub matching the QCConfig shape
    class _St:  # minimal duck for run_qc
        pass
    import src.config as C
    cfg = C.load_config(Path("config/pipeline.yaml"))

    work = Path("tests/work_canary")
    work.mkdir(parents=True, exist_ok=True)
    scene = make_clean_scene(400, 304)
    scale = 4

    # "good": clean bicubic upscale (deterministic, no invention)
    good = upscale_ref(scene, scale)
    # "bad": the tonight artifact — independent tiles with divergent invention
    bad = shard_like_tiles(upscale_ref(scene, 1), TILE, seed=7)
    bad_full = bad  # already big-ish; use as-is scaled modestly
    bad_up = upscale_ref(bad, 1)

    src_vid = work / "src.mp4"
    good_vid = work / "good.mp4"
    bad_vid = work / "bad.mp4"
    write_video([scene] * 30, src_vid)
    write_video([good] * 30, good_vid)
    write_video([bad_up] * 30, bad_vid)

    co_good = texture_coherence(src_vid, good_vid)
    co_bad = texture_coherence(src_vid, bad_vid)
    v_good = run_qc_v2(src_vid, good_vid, cfg)
    v_bad = run_qc_v2(src_vid, bad_vid, cfg)

    print(f"coherence good={co_good} bad={co_bad}")
    print(f"good verdict passed={v_good.passed} failed={v_good.failed}")
    print(f"bad verdict passed={v_bad.passed} failed={v_bad.failed}")

    ok = (not v_good.passed is None and v_good.passed) and (not v_bad.passed)
    if v_good.passed and not v_bad.passed and co_bad is not None and co_good > co_bad:
        print("CANARY PASS: gate discriminates clean vs sharded")
        return 0
    print("CANARY FAIL: gate cannot yet discriminate — coherence floor needs calibration")
    return 1


if __name__ == "__main__":
    sys.exit(main())
