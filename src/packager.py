"""Packager: join verified chunks, mux mastered audio, export deliverables.

Join rule: only QC_PASS/DONE/FALLBACK_DONE chunks, in manifest order,
lossless concat. The 45s sales demo picks the highest-dialogue-energy
window and renders a labeled 1080p split-screen.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import PipelineConfig
from .sandbox import MediaToolError, run_ffmpeg, run_ffprobe


def make_concat_list(chunk_files: List[Path], concat_path: Path) -> Path:
    lines = [f"file '{f.resolve().as_posix()}'" for f in chunk_files]
    concat_path.write_text("\n".join(lines), encoding="utf-8")
    return concat_path


def join_chunks(chunk_files: List[Path], out_path: Path,
                concat_list: Path) -> Path:
    make_concat_list(chunk_files, concat_list)
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(concat_list),
                "-c", "copy", str(out_path)])
    return out_path


def mux_audio(video_join: Path, mastered_wav: Path, out: Path) -> Path:
    run_ffmpeg(["-i", str(video_join), "-i", str(mastered_wav),
                "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                "-shortest", str(out)])
    return out


def export_prores(mux_src: Path, out: Path, cfg: PipelineConfig) -> Path:
    run_ffmpeg(["-i", str(mux_src), "-c:v", "prores_ks",
                "-profile:v", "3",  # HQ
                "-c:a", "pcm_s24le", str(out)])
    return out


def export_web(mux_src: Path, out: Path, cfg: PipelineConfig) -> Path:
    run_ffmpeg(["-i", str(mux_src), "-c:v", "libx265",
                "-profile:v", "main10", "-crf", str(cfg.packager.web.crf),
                "-c:a", "aac", "-b:a", cfg.packager.web.audio_bitrate,
                "-tag:v", "hvc1", str(out)])
    return out


def _drawtext(text: str) -> str:
    """drawtext with an explicit font file (fontconfig crashes on Windows
    builds without a config). Falls back to no label if no font found.
    The C: drive colon must be escaped for the filtergraph parser."""
    for f in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(f).exists():
            escaped = f.replace(":", "\\:").replace("'", "\\'")
            return (f"drawtext=fontfile='{escaped}':text='{text}':"
                    "fontsize=36:fontcolor=white:box=1:boxcolor=black@0.5:x=20:y=20")
    return "null"  # no label rather than a crash


def split_screen_demo(source_sd: Path, restored_4k: Path, start_s: float,
                      seconds: int, out: Path, cfg: PipelineConfig) -> Path:
    """1080p side-by-side: left = source upscaled to half-height, right =
    restored downscaled to half-height. Labels burned in when a font exists."""
    h = cfg.packager.demo.height
    half_h = h // 2
    labels = cfg.packager.demo.labels
    # both panels scaled to the same explicit width (vstack requires it);
    # aspect differences are letterboxed by scale's force_original_aspect_ratio
    half_w = 960
    vf = (
        f"[0:v]trim=start={start_s}:duration={seconds},setpts=PTS-STARTPTS,"
        f"scale={half_w}:{half_h}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={half_w}:{half_h}:(ow-iw)/2:(oh-ih)/2,{_drawtext(labels[0])}[l];"
        f"[1:v]trim=start={start_s}:duration={seconds},setpts=PTS-STARTPTS,"
        f"scale={half_w}:{half_h}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={half_w}:{half_h}:(ow-iw)/2:(oh-ih)/2,{_drawtext(labels[1])}[r];"
        f"[l][r]vstack=inputs=2[v]"
    )
    run_ffmpeg(["-i", str(source_sd), "-i", str(restored_4k),
                "-filter_complex", vf, "-map", "[v]",
                "-an",  # demo is video-only; avoids dangling audio streams
                "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                str(out)])
    return out


def package(workspace: Path, chunks_dir: Path, manifest_order: List[str],
            joinable: List[str], mastered_wav: Path, source_sd: Path,
            cfg: PipelineConfig, demo_window: Optional[float] = None) -> Dict[str, Any]:
    out_dir = workspace / "deliverables"
    out_dir.mkdir(parents=True, exist_ok=True)

    join_ids = [c for c in manifest_order if c in set(joinable)]
    files = [chunks_dir / cid / "restored.mkv" for cid in join_ids]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"joinable chunks missing outputs: {missing}")

    join = join_chunks(files, out_dir / "joined.mkv", out_dir / "concat.txt")
    muxed = mux_audio(join, mastered_wav, out_dir / "muxed.mp4")

    prores = export_prores(muxed, out_dir / "master_4k_prores.mov", cfg)
    web = export_web(muxed, out_dir / "master_4k_web.mp4", cfg)

    demo_start = demo_window if demo_window is not None else 0.0
    demo = split_screen_demo(source_sd, web, demo_start,
                             cfg.packager.demo.seconds,
                             out_dir / "sales_demo_45s.mp4", cfg)

    return {
        "deliverables": {
            "prores": str(prores.resolve()),
            "web": str(web.resolve()),
            "demo": str(demo.resolve()),
        },
        "joined_chunks": join_ids,
    }
