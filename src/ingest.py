"""Stage 0: sandboxed ingest & validation.

ffprobe validation -> SHA-256 -> rights gate -> interlace detection.
Writes source_manifest.json in the job workspace. No neural nets here.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from .config import PipelineConfig
from .sandbox import MediaToolError, run_ffprobe

BLOCK_SIZE = 1 << 20  # 1 MiB


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(BLOCK_SIZE):
            h.update(chunk)
    return h.hexdigest()


class RightsError(PermissionError):
    pass


class MediaError(ValueError):
    pass


def probe_streams(probe: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the facts we care about from ffprobe JSON."""
    fmt = probe.get("format") or {}
    streams = probe.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise MediaError("no video stream found")

    duration = float(fmt.get("duration") or video.get("duration") or 0.0)
    fps_raw = video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1"
    num, _, den = fps_raw.partition("/")
    fps = float(num) / float(den) if den and float(den) else 0.0

    return {
        "duration_s": duration,
        "width": int(video.get("width", 0)),
        "height": int(video.get("height", 0)),
        "fps": fps,
        "vfr": (video.get("avg_frame_rate", "0/0") != video.get("r_frame_rate", "0/0")),
        "field_order": video.get("field_order", "unknown"),
        "pix_fmt": video.get("pix_fmt", "unknown"),
        "has_audio": audio is not None,
        "audio_sample_rate": int(audio.get("sample_rate", 0)) if audio else 0,
        "container": fmt.get("format_name", ""),
        "n_streams": len(streams),
    }


def validate_media(probe: Dict[str, Any], facts: Dict[str, Any], cfg: PipelineConfig) -> None:
    ing = cfg.ingest
    container_families = {d for d in facts["container"].split(",")} if facts["container"] else set()
    if not container_families & set(ing.allowed_demuxers):
        raise MediaError(f"container '{facts['container']}' not allowed")
    if facts["fps"] <= 0:
        raise MediaError("invalid/zero frame rate")
    if ing.reject_vfr and facts["vfr"]:
        # allowed only if CFR-normalizable (fps derivable); we flag, controller decides
        if not facts["fps"]:
            raise MediaError("VFR stream with no derivable constant frame rate")
    if facts["width"] <= 0 or facts["height"] <= 0:
        raise MediaError("invalid dimensions")


def rights_gate(duration_s: float, attestation: Optional[str], cfg: PipelineConfig) -> None:
    if duration_s > cfg.job.rights_gate_seconds and not attestation:
        raise RightsError(
            f"content is {duration_s:.0f}s (> {cfg.job.rights_gate_seconds}s): "
            "--rights-attestation <sha256> is required before processing full features"
        )


def detect_interlaced(media: Path, sample_seconds: float = 2.0) -> bool:
    """Run idet on a sample; treat >10% interlaced frames as interlaced."""
    args = [
        "-i", str(media), "-vf", "idet", "-frames:v", str(int(sample_seconds * 30)),
        "-f", "null", "-",
    ]
    try:
        from .sandbox import run_ffmpeg
        stderr = run_ffmpeg(args)
    except MediaToolError as e:
        raise MediaError(f"idet failed: {e}") from e
    # idet prints a summary; count TFF/BFF vs progressive
    interlaced = sum(int(x) for x in
                     ["".join(c for c in line if c.isdigit())
                      for line in stderr.splitlines()
                      if "TFF" in line or "BFF" in line] if x.isdigit())
    progressive = 0
    for line in stderr.splitlines():
        if "Progressive" in line:
            digits = "".join(c for c in line.split(":")[-1] if c.isdigit())
            progressive = int(digits) if digits else 0
    total = interlaced + progressive
    return total > 0 and (interlaced / total) > 0.10


def ingest(media: Path, workspace: Path, cfg: PipelineConfig,
           attestation: Optional[str] = None) -> Dict[str, Any]:
    """Full ingest. Returns manifest dict and writes source_manifest.json."""
    if not media.exists():
        raise MediaError(f"input not found: {media}")
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe not on PATH — install ffmpeg first")

    probe = run_ffprobe(media, demuxers_allowed=cfg.ingest.allowed_demuxers)
    facts = probe_streams(probe)
    validate_media(probe, facts, cfg)
    rights_gate(facts["duration_s"], attestation, cfg)
    interlaced = detect_interlaced(media)

    manifest = {
        "input_path": str(media.resolve()),
        "input_sha256": sha256_file(media),
        "attestation": attestation,
        "rights_ok": True,
        "interlaced": interlaced,
        "streams": facts,
        "ffprobe": probe,
    }
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
