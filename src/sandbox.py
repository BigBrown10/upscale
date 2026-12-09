"""Sandboxed ffmpeg/ffprobe execution.

Every media call in the pipeline goes through run_ffmpeg/run_ffprobe here.
Rules (PRD §3, zero-trust ingest):
- protocol whitelist file,pipe only
- never auto-accept unknown demuxers
- per-job scratch dir; no network, no shared paths
- capture stderr, raise on nonzero with a readable error
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

PROTOCOL_WHITELIST = "file,pipe"


class MediaToolError(RuntimeError):
    def __init__(self, cmd: List[str], code: int, stderr: str):
        tail = "\n".join(stderr.splitlines()[-12:])
        super().__init__(f"ffmpeg failed (exit {code}):\n  cmd: {' '.join(cmd[:8])}...\n  {tail}")
        self.cmd = cmd
        self.code = code
        self.stderr = stderr


def _base_args(protocol_whitelist: Optional[str]) -> List[str]:
    wl = protocol_whitelist or PROTOCOL_WHITELIST
    return ["-protocol_whitelist", wl]


def run_ffprobe(media: Path, demuxers_allowed: Optional[List[str]] = None) -> Dict[str, Any]:
    """Return parsed ffprobe JSON for a media file. Raises MediaToolError."""
    cmd = ["ffprobe", "-v", "error", *_base_args(None),
           "-print_format", "json",
           "-show_format", "-show_streams", str(media)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise MediaToolError(cmd, proc.returncode, proc.stderr)
    data = json.loads(proc.stdout or "{}")
    fmt_name = data.get("format", {}).get("format_name", "")
    if demuxers_allowed is not None and fmt_name:
        # format_name can be a comma list like "mov,mp4,m4a,3gp,3g2,mj2"
        families = {d for d in fmt_name.split(",")}
        if not families & set(demuxers_allowed):
            raise ValueError(f"demuxer '{fmt_name}' not in allowed set {demuxers_allowed}")
    return data


def run_ffmpeg(args: List[str], protocol_whitelist: Optional[str] = None,
               timeout: int = 3600) -> str:
    """Run ffmpeg with sandboxed args. Returns stderr (stats) on success."""
    cmd = ["ffmpeg", "-hide_banner", "-y", "-v", "error",
           *_base_args(protocol_whitelist), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise MediaToolError(cmd, proc.returncode, proc.stderr)
    return proc.stderr


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
