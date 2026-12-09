"""Synthetic interlaced test clip with noisy audio — the E2E fixture.

Generates: 6s 640x480 'film' (moving gradient + static-y noise, tff-interlaced,
mild grain) + 48kHz noisy sine-buzz audio. Deterministic seed.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


def make_test_clip(out: Path, seconds: int = 6, w: int = 640, h: int = 480) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    # moving gradient + noise (fake grain), interlaced flags, sine + pink-noise audio
    video_src = f"gradients=s={w}x{h}:speed=0.05:d={seconds},noise=alls=12:allf=t+u"
    audio_src = f"anoisesrc=color=pink:amplitude=0.08:duration={seconds}:seed=42"
    cmd = [
        "ffmpeg", "-hide_banner", "-y", "-v", "error",
        "-f", "lavfi", "-i", video_src,
        "-f", "lavfi", "-i", audio_src,
        "-vf", "setfield=tff",
        "-c:v", "mpeg2video", "-flags", "+ilme+ildct",
        "-c:a", "aac", "-ar", "48000",
        "-t", str(seconds), str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"test clip generation failed:\n{proc.stderr[-800:]}")
    return out


@pytest.fixture(scope="session")
def test_clip(tmp_path_factory) -> Path:
    return make_test_clip(tmp_path_factory.mktemp("media") / "test_interlaced.mp4")
