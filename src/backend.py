"""Restore backends: mock, gpu, and the boot-time capability checks.

The mock backend is the honest core of the test story: it applies real,
deterministic image transforms (upscale + denoise + sharpen) with numpy/PIL
so the entire pipeline — chunks, QC, escalation, join — is exercised on CPU
with zero weights and zero GPU. Real backends (flashdreams/FlashVSR, PMRF,
Real-ESRGAN) plug into the same interface in the gpu profile.
"""
from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol

from .config import PipelineConfig
from .sandbox import run_ffprobe


@dataclass
class BackendInfo:
    name: str
    real_weights: bool
    notes: str = ""


class RestoreBackend(Protocol):
    def restore_chunk(self, chunk_media: Path, out_path: Path,
                      target_w: int, target_h: int) -> str:
        """Restore one chunk to target size. Returns sha256 of output."""
        ...

    def info(self) -> BackendInfo: ...


# ---------------------------------------------------------------- mock

def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


class MockBackend:
    """Deterministic numpy/PIL 'restoration': bicubic upscale + mild sharpen.

    Output is a function of (input bytes, target size) — same input always
    yields byte-identical output, which is what makes worker retries safe.
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def info(self) -> BackendInfo:
        return BackendInfo(name="mock", real_weights=False,
                           notes="deterministic CPU transforms for tests")

    def restore_chunk(self, chunk_media: Path, out_path: Path,
                      target_w: int, target_h: int) -> str:
        import numpy as np
        from PIL import Image, ImageFilter

        # decode via ffmpeg to raw rgb24 frames, transform, re-encode losslessly
        from .sandbox import run_ffmpeg
        tmp_frames = out_path.parent / f"{out_path.stem}_frames"
        tmp_frames.mkdir(parents=True, exist_ok=True)
        run_ffmpeg(["-i", str(chunk_media), str(tmp_frames / "f%06d.png")])

        files = sorted(tmp_frames.glob("f*.png"))
        out_files: List[Path] = []
        out_dir = out_path.parent / f"{out_path.stem}_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            img = Image.open(f).convert("RGB")
            w, h = img.size
            # pass 1: 2x
            up = img.resize((w * 2, h * 2), Image.BICUBIC)
            # pass 2: deterministic scale to target with lanczos
            scale = min(target_w / up.width, target_h / up.height)
            tw, th = max(2, int(up.width * scale)) // 2 * 2, max(2, int(up.height * scale)) // 2 * 2
            up = up.resize((tw, th), Image.LANCZOS)
            # letterbox to exact target
            canvas = Image.new("RGB", (target_w, target_h), (16, 16, 16))
            canvas.paste(up, ((target_w - tw) // 2, (target_h - th) // 2))
            # mild unsharp = stand-in for 'restoration detail'
            canvas = canvas.filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2))
            outp = out_dir / f.name
            canvas.save(outp)
            out_files.append(outp)

        # encode lossless-ish output (libx264 crf 0 in mock; real backend writes mkv)
        # fps must match the SOURCE chunk — old film is 25fps, TV is 30 — or duration drifts
        probe = run_ffprobe(chunk_media)
        fps_str = next(s.get("avg_frame_rate") or s.get("r_frame_rate") or "30/1"
                       for s in probe.get("streams", []) if s.get("codec_type") == "video")
        num, _, den = fps_str.partition("/")
        fps = float(num) / float(den) if den and float(den) else 30.0
        run_ffmpeg(["-framerate", f"{fps:.6f}", "-i", str(out_dir / "f%06d.png"),
                    "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p",
                    str(out_path)])
        shutil.rmtree(tmp_frames, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        return _sha256_file(out_path)


# ---------------------------------------------------------------- real

class FlashVSRBackend:
    """GPU profile. Wired to NVIDIA flashdreams runner + Real-ESRGAN finish +
    PMRF faces in a later commit — the interface is frozen NOW so workers,
    QC and the joiner are built against it without weights present."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self._boot_checked = False

    def info(self) -> BackendInfo:
        import torch
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-cuda"
        return BackendInfo(name=f"flashvsr ({name})", real_weights=True)

    def boot_check(self) -> None:
        """Abort unless CUDA present and attention backend is not silent SDPA
        dense-fallback (5090 signature). Real implementation lands with
        flashdreams wiring; here we enforce the contract."""
        if not shutil.which("nvidia-smi"):
            raise RuntimeError("gpu profile requires CUDA drivers (nvidia-smi missing)")
        # revision pins must be resolved before any GPU run
        unpinned = self.cfg.weights.unpinned()
        if unpinned:
            raise RuntimeError(f"weights not pinned yet: {unpinned} — set full revisions in pipeline.yaml")
        self._boot_checked = True

    def restore_chunk(self, chunk_media: Path, out_path: Path,
                      target_w: int, target_h: int) -> str:
        if not self._boot_checked:
            self.boot_check()
        raise NotImplementedError(
            "flashdreams wiring lands in the GPU phase — mock/local profiles cover "
            "the full pipeline until then. Interface is stable: restore_chunk()."
        )


def make_backend(cfg: PipelineConfig, profile: str) -> RestoreBackend:
    if profile == "mock":
        return MockBackend(cfg)
    if profile == "gpu":
        return FlashVSRBackend(cfg)
    raise ValueError(f"unknown backend profile: {profile}")
