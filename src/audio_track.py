"""Audio track: restoration + mastering. Runs once per job, in parallel
with chunk restoration.

Mock profile: extract PCM, de-hum notches, loudnorm two-pass — all real
ffmpeg. D/M/E separation and MossFormer2 are GPU-phase additions; the
interface here is stable so the controller can already run the full loop.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from .config import PipelineConfig
from .sandbox import MediaToolError, run_ffmpeg, run_ffprobe


def extract_pcm(source: Path, out_wav: Path, cfg: PipelineConfig) -> Path:
    """48kHz/24-bit stereo PCM extract."""
    sr = cfg.audio.sample_rate
    depth = {16: "s16le", 24: "s24le", 32: "s32le"}[cfg.audio.bit_depth]
    run_ffmpeg(["-i", str(source), "-vn",
                "-ar", str(sr), "-ac", "2", "-c:a", f"pcm_{depth}",
                str(out_wav)])
    return out_wav


def dehum_declick(in_wav: Path, out_wav: Path, cfg: PipelineConfig) -> Path:
    """Notch 50/60Hz + harmonics (up to 8), then declick.
    bandreject is the portable choice (notch is not in all builds)."""
    parts: list[str] = []
    for f0 in cfg.audio.dehum_freqs:
        for h in range(1, 9):
            f = f0 * h
            if f < 20000:
                parts.append(f"bandreject=f={f}:w=0.05")
    chain = ",".join(parts + ["adeclick"])
    run_ffmpeg(["-i", str(in_wav), "-af", chain, str(out_wav)])
    return out_wav


def separate_stems(in_wav: Path, stems_dir: Path, cfg: PipelineConfig,
                   profile: str = "mock") -> Dict[str, Path]:
    """D/M/E separation. mock: passthrough as dialogue (the honest stub).
    gpu: BandIt/CineSubNet (wiring lands with weights)."""
    stems_dir.mkdir(parents=True, exist_ok=True)
    dialogue = stems_dir / "dialogue.wav"
    music = stems_dir / "music.wav"
    effects = stems_dir / "effects.wav"
    if profile == "mock":
        # passthrough: dialogue = full mix; music/effects silent copies
        run_ffmpeg(["-i", str(in_wav), "-map", "0:a", str(dialogue)])
        run_ffmpeg(["-i", str(in_wav), "-af", "volume=0", str(music)])
        run_ffmpeg(["-i", str(in_wav), "-af", "volume=0", str(effects)])
    else:
        raise NotImplementedError("D/M/E separation lands with GPU-phase weights")
    return {"dialogue": dialogue, "music": music, "effects": effects}


def enhance_dialogue(dialogue: Path, out: Path, profile: str = "mock") -> Path:
    """MossFormer2_SE_48K in gpu profile; mock passthrough."""
    if profile == "mock":
        run_ffmpeg(["-i", str(dialogue), "-c:a", "copy", str(out)])
        return out
    raise NotImplementedError("MossFormer2 lands with GPU-phase weights")


def measure_loudness(media: Path) -> Dict[str, float]:
    """ebur128 measure pass for two-pass loudnorm."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(media),
         "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, timeout=1800)
    text = proc.stderr
    integrated = float(re.search(r"I:\s*(-?[0-9.]+)\s*LUFS", text).group(1))
    tp = float(re.search(r"Peak:\s*(-?[0-9.]+)\sdBFS", text).group(1))
    lra = float(re.search(r"LRA:\s*(-?[0-9.]+)\s*LU", text).group(1))
    return {"integrated_lufs": integrated, "true_peak_dbtp": tp, "lra": lra}


def two_pass_loudnorm(in_wav: Path, out_wav: Path, cfg: PipelineConfig,
                      target_lufs: float) -> Dict[str, Any]:
    """Measure then apply (linear=true). Resample back after (dynamic-mode
    loudnorm silently upsamples to 192kHz)."""
    m1 = measure_loudness(in_wav)
    ln = (
        f"loudnorm=I={target_lufs}:TP={cfg.audio.loudnorm.tp_dbtp}:"
        f"LRA={cfg.audio.loudnorm.lra_min}:measured_I={m1['integrated_lufs']}:"
        f"measured_TP={m1['true_peak_dbtp']}:measured_LRA={m1['lra']}:"
        f"measured_thresh={m1['integrated_lufs'] - 10}:linear=true:print_format=json"
    )
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(in_wav),
         "-af", ln, "-ar", str(cfg.audio.loudnorm.resample_after),
         "-c:a", "pcm_s24le", str(out_wav)],
        capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise MediaToolError(["ffmpeg", "-af", ln], proc.returncode, proc.stderr)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, re.S)
    stats = json.loads(m.group(0)) if m else {}
    return {"measured": m1, "applied": stats}


def master_audio(source: Path, workspace: Path, cfg: PipelineConfig,
                 profile: str = "mock",
                 replace_score: Optional[Path] = None) -> Dict[str, Any]:
    """Full audio chain. Returns dict with paths + measurements."""
    aw = workspace / "audio"
    aw.mkdir(parents=True, exist_ok=True)
    pcm = extract_pcm(source, aw / "source_pcm.wav", cfg)
    clean = dehum_declick(pcm, aw / "dehum.wav", cfg)
    stems = separate_stems(clean, aw / "stems", cfg, profile=profile)
    dialogue = enhance_dialogue(stems["dialogue"], aw / "dialogue_enh.wav", profile)

    target_lufs = cfg.audio.loudnorm.streaming_lufs
    mix = aw / "mix.wav"
    if replace_score:
        # sidechaincompress: music=score ducked under dialogue
        run_ffmpeg([
            "-i", str(replace_score), "-i", str(dialogue),
            "-filter_complex",
            "[0:a][1:a]sidechaincompress=threshold=0.03:ratio=4:attack=50:release=400[duck];"
            "[1:a][duck]amix=inputs=2:duration=longest[mix]",
            "-map", "[mix]", str(mix),
        ])
    else:
        # re-sum stems (mock: dialogue passthrough)
        run_ffmpeg(["-i", str(dialogue), "-c:a", "copy", str(mix)])

    mastered = two_pass_loudnorm(mix, aw / "mastered.wav", cfg, target_lufs)
    return {
        "mastered_wav": str((aw / "mastered.wav").resolve()),
        "stems": {k: str(v.resolve()) for k, v in stems.items()},
        "loudnorm": mastered,
    }
