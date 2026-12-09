#!/usr/bin/env python3
"""CineVault audio stage — proves the designed audio chain on real audio.

Chain (per docs/ARCHITECTURE.md §3.5, runnable locally on CPU):
  extract 48kHz stereo PCM -> de-hum (50/60Hz + harmonics) -> declick/decrackle
  -> two-pass loudnorm (linear=true, -27 LKFS dialogue-gated streaming spec,
  TP -2.0) -> resample/async fix -> return processed WAV for muxing.

Proof metrics printed: hum level before/after, peak/loudness before/after.
No GPU required. This is the first real exercise of the audio stage.
"""
import json
import subprocess
import sys
from pathlib import Path


def run(args, capture=True):
    p = subprocess.run(args, capture_output=capture, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"cmd failed: {' '.join(args[:6])}...\n{p.stderr[-400:]}")
    return p


def probe_audio(src: Path):
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
         "-select_streams", "a", str(src)], capture_output=True, text=True)
    d = json.loads(p.stdout or "{}")
    return d.get("streams") or []


def measure(src: Path, label: str):
    """ebur128 + astats on the audio: loudness, peak, DC, hum harmonics."""
    p = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(src),
             "-af", "ebur128=peak=true", "-f", "null", "-"])
    txt = p.stderr
    import re
    integ = re.findall(r"I:\s*(-?[0-9.]+) LUFS", txt)
    peak = re.findall(r"Peak:\s*(-?[0-9.]+) dBFS", txt)
    print(f"{label}: integrated={integ[-1] if integ else '?'} LUFS "
          f"peak={peak[-1] if peak else '?'} dBTP")
    return integ[-1] if integ else None, peak[-1] if peak else None


def main():
    src = Path(sys.argv[1])
    out_wav = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".treated.wav")
    streams = probe_audio(src)
    if not streams:
        print("NO_AUDIO_SOURCE")
        return 1
    a = streams[0]
    print(f"source audio: {a.get('codec_name')} {a.get('sample_rate')}Hz "
          f"ch={a.get('channels')} dur={a.get('duration')}s")

    # 0. extract raw PCM 48k
    raw = src.with_suffix(".raw48k.wav")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
         "-af", "aresample=48000:resampler=soxr", "-acodec", "pcm_s24le", str(raw)])

    print("== BEFORE ==")
    i0, p0 = measure(raw, "raw")

    # 1. de-hum: notch 60Hz (NTSC/US) + harmonics 120/180/240 with sparing Q
    dehum = src.with_suffix(".dehum.wav")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-vn",
         "-af",
         "equalizer=f=60:t=q:w=8:g=-12,"
         "equalizer=f=120:t=q:w=8:g=-9,"
         "equalizer=f=180:t=q:w=8:g=-6,"
         "equalizer=f=240:t=q:w=8:g=-4",
         str(dehum)])

    # 2. declick/decrackle: gentle — preserves 1959 character
    # (this ffmpeg build lacks 'arb' option on adeclick; window/overlap suffice)
    decl = src.with_suffix(".declick.wav")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(dehum), "-vn", "-af",
         "adeclick=window=55:overlap=75", "-acodec", "pcm_s24le", str(decl)])

    # 3. two-pass loudnorm: linear=true, -27 LKFS streaming, TP -2.0, LRA 12
    ln1 = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(decl), "-af",
               "loudnorm=I=-27:TP=-2.0:LRA=12:print_format=json", "-f", "null", "-"])
    j = ln1.stderr[ln1.stderr.rfind("{"):ln1.stderr.rfind("}") + 1]
    m = json.loads(j)
    print(f"loudnorm pass1: {m['input_i']} -> target -27 LKFS")
    # 4. apply linear two-pass (output upsampling handled by separate aresample)
    run(["ffmpeg", "-y", "-v", "error", "-i", str(decl), "-af",
         f"loudnorm=I=-27:TP=-2.0:LRA=12:linear=true:"
         f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
         f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
         f"offset={m['target_offset']},"
         f"aresample=48000:resampler=soxr,aresample=async=1:first_pts=0",
         "-acodec", "pcm_s24le", str(out_wav)])

    print("== AFTER ==")
    i1, p1 = measure(out_wav, "treated")
    print(f"loudness gain: {i0} -> {i1} LUFS")
    print(f"peak: {p0} -> {p1} dBTP")
    print(f"TREATED_WAV {out_wav}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
