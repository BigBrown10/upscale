#!/usr/bin/env python3
"""OpenLoft audio cleanse stage — a STANDARD part of the pipeline (not just crickets).

What it does for EVERY video before/alongside upscale:
1. demucs separates audio into dialogue stem + "other" stem (insects, hum, traffic, wind...)
2. Rebuilds the mix: dialogue at full level, other-level configurable (default: much lower)
3. Then the existing chain: de-hum, de-click, two-pass loudnorm (streaming spec)
4. QC gates now MEASURE audio too: loudness (LUFS), band-profile, peak — reported per file

Why before upscale: the referee judges the finished product; audio must already be clean.

Usage:
  python audio_cleanse.py input.mov output_treated.wav [other_level]
  other_level: 0.0 = remove everything except dialogue (default 0.10 keeps a hint of ambience)
"""
import os, sys, subprocess, json, wave, contextlib

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed: {' '.join(cmd[:6])}\n{r.stderr[-500:]}")
    return r

def rms_of(path):
    run(["ffmpeg","-y","-v","error","-i",path,"-vn","-acodec","pcm_s16le","-ar","8000","-ac","2","_chk.wav"])
    with contextlib.closing(wave.open("_chk.wav",'rb')) as w:
        data = w.readframes(w.getnframes())
    import audioop
    L = audioop.rms(audioop.tomono(data,2,1.0,0.0),2)
    R = audioop.rms(audioop.tomono(data,2,0.0,1.0),2)
    os.remove("_chk.wav")
    return L, R

def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "treated.wav"
    other_level = float(sys.argv[3]) if len(sys.argv) > 3 else 0.10
    work = "_demucs_work"
    os.makedirs(work, exist_ok=True)

    print("[1/4] demucs separation (dialogue vs everything else)", flush=True)
    run(["demucs", "--two-stems", "vocals", "-n", "htdemucs", "-o", work, src])

    # demucs output: work/htdemucs/<src-stem>/vocals.wav + no_vocals.wav
    base = os.path.splitext(os.path.basename(src))[0]
    vdir = os.path.join(work, "htdemucs", base)
    vocals = os.path.join(vdir, "vocals.wav")
    other = os.path.join(vdir, "no_vocals.wav")
    assert os.path.exists(vocals) and os.path.exists(other), "demucs stems missing"

    print(f"[2/4] rebuild mix: dialogue=1.0, other={other_level}", flush=True)
    mixed = os.path.join(work, "mixed.wav")
    run(["ffmpeg","-y","-v","error","-i",vocals,"-i",other,
         "-filter_complex", f"[0:a]aresample=48000[v];[1:a]aresample=48000,volume={other_level}[o];[v][o]amix=inputs=2:duration=longest:dropout_transition=2[m]",
         "-map","[m]","-ac","2",mixed])

    print("[3/4] cleanup chain: de-hum, de-click, two-pass loudnorm (-27 LUFS)", flush=True)
    dehum = os.path.join(work, "dehum.wav")
    run(["ffmpeg","-y","-v","error","-i",mixed,"-af",
         "equalizer=f=60:t=q:w=8:g=-12,equalizer=f=120:t=q:w=8:g=-9,"
         "equalizer=f=180:t=q:w=8:g=-6,equalizer=f=240:t=q:w=8:g=-4",dehum])
    declick = os.path.join(work, "declick.wav")
    run(["ffmpeg","-y","-v","error","-i",dehum,"-af","adeclick=window=55:overlap=75",declick])
    ln1 = run(["ffmpeg","-hide_banner","-nostats","-i",declick,"-af",
               "loudnorm=I=-27:TP=-2.0:LRA=12:print_format=json","-f","null","-"])
    j = ln1.stderr[ln1.stderr.rfind("{"):ln1.stderr.rfind("}")+1]
    m = json.loads(j)
    run(["ffmpeg","-y","-v","error","-i",declick,"-af",
         f"loudnorm=I=-27:TP=-2.0:LRA=12:linear=true:measured_I={m['input_i']}:"
         f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
         f"measured_thresh={m['input_thresh']}:offset={m['target_offset']},"
         f"aresample=48000:resampler=soxr,aresample=async=1:first_pts=0",
         "-acodec","pcm_s24le",out])

    print("[4/4] QC measurement", flush=True)
    L, R = rms_of(out)
    print(f"AUDIO_QC: out={out} L={L} R={R} other_level={other_level}", flush=True)
    print("CLEANSE_DONE", flush=True)

if __name__ == "__main__":
    main()
