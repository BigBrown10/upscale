#!/usr/bin/env python3
"""NOTLD 52s sample on int8 (production-approved bake-off winner).

Geometry: 960x720 source -> 2x = 1920x1440 (fits untiled; 4x is a separate
spatial-tiling build). Segments: A=29 algebra (kept=out[OV:], gapless).
Audio: audio_stage chain (dehum/declick/loudnorm), then mux.
Referee: frame count + coherence + eye-with-baseline on the final.
"""
import os as _os
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import os, sys, time, subprocess, json
sys.path.insert(0, "/root")
sys.path.insert(0, "/root/official_flashvsr")
os.chdir("/root/official_flashvsr/examples/WanVSR")

import numpy as np
import torch
import imageio
from einops import rearrange
from PIL import Image
from torchao.quantization import quantize_, Int8WeightOnlyConfig
from torch.nn import Linear

from diffsynth import ModelManager, FlashVSRFullPipeline
from utils.utils import Causal_LQ4x_Proj

SCALE = float(_os.environ.get("CV_SCALE_GEO", "2.0"))
CLIP = _os.environ.get("CV_CLIP", "/root/notld_barbra_52s.mp4")
OUT = _os.environ.get("CV_OUT", "/root/notld_2x_restored.mp4")
A, OV = 29, 8
SEG_LO = int(_os.environ.get("CV_SEG_LO", "0"))       # first segment this box renders
SEG_HI = int(_os.environ.get("CV_SEG_HI", "999999"))  # one past last segment
SEG_TAG = _os.environ.get("CV_SEG_TAG", "")           # filename prefix (e.g. "b_")


def pil_to_cpu(img):
    t = torch.from_numpy(np.ascontiguousarray(np.asarray(img, np.uint8)))
    t = t.to(torch.float32).permute(2, 0, 1) / 255.0 * 2.0 - 1.0
    return t.to(torch.bfloat16)


def build_pipe_int8():
    mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    mm.load_models([
        "./FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors",
        "./FlashVSR-v1.1/Wan2.1_VAE.pth",
    ])
    pipe = FlashVSRFullPipeline.from_model_manager(mm, device="cuda")
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(
        in_dim=3, out_dim=1536, layer_num=1).to("cuda", dtype=torch.bfloat16)
    pipe.denoising_model().LQ_proj_in.load_state_dict(
        torch.load("./FlashVSR-v1.1/LQ_proj_in.ckpt", map_location="cpu"), strict=True)
    pipe.denoising_model().LQ_proj_in.to("cuda")
    pipe.vae.model.encoder = None
    pipe.vae.model.conv1 = None
    pipe.to("cuda")
    def _is_dit_linear(mod, name):
        return type(mod) is Linear and "LQ_proj_in" not in name
    if _os.environ.get("CV_PRECISION", "int8") == "int8":
        quantize_(pipe.denoising_model(), Int8WeightOnlyConfig(), filter_fn=_is_dit_linear)
        print("int8: DiT linears quantized (LQ_proj_in excluded)", flush=True)
    else:
        print("bf16: full precision run", flush=True)
    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    pipe.init_cross_kv()
    pipe.load_models_to_device(["dit", "vae"])
    return pipe


def main():
    rdr = imageio.get_reader(CLIP)
    first = Image.fromarray(rdr.get_data(0)).convert("RGB")
    w0, h0 = first.size
    sW, sH = int(round(w0 * SCALE)), int(round(h0 * SCALE))
    tW, tH = (sW // 128) * 128, (sH // 128) * 128
    meta = rdr.get_meta_data()
    fps = int(round((meta.get("fps") or 30)))
    # frame count via ffprobe — never materialize the reader in RAM
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                         "-count_packets", "-show_entries", "stream=nb_read_packets",
                         "-of", "csv=p=0", CLIP], capture_output=True, text=True)
    total = int(pr.stdout.strip() or 0)
    if total <= 0:
        # last resort: duration * fps
        pr2 = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                              "format=duration", "-of", "csv=p=0", CLIP],
                             capture_output=True, text=True)
        total = int(float(pr2.stdout.strip()) * fps)
    print(f"total={total} via ffprobe", flush=True)
    print(f"GEOM {w0}x{h0} -> {tW}x{tH} fps={fps} total={total}", flush=True)

    pipe = build_pipe_int8()

    cache = {}
    def get_frame(i):
        if i in cache:
            return cache.pop(i)
        img = Image.fromarray(rdr.get_data(i)).convert("RGB")
        up = img.resize((sW, sH), Image.BICUBIC)
        l, t = (sW - tW) // 2, (sH - tH) // 2
        return pil_to_cpu(up.crop((l, t, l + tW, t + tH)))

    nseg = (total + A - 1) // A
    for seg in range(SEG_LO, min(SEG_HI, nseg)):
        # box's own first segment has no head-overlap to drop IF it is segment 0
        own_first = (seg == 0)
        start = seg * A
        rs = max(0, start - OV)
        re = min(total, start + A)
        raw = re - rs
        frames = [get_frame(i) for i in range(rs, re)]
        raw = len(frames)
        if raw < A + OV:
            frames += [frames[-1].clone()] * max(0, A + OV - raw)
            raw = len(frames)
        F = ((raw + 4 - 1) // 8) * 8 + 1
        while len(frames) < F:
            frames.append(frames[-1].clone())
        frames = frames[:F]
        LQ = torch.stack(frames, 0).permute(1, 0, 2, 3).unsqueeze(0).to("cuda")
        t0 = time.time()
        video = pipe(prompt="", negative_prompt="", cfg_scale=1.0,
                     num_inference_steps=1, seed=0, LQ_video=LQ,
                     num_frames=F, height=tH, width=tW,
                     is_full_block=False, if_buffer=True,
                     topk_ratio=2.0 * 768 * 1280 / (tH * tW),
                     kv_ratio=3.0, local_range=11, color_fix=True)
        out = rearrange(video if isinstance(video, torch.Tensor) else video[0],
                        "C T H W -> T H W C")
        out = ((out.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
        if own_first:
            keep = out[:A]
        else:
            # each box's first segment builds its own cold-start ramp internally:
            # the pipeline's cold chunk consumed the OV head, so kept frames start
            # right at [start] — drop only the OV-head the joint pipe generated
            keep = out[OV:OV + A]
        if len(keep) != A:
            print(f"ALGEBRA_FAIL seg{seg} kept={len(keep)} expected={A}", flush=True)
            break
        w = imageio.get_writer(f"/root/{SEG_TAG}seg_{seg:02d}.mp4", fps=fps, quality=6)
        for f in keep:
            w.append_data(f)
        w.close()
        print(f"SEG{seg} rt={time.time()-t0:.0f}s kept={len(keep)}", flush=True)
    rdr.close()
    print("ALL_SEGMENTS_DONE", flush=True)

    # concat: only if this box rendered the WHOLE film (SEG_LO=0 covers all segs)
    if SEG_LO == 0 and SEG_HI >= nseg:
        segs = sorted([p for p in os.listdir("/root") if p.startswith("seg_") and p.endswith(".mp4")])
        with open("/root/concat.txt", "w") as f:
            for s in segs:
                f.write(f"file '/root/{s}'\n")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                        "-i", "/root/concat.txt", "-c", "copy", OUT], check=True)
        n_frames = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v",
                                   "-show_entries", "stream=nb_frames", "-of",
                                   "csv=p=0", OUT], capture_output=True, text=True).stdout.strip()
        print(f"CONCAT {OUT} frames={n_frames} (expect {total})", flush=True)
    else:
        print(f"PARTIAL_RUN segs[{SEG_LO},{SEG_HI}) — concat happens on the collector", flush=True)

    # audio chain (CPU) on clip's track, then mux
    wav = "/root/notld_barbra_treated.wav"
    r = subprocess.run(["python3", "/root/audio_stage.py", CLIP, wav],
                       capture_output=True, text=True)
    tail = (r.stdout or "").strip().splitlines()[-3:]
    print("AUDIO:", *tail, sep=" | ", flush=True)
    if os.path.exists(wav):
        final = OUT.replace(".mp4", "_with_sound.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", OUT, "-i", wav,
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        "-shortest", final], check=True)
        print(f"FINAL_WITH_SOUND {final}", flush=True)

    # referee
    sys.path.insert(0, "/root")
    os.chdir("/root")
    from qc_gate import texture_coherence
    from eye import eye_triage
    co = texture_coherence(Path:=__import__("pathlib").Path(CLIP), __import__("pathlib").Path(OUT))
    print(f"REF coherence={round(co,4) if co else None}", flush=True)
    v = eye_triage(__import__("pathlib").Path(OUT), max_frames=3)
    print(f"REF eye={v}", flush=True)
    print("SAMPLE_DONE", flush=True)


if __name__ == "__main__":
    main()
