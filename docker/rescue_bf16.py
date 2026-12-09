#!/usr/bin/env python3
"""bf16 rescue: re-run damaged segments 0-24 on full precision, splice with
int8's clean tail (segment 25+), referee the joined file."""
import os as _os
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import os, sys, time, subprocess
sys.path.insert(0, "/root")
sys.path.insert(0, "/root/official_flashvsr")
os.chdir("/root/official_flashvsr/examples/WanVSR")

import numpy as np
import torch
import imageio
from einops import rearrange
from PIL import Image
from torch.nn import Linear

from diffsynth import ModelManager, FlashVSRFullPipeline
from utils.utils import Causal_LQ4x_Proj

SCALE = 2.0
CLIP = "/root/notld_barbra_52s.mp4"
A, OV = 29, 8
SEG_LO, SEG_HI = 0, 25          # re-run segs [0,25) == frames [0, 725)
OUT = "/root/notld_bf16_rescue.mp4"


def build_pipe_bf16():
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
    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    pipe.init_cross_kv()
    pipe.load_models_to_device(["dit", "vae"])
    return pipe


def main():
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                         "-count_packets", "-show_entries", "stream=nb_read_packets",
                         "-of", "csv=p=0", CLIP], capture_output=True, text=True)
    total = int(pr.stdout.strip())
    rdr = imageio.get_reader(CLIP)
    first = Image.fromarray(rdr.get_data(0)).convert("RGB")
    w0, h0 = first.size
    sW, sH = int(round(w0 * SCALE)), int(round(h0 * SCALE))
    tW, tH = (sW // 128) * 128, (sH // 128) * 128
    fps = int(round(rdr.get_meta_data().get("fps") or 30))
    print(f"RESCUE total={total} geom={tW}x{tH} fps={fps} segs[{SEG_LO},{SEG_HI})", flush=True)

    pipe = build_pipe_bf16()

    def get_frame(i):
        img = Image.fromarray(rdr.get_data(i)).convert("RGB")
        up = img.resize((sW, sH), Image.BICUBIC)
        l, t = (sW - tW) // 2, (sH - tH) // 2
        arr = torch.from_numpy(np.ascontiguousarray(np.asarray(up, np.uint8)))
        arr = arr.to(torch.float32).permute(2, 0, 1) / 255.0 * 2.0 - 1.0
        return arr.to(torch.bfloat16)

    for seg in range(SEG_LO, SEG_HI):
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
        if seg == 0:
            keep = out[:A]
        else:
            keep = out[OV:OV + A]
        if len(keep) != A:
            print(f"ALGEBRA_FAIL seg{seg}", flush=True)
            break
        w = imageio.get_writer(f"/root/rsc_{seg:02d}.mp4", fps=fps, quality=6)
        for f in keep:
            w.append_data(f)
        w.close()
        print(f"RSC{seg} rt={time.time()-t0:.0f}s kept={len(keep)}", flush=True)
    rdr.close()
    print("RESCUE_SEGS_DONE", flush=True)

    # splice: rescue segs [0,25) + int8 segs [25,+)
    segs = []
    for i in range(43):
        if i < SEG_HI:
            p = f"/root/rsc_{i:02d}.mp4"
        else:
            p = f"/root/seg_{i:02d}.mp4"
        if os.path.exists(p):
            segs.append(p)
    with open("/root/rescue_concat.txt", "w") as f:
        for p in segs:
            f.write(f"file '{p}'\n")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                    "-i", "/root/rescue_concat.txt", "-c", "copy", OUT], check=True)
    nf = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v",
                         "-show_entries", "stream=nb_frames", "-of", "csv=p=0", OUT],
                        capture_output=True, text=True).stdout.strip()
    print(f"SPLICE {OUT} frames={nf} (expect {total})", flush=True)

    # mux with treated audio, referee
    final = "/root/notld_final_mix.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", OUT,
                    "-i", "/root/notld_barbra_treated.wav",
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", final], check=True)
    print(f"FINAL {final}", flush=True)

    sys.path.insert(0, "/root")
    os.chdir("/root")
    from qc_gate import texture_coherence
    from eye import eye_triage
    import pathlib
    co = texture_coherence(pathlib.Path(CLIP), pathlib.Path(final))
    print(f"REF coherence={round(co,4) if co else None}", flush=True)
    v = eye_triage(pathlib.Path(final), max_frames=3)
    print(f"REF eye={v}", flush=True)
    print("RESCUE_DONE", flush=True)


if __name__ == "__main__":
    main()
