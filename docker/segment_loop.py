#!/usr/bin/env python3
"""Segmented full-film 4x — single process, model loaded once.
Algebra: overlap=8, advance A=29 (A%8==5 -> pipeline 8n-1 law satisfied).
Each seg: raw read A+8=37 frames [start-8, start+29); pipeline snaps 37+4pad->F=41;
valid out V=37; kept = out[8:] = 29 frames = exactly frames [start, start+29).
Total 1798 frames = 61*29 + 29 (62 segments).
"""
import os, sys, time
sys.path.insert(0, "/root")
os.chdir("/root/official_flashvsr/examples/WanVSR")
import numpy as np
from PIL import Image
import imageio
import torch
from einops import rearrange
from diffsynth import ModelManager, FlashVSRFullPipeline
from utils.utils import Causal_LQ4x_Proj

A, OV, TOTAL = 29, 8, 1798

def pil_to_tensor_cpu(img, dtype=torch.bfloat16):
    t = torch.from_numpy(np.ascontiguousarray(np.asarray(img, np.uint8))).to("cpu", dtype=torch.float32)
    t = t.permute(2,0,1) / 255.0 * 2.0 - 1.0
    return t.to(dtype)

def upscale_crop(img, scale, tW, tH):
    w0, h0 = img.size
    sW, sH = int(round(w0*scale)), int(round(h0*scale))
    up = img.resize((sW, sH), Image.BICUBIC)
    l, t = (sW-tW)//2, (sH-tH)//2
    return up.crop((l, t, l+tW, t+tH))

def main():
    inp = "/root/haunted_full.mp4"
    scale = 4.0
    mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    mm.load_models(["./FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors",
                    "./FlashVSR-v1.1/Wan2.1_VAE.pth"])
    pipe = FlashVSRFullPipeline.from_model_manager(mm, device="cuda")
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to("cuda", dtype=torch.bfloat16)
    pipe.denoising_model().LQ_proj_in.load_state_dict(torch.load("./FlashVSR-v1.1/LQ_proj_in.ckpt", map_location="cpu"), strict=True)
    pipe.denoising_model().LQ_proj_in.to("cuda")
    pipe.vae.model.encoder = None
    pipe.vae.model.conv1 = None
    pipe.to("cuda"); pipe.enable_vram_management(num_persistent_param_in_dit=None)
    pipe.init_cross_kv(); pipe.load_models_to_device(["dit","vae"])

    rdr = imageio.get_reader(inp)
    first = Image.fromarray(rdr.get_data(0)).convert("RGB")
    w0, h0 = first.size
    sW, sH = int(round(w0*scale)), int(round(h0*scale))
    tW, tH = (sW//128)*128, (sH//128)*128
    fps = int(round(rdr.get_meta_data().get("fps", 30)))
    print(f"GEOM {w0}x{h0} -> {tW}x{tH} fps={fps}", flush=True)

    # frame cache: sequential access, cache last 64 decoded raw frames
    cache = {}
    def get_frame(i):
        if i in cache: return cache.pop(i)
        return pil_to_tensor_cpu(upscale_crop(Image.fromarray(rdr.get_data(i)).convert("RGB"), scale, tW, tH))

    nseg = (TOTAL + A - 1)//A
    for seg in range(nseg):
        start = seg*A
        rs = max(0, start-OV)
        re = min(TOTAL, start+A)
        raw = re - rs
        frames = [get_frame(i) for i in range(rs, re)]
        short = raw
        if short < A+OV:
            frames += [frames[-1]]*max(0, A+OV-short)
            raw = len(frames)
        F2 = ((raw+4-1)//8)*8+1   # LQ length = raw + 4 pad, snapped to 8n-1
        while len(frames) < F2: frames.append(frames[-1].clone())
        frames = frames[:F2]
        LQ = torch.stack(frames, 0).permute(1,0,2,3).unsqueeze(0).to("cuda")
        t0 = time.time()
        video = pipe(prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=0,
                     LQ_video=LQ, num_frames=F2, height=tH, width=tW, is_full_block=False, if_buffer=True,
                     topk_ratio=2.0*768*1280/(tH*tW), kv_ratio=3.0, local_range=11, color_fix=True)
        out = rearrange(video if isinstance(video, torch.Tensor) else video[0], "C T H W -> T H W C")
        out = ((out.float()+1)*127.5).clip(0,255).cpu().numpy().astype(np.uint8)
        keep_off = 8 if seg > 0 else 0  # first seg has no head to drop
        # kept span must cover [start, start+A): out index of frame[start] = 8 (when seg>0)
        if seg == 0:
            # rs=0 == start, so frame[start]==out[0]; but pipeline trims 4 tail -> out len V=A+OV=37
            keep = out[:A]
        else:
            keep = out[OV:OV+A]
        n = len(keep)
        if n != A:
            print(f"ALGEBRA_FAIL seg{seg} kept={n} expected={A}", flush=True)
            break
        w = imageio.get_writer(f"/root/seg_{seg:02d}.mp4", fps=fps, quality=6)
        for f in keep: w.append_data(f)
        w.close()
        mem = torch.cuda.memory_allocated()/2**30
        print(f"SEG{seg} rt={time.time()-t0:.0f}s kept={n} gpualloc={mem:.1f}GB", flush=True)
    rdr.close()
    print("ALL_SEGMENTS_DONE", flush=True)

if __name__ == "__main__":
    main()
