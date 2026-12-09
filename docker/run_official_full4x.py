#!/usr/bin/env python3
"""Official FlashVSR v1.1 FULL pipeline, community recipe.
scale=4, tiled VAE decode (default), color_fix adain.
LQ stays CUDA-resident (pipeline contract); use CV_MAXFRAMES for probes.
This is the box-side rewrite of what gpu_worker_v3.py should call.
"""
import os, sys, time
os.chdir('/root/official_flashvsr/examples/WanVSR')
import numpy as np
from PIL import Image
import imageio
import torch
from einops import rearrange

from diffsynth import ModelManager, FlashVSRFullPipeline
from utils.utils import Causal_LQ4x_Proj


def pil_to_tensor_cpu(img, dtype=torch.bfloat16):
    t = torch.from_numpy(np.asarray(img, np.uint8)).to(device='cpu', dtype=torch.float32)
    t = t.permute(2, 0, 1) / 255.0 * 2.0 - 1.0
    return t.to(dtype)


def upscale_then_center_crop(img, scale, tW, tH):
    w0, h0 = img.size
    sW, sH = int(round(w0 * scale)), int(round(h0 * scale))
    up = img.resize((sW, sH), Image.BICUBIC)
    left = (sW - tW) // 2
    top = (sH - tH) // 2
    return up.crop((left, top, left + tW, top + tH))


def main():
    input_path, output_path = sys.argv[1], sys.argv[2]
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
    seed, sparse_ratio = 0, 2.0

    print('loading models (cpu manager, cuda pipeline)', flush=True)
    mm = ModelManager(torch_dtype=torch.bfloat16, device='cpu')
    mm.load_models([
        './FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors',
        './FlashVSR-v1.1/Wan2.1_VAE.pth',
    ])
    pipe = FlashVSRFullPipeline.from_model_manager(mm, device='cuda')
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to('cuda', dtype=torch.bfloat16)
    pipe.denoising_model().LQ_proj_in.load_state_dict(torch.load('./FlashVSR-v1.1/LQ_proj_in.ckpt', map_location='cpu'), strict=True)
    pipe.denoising_model().LQ_proj_in.to('cuda')
    # per official full script: decoder-only VAE
    pipe.vae.model.encoder = None
    pipe.vae.model.conv1 = None
    pipe.to('cuda')
    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    pipe.init_cross_kv()
    pipe.load_models_to_device(['dit', 'vae'])

    rdr = imageio.get_reader(input_path)
    meta = rdr.get_meta_data()
    fps = int(round(meta.get('fps', 30)))
    first = Image.fromarray(rdr.get_data(0)).convert('RGB')
    w0, h0 = first.size
    sW, sH = int(round(w0 * scale)), int(round(h0 * scale))
    tW, tH = (sW // 128) * 128, (sH // 128) * 128
    print(f'input {w0}x{h0} -> target {tW}x{tH} (printed HxW next line)', flush=True)
    print(f'target HxW: {tH}x{tW} scale={scale}', flush=True)

    limit = int(os.environ.get('CV_MAXFRAMES', '0'))
    frames = []
    total_seen = 0
    for fr in rdr:
        if limit and total_seen >= limit:
            break
        img = Image.fromarray(fr).convert('RGB')
        frames.append(pil_to_tensor_cpu(upscale_then_center_crop(img, scale, tW, tH)))
        total_seen += 1
    rdr.close()
    frames += [frames[-1]] * 4
    # 8n-3 rule per FlashVSR: F must be 1 mod 8, minus pad handling
    F = ((len(frames) - 1) // 8) * 8 + 1
    F = min(F, len(frames))
    frames = frames[:F]
    print(f'run frames F={F} (raw {total_seen})', flush=True)
    LQ = torch.stack(frames, 0).permute(1, 0, 2, 3).unsqueeze(0)
    LQ = LQ.to('cuda')  # pipeline device contract
    print(f'LQ {tuple(LQ.shape)} {LQ.dtype} on {LQ.device}', flush=True)

    t0 = time.time()
    video = pipe(
        prompt='', negative_prompt='', cfg_scale=1.0, num_inference_steps=1, seed=seed,
        LQ_video=LQ, num_frames=F, height=tH, width=tW, is_full_block=False, if_buffer=True,
        topk_ratio=sparse_ratio * 768 * 1280 / (tH * tW), kv_ratio=3.0, local_range=11,
        color_fix=True,
    )
    print(f'PIPELINE_DONE in {time.time() - t0:.0f}s', flush=True)
    video = video if isinstance(video, torch.Tensor) else video[0]
    frames_out = rearrange(video, 'C T H W -> T H W C')
    frames_out = ((frames_out.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
    w = imageio.get_writer(output_path, fps=fps, quality=6)
    for f in frames_out:
        w.append_data(f)
    w.close()
    print(f'RESULT {output_path} ({len(frames_out)} frames)', flush=True)


if __name__ == '__main__':
    main()
