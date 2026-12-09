#!/usr/bin/env python3
"""Bake-off: bf16 vs int8-weight-only FlashVSR v1.1 on the SAME box, same clip.

Arm A (bf16): stock pipeline (proven tonight).
Arm B (int8): torchao Int8WeightOnlyConfig on DiT linear layers ONLY
              (community-recipe: transformer linears quantized; LQ_proj_in,
              TCDecoder/VAE stay full precision).

Same clip, same referee (texture_coherence + eye + frame gate), measured:
VRAM peak, wall time, coherence, eye verdict. Verdict = referee table.

Env: CV_PROBE_FRAMES limits frames for both arms (default 48).
"""
import os as _os
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root")
sys.path.insert(0, "/root/official_flashvsr")
os.chdir("/root/official_flashvsr/examples/WanVSR")

import numpy as np
import torch
import imageio
from einops import rearrange
from PIL import Image

A_FRAMES = int(_os.environ.get("CV_PROBE_FRAMES", "32"))
SCALE = float(_os.environ.get("CV_SCALE_GEO", "2.0"))


def build_pipeline(quantize_int8: bool):
    from diffsynth import ModelManager, FlashVSRFullPipeline
    from utils.utils import Causal_LQ4x_Proj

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

    if quantize_int8:
        # torchao: quantize ONLY the DiT's nn.Linear layers (weight-only int8),
        # excluding LQ_proj_in (community recipe: projector + decoder stay fp)
        from torchao.quantization import quantize_, Int8WeightOnlyConfig
        from torch.nn import Linear
        dit = pipe.denoising_model()
        def _is_dit_linear(mod, name):
            return type(mod) is Linear and "LQ_proj_in" not in name
        quantize_(dit, Int8WeightOnlyConfig(), filter_fn=_is_dit_linear)
        print("INT8: quantized DiT linears (LQ_proj_in excluded)", flush=True)

    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    pipe.init_cross_kv()
    pipe.load_models_to_device(["dit", "vae"])
    return pipe


def load_frames(clip: Path, n: int, scale: float):
    """First n frames of clip, upscaled to 128-multiple target, CPU bf16."""
    from utils.utils import Causal_LQ4x_Proj  # noqa: F401 (side import check)
    rdr = imageio.get_reader(clip)
    first = Image.fromarray(rdr.get_data(0)).convert("RGB")
    w0, h0 = first.size
    sW, sH = int(round(w0 * scale)), int(round(h0 * scale))
    tW, tH = (sW // 128) * 128, (sH // 128) * 128
    frames = []
    for i in range(n):
        img = Image.fromarray(rdr.get_data(i)).convert("RGB")
        up = img.resize((sW, sH), Image.BICUBIC)
        l, t = (sW - tW) // 2, (sH - tH) // 2
        up = up.crop((l, t, l + tW, t + tH))
        arr = torch.from_numpy(np.ascontiguousarray(np.asarray(up, np.uint8)))
        arr = arr.to(torch.float32).permute(2, 0, 1) / 255.0 * 2.0 - 1.0
        frames.append(arr.to(torch.bfloat16))
    rdr.close()
    # pad to 8n-1 window per pipeline law
    raw = len(frames)
    frames += [frames[-1]] * 4
    F = ((raw + 4 - 1) // 8) * 8 + 1
    while len(frames) < F:
        frames.append(frames[-1].clone())
    frames = frames[:F]
    return torch.stack(frames, 0).permute(1, 0, 2, 3).unsqueeze(0).to("cuda"), tH, tW


def run_arm(tag: str, quantize: bool, clip: Path):
    import subprocess
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pipe = build_pipeline(quantize)
    load_s = time.time() - t0
    LQ, tH, tW = load_frames(clip, A_FRAMES, SCALE)
    F = LQ.shape[2]

    t1 = time.time()
    video = pipe(
        prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=0,
        LQ_video=LQ, num_frames=F, height=tH, width=tW, is_full_block=False,
        if_buffer=True, topk_ratio=2.0 * 768 * 1280 / (tH * tW),
        kv_ratio=3.0, local_range=11, color_fix=True)
    infer_s = time.time() - t1
    peak_gb = torch.cuda.max_memory_allocated() / 2**30

    out = rearrange(video if isinstance(video, torch.Tensor) else video[0],
                    "C T H W -> T H W C")
    out = ((out.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
    outdir = Path(f"/root/bakeoff/{tag}")
    outdir.mkdir(parents=True, exist_ok=True)
    frames = []
    hwriter = imageio.get_writer(f"/root/bakeoff/{tag}.mp4", fps=30, quality=6)
    for i, f in enumerate(out):
        frame_path = outdir / f"f{i:04d}.png"
        Image.fromarray(f).save(frame_path)
        hwriter.append_data(f)
    hwriter.close()

    print(f"ARM {tag}: load={load_s:.0f}s infer={infer_s:.0f}s peak={peak_gb:.1f}GB "
          f"frames_out={len(out)}", flush=True)
    del pipe
    torch.cuda.empty_cache()
    return {"tag": tag, "load_s": load_s, "infer_s": infer_s,
            "peak_gb": peak_gb, "frames_out": len(out)}


def referee(tag: str, src_clip: Path):
    import sys
    sys.path.insert(0, "/root")
    import os
    os.chdir("/root")
    from qc_gate import texture_coherence
    from eye import eye_triage
    out = Path(f"/root/bakeoff/{tag}.mp4")
    co = texture_coherence(src_clip, out)
    v = eye_triage(out, max_frames=3)
    print(f"REF {tag}: coherence={round(co,4) if co else None} eye={v}", flush=True)
    return co, v


if __name__ == "__main__":
    clip = Path("/root/notld_probe.mp4")
    import shutil, subprocess
    # pick first CV_PROBE_FRAMES*{fps}/... actually: cut probe from the 52s clip
    if not clip.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "/root/notld_barbra_52s.mp4",
                        "-t", "16", "-c:v", "libx264", "-crf", "16",
                        "-c:a", "aac", str(clip)], check=True)
    res_a = run_arm("bf16", False, clip)
    time.sleep(5)
    res_b = run_arm("int8", True, clip)
    print("=== REFEREE ===", flush=True)
    co_a, eye_a = referee("bf16", clip)
    co_b, eye_b = referee("int8", clip)
    print("=== TABLE ===", flush=True)
    for r in (res_a, res_b):
        co = co_a if r["tag"] == "bf16" else co_b
        eye = eye_a if r["tag"] == "bf16" else eye_b
        print(f"{r['tag']}: infer={r['infer_s']:.0f}s peak={r['peak_gb']:.1f}GB "
              f"coherence={round(co,4) if co else None} eye={eye}", flush=True)
    print("BAKEOFF_DONE", flush=True)
