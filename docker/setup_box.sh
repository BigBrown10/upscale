#!/usr/bin/env bash
# CineVault box setup — THE image alternative (proven recipe, one paste).
# Produces the same env that produced the approved 2x film. Run as root on a
# fresh Vast 4090/L40S/A6000 (24GB+). Takes ~15 min unattended.
#
#   bash setup_box.sh
#
# After it: weights at /workspace/.hf_home, worker at /root/gpu_worker_v3.py.
# Upload the film, run:  python3 /root/gpu_worker_v3.py film.mp4 --output out.mp4 --scale 2|4
set -euo pipefail

export HF_TOKEN="${HF_TOKEN:?HF_TOKEN required}"
export DEBIAN_FRONTEND=noninteractive

echo "== [1/6] system deps =="
apt-get update -qq
apt-get install -y -qq yasm nasm meson ninja-build ffmpeg git python3.12-dev 2>&1 | tail -1

echo "== [2/6] torch cu124 (pinned 2.6.0 — sparse kernels verified on this) =="
pip3 install -q --index-url https://download.pytorch.org/whl/cu124 torch torchvision
echo TORCH_OK

echo "== [3/6] flashdreams runner =="
[ -d /root/flashdreams ] || git clone -q https://github.com/NVIDIA/flashdreams.git /root/flashdreams
cd /root/flashdreams
uv sync --package flashdreams-flashvsr --inexact
uv pip install --python .venv/bin/python "torch==2.6.0" torchvision \
  --index-url https://download.pytorch.org/whl/cu124
echo PIN_OK

echo "== [4/6] MANDATORY patches (crash + silent-scale fixes, 7-8 Dec) =="
python3 - <<'PYEOF'
from pathlib import Path
p = Path("/root/flashdreams/integrations_v2/flashvsr/config.py")
s = p.read_text()
s = s.replace("use_cuda_graph=True", "use_cuda_graph=False")
p.write_text(s)
print("cuda graphs off:", s.count("use_cuda_graph=False"))

p2 = Path("/root/flashdreams/integrations_v2/flashvsr/impl/postprocess.py")
s2 = p2.read_text()
s2 = s2.replace(
    "    scale: Literal[2, 4] = 2\n",
    '    scale: Literal[2, 4] = __import__("os").environ.get("CV_SCALE", "2") == "4" and 4 or 2\n')
p2.write_text(s2)
print("CV_SCALE override:", "CV_SCALE" in s2)
PYEOF

echo "== [5/6] weights (6.5GB, ~10 min at 12MB/s) =="
pip3 install -q huggingface_hub
python3 -c "
from huggingface_hub import snapshot_download
p = snapshot_download('JunhaoZhuang/FlashVSR-v1.1')
print('WEIGHTS_AT', p)
"

echo "== [6/6] env marker =="
touch /root/CV_ENV_READY
echo "ENV_DONE — worker ready. Drop gpu_worker_v3.py in /root and go."
