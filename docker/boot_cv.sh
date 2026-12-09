#!/usr/bin/env bash
# CineVault one-line boot: run this on ANY fresh Vast box (after setup_box.sh
# has once cached weights to /workspace, or as the full from-zero path).
#
# Fast path (weights already in /workspace/.hf_home — the common case):
#   bash <(curl -s RAW_URL/boot_cv.sh) --fast
# Full path (brand new volume):
#   HF_TOKEN=hf_xxx bash boot_cv.sh
set -uo pipefail

FAST="${1:-}"

echo "== [1/3] system deps =="
apt-get update -qq; apt-get install -y -qq yasm nasm meson ninja-build ffmpeg git python3.12-dev 2>&1 | tail -1

echo "== [2/3] pins + deps (the debugging tax, pre-paid) =="
pip3 install -q 'torchao==0.13.0' 'transformers==4.44.2' pydantic pyyaml sentencepiece accelerate ftfy einops imageio imageio-ffmpeg modelscope huggingface_hub 2>&1 | tail -1

echo "== [3/3] official repo + shim + weights link =="
cd /root
[ -d official_flashvsr ] || git -c http.version=HTTP/1.1 clone --depth 1 -q https://github.com/OpenImagingLab/FlashVSR.git official_flashvsr
SNAP=$(ls -d /workspace/.hf_home/hub/models--JunhaoZhuang--FlashVSR-v1.1/snapshots/*/ 2>/dev/null | head -1)
if [ -z "$SNAP" ]; then
  echo "no cached weights — downloading (needs HF_TOKEN)"
  [ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN required"; exit 1; }
  export HF_TOKEN
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('JunhaoZhuang/FlashVSR-v1.1')"
  SNAP=$(ls -d /workspace/.hf_home/hub/models--JunhaoZhuang--FlashVSR-v1.1/snapshots/*/ | head -1)
fi
ln -sfn "$SNAP" /root/official_flashvsr/examples/WanVSR/FlashVSR-v1.1
printf 'import sys\nsys.path.insert(0, "/root/flashdreams/integrations_v2/flashvsr/impl/transformer")\nfrom triton_sparse_attn import block_sparse_attn_func\n' > /root/official_flashvsr/block_sparse_attn.py

if [ "$FAST" != "--fast" ]; then
  echo "== flashdreams runner + patches (skip with --fast if image already has them) =="
  [ -d /root/flashdreams ] || git clone -q https://github.com/NVIDIA/flashdreams.git /root/flashdreams
  cd /root/flashdreams && uv sync --package flashdreams-flashvsr --inexact 2>&1 | tail -1
  uv pip install --python .venv/bin/python "torch==2.6.0" torchvision --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -1
  python3 - <<'PYEOF'
from pathlib import Path
p = Path("/root/flashdreams/integrations_v2/flashvsr/config.py")
s = p.read_text(); s = s.replace("use_cuda_graph=True", "use_cuda_graph=False"); p.write_text(s)
p2 = Path("/root/flashdreams/integrations_v2/flashvsr/impl/postprocess.py")
s2 = p2.read_text()
s2 = s2.replace('    scale: Literal[2, 4] = 2\n',
 '    scale: Literal[2, 4] = __import__("os").environ.get("CV_SCALE", "2") == "4" and 4 or 2\n')
p2.write_text(s2)
print("patches applied")
PYEOF
else
  echo "== --fast: assuming flashdreams+patches already present =="
fi

touch /root/CV_ENV_READY
echo "CV_ENV_READY — box usable"
