"""Tier C free-eye triage: a cheap vision model judges DISPUTED chunks only.

Pattern proven in strokeyard agent_v3 (referee): strict JSON verdict,
no free-text parsing, keys enforced. Math gates stay primary — the eye
only breaks ties on borderline failures and catches what numbers can't
(melted faces, invented teeth, plastic skin).

Never called on healthy chunks; a 90-min film should invoke it ~5-15 times.
Key handling: strokeyard rule — OPENROUTER_API_KEY in .env only, never code.
"""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

MODEL = "qwen/qwen2.5-vl-72b-instruct:free"
NVIDIA_EYE_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

EYE_PROMPT = """You are a strict film-restoration QC referee. Compare these frames
from an AI-upscaled movie scene. Look for: melted or distorted faces, invented
teeth/eyes, plastic skin, ghosting/double edges, smeared background text,
flicker artifacts between frames.

Reply with EXACTLY this JSON and nothing else:
{"verdict": "pass" | "fail", "issues": ["<one short phrase per issue>"], "severity": "none"|"low"|"high"}"""


def _load_key(provider: str = "nvidia") -> Optional[str]:
    """Env first, then .env-file lookup. NVIDIA key preferred, OpenRouter fallback."""
    env_names = {"nvidia": "NVIDIA_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
    k = os.environ.get(env_names[provider])
    if k:
        return k
    for envf in (Path(".env"), Path.cwd() / ".env",
                 Path("C:/Users/edogu/cinevault-restore/.env"),
                 Path("C:/Users/edogu/strokeyard/.env")):
        if envf.exists():
            for line in envf.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith(env_names[provider] + "="):
                    v = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if v:
                        return v
    return None


def _extract_frames(media: Path, n: int = 4, workdir: Optional[Path] = None) -> List[bytes]:
    """Grab n evenly-spaced frames as JPEG bytes via ffmpeg."""
    try:
        from .sandbox import run_ffprobe, run_ffmpeg
    except ImportError:  # standalone (box): package context absent
        from sandbox import run_ffprobe, run_ffmpeg
    probe = run_ffprobe(media)
    dur = float(probe.get("format", {}).get("duration") or 0)
    if dur <= 0:
        return []
    workdir = workdir or media.parent
    shots = [dur * (i + 0.5) / n for i in range(n)]
    out: List[bytes] = []
    for i, t in enumerate(shots):
        frame = workdir / f"_eye_{i:02d}.jpg"
        run_ffmpeg(["-ss", f"{t:.2f}", "-i", str(media),
                    "-frames:v", "1", "-q:v", "5", str(frame)])
        out.append(frame.read_bytes())
        frame.unlink(missing_ok=True)
    return out


def eye_triage(restored_chunk: Path, max_frames: int = 4) -> Optional[Dict[str, Any]]:
    """Ask the eye about a chunk. NVIDIA NIM (developer program) first,
    OpenRouter fallback. Returns parsed verdict dict, or None when
    unavailable (no key, no network, rate-limited).
    Callers MUST treat None as 'no opinion' — math gates stay primary."""
    try:
        frames = _extract_frames(restored_chunk, n=max_frames)
    except Exception:
        return None
    if not frames:
        return None

    content: List[Dict[str, Any]] = [{"type": "text", "text": EYE_PROMPT}]
    for fb in frames:
        b64 = base64.b64encode(fb).decode()
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    body = {
        "max_tokens": 2000,  # super-vl lesson: big thinking models need room
        "messages": [{"role": "user", "content": content}],
    }

    # provider 1: NVIDIA NIM integrate endpoint (developer key)
    nkey = _load_key("nvidia")
    if nkey:
        payload = dict(body, model=NVIDIA_EYE_MODEL)
        req = urllib.request.Request(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {nkey}",
                     "Content-Type": "application/json",
                     "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.load(r)
            text = data["choices"][0]["message"]["content"]
            return _parse_verdict(text)
        except Exception:
            pass  # fall through to OpenRouter

    # provider 2: OpenRouter free tier
    okey = _load_key("openrouter")
    if okey:
        payload = dict(body, model=MODEL)
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {okey}",
                     "Content-Type": "application/json",
                     "HTTP-Referer": "https://github.com/cinevault-restore",
                     "X-Title": "CineVault-Restore QC"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            text = data["choices"][0]["message"]["content"]
            return _parse_verdict(text)
        except Exception:
            return None
    return None


def _parse_verdict(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        verdict = json.loads(m.group(0))
        if verdict.get("verdict") not in ("pass", "fail"):
            return None
        return verdict
    except json.JSONDecodeError:
        return None
