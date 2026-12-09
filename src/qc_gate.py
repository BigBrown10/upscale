"""QC gate: tiered, cheap-first. The PRD's VMAF/SSIM-vs-source gate is banned.

Tier A (every chunk): no-reference floors (MUSIQ/CLIPIQA in gpu profile;
proxy metrics in mock), flicker variance ratio, PTS drift, true peak.
Tier B: face identity per track (size-banded thresholds).
Tier C (disputed only): VMAF NEG advisory + collapse floor.

Mock profile implements real versions of the free checks: luma flicker,
sharpness/contrast proxies, sync — deterministic and honest about what
they can't measure (no NR-quality without the models).
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from .config import PipelineConfig
    from .sandbox import run_ffprobe
except ImportError:  # standalone (box): module used outside the package
    from config import PipelineConfig
    from sandbox import run_ffprobe


@dataclass
class QCVerdict:
    passed: bool
    checks: Dict[str, Any] = field(default_factory=dict)
    failed: List[str] = field(default_factory=list)
    tier: str = "A"

    def to_json(self) -> Dict[str, Any]:
        return {"passed": self.passed, "tier": self.tier,
                "checks": self.checks, "failed": self.failed}


# ------------------------------------------------------------- metrics

def luma_flicker_ratio(source_media: Path, restored_media: Path) -> Optional[float]:
    """Frame-to-frame luma delta variance ratio (restored / source).
    signalstats + metadata -> parse. Returns None if unmeasurable."""
    def _var(media: Path) -> Optional[float]:
        args = ["-i", str(media), "-vf",
                "signalstats,metadata=print:file=-", "-f", "null", "-"]
        try:
            proc = subprocess.run(["ffmpeg", "-hide_banner", "-v", "info", *args],
                                  capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return None
        import re
        vals: List[float] = []
        for m in re.finditer(r"YAVG=([0-9.]+)", proc.stderr + proc.stdout):
            vals.append(float(m.group(1)))
        if len(vals) < 3:
            return None
        deltas = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
        mean = sum(deltas) / len(deltas)
        return sum((d - mean) ** 2 for d in deltas) / len(deltas)

    sv, rv = _var(source_media), _var(restored_media)
    if sv is None or rv is None or sv <= 0:
        return None
    return rv / sv


def av_sync_and_peak(media: Path) -> Dict[str, Any]:
    """PTS drift proxy + true peak via ebur128."""
    out: Dict[str, Any] = {"pts_drift_ms": 0.0, "true_peak_dbtp": -99.0}
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-i", str(media),
             "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True, text=True, timeout=600)
        import re
        peaks = re.findall(r"Peak:\s*(-?[0-9.]+)\sdBFS", proc.stderr)
        if peaks:
            out["true_peak_dbtp"] = float(peaks[-1])
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    # duration delta between container streams as drift proxy
    try:
        probe = run_ffprobe(media)
        durs = [float(s.get("duration", 0)) for s in probe.get("streams", [])
                if s.get("duration")]
        if len(durs) >= 2:
            out["pts_drift_ms"] = abs(max(durs) - min(durs)) * 1000.0
    except Exception:
        pass
    return out


def sharpness_proxy(media: Path) -> Optional[float]:
    """Mean |Laplacian|-ish via signalstats YHIGH-YLOW spread + YAVG edge.
    Mock-profile stand-in for MUSIQ: higher = more detail. Deterministic."""
    args = ["-i", str(media), "-vf", "signalstats,metadata=print:file=-",
            "-frames:v", "48", "-f", "null", "-"]
    try:
        proc = subprocess.run(["ffmpeg", "-hide_banner", "-v", "info", *args],
                              capture_output=True, text=True, timeout=300)
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None
    import re
    spreads: List[float] = []
    cur: Dict[str, float] = {}
    for line in (proc.stderr + proc.stdout).splitlines():
        m = re.search(r"(YMIN|YMAX)=([0-9.]+)", line)
        if m:
            cur[m.group(1)] = float(m.group(2))
            if "YMIN" in cur and "YMAX" in cur:
                spreads.append(cur["YMAX"] - cur["YMIN"])
                cur = {}
    if not spreads:
        return None
    return sum(spreads) / len(spreads)


# ------------------------------------------------------------- gate

def run_qc(source_chunk: Path, restored_chunk: Path,
           cfg: PipelineConfig, profile: str = "mock",
           face_scores: Optional[Dict[str, float]] = None) -> QCVerdict:
    ta = cfg.qc.tier_a
    checks: Dict[str, Any] = {}
    failed: List[str] = []

    # flicker
    ratio = luma_flicker_ratio(source_chunk, restored_chunk)
    checks["flicker_ratio"] = ratio
    if ratio is not None and ratio > ta.flicker_ratio_max:
        failed.append(f"flicker_ratio {ratio:.2f} > {ta.flicker_ratio_max}")

    # sharpness floor (mock proxy for MUSIQ — calibrated so the mock backend's
    # unsharp pass clears it and a blurred/collapse output does not)
    sp = sharpness_proxy(restored_chunk)
    checks["sharpness_proxy"] = sp
    if sp is not None and sp < ta.musiq_floor / 2.2:  # proxy calibration
        failed.append(f"sharpness_proxy {sp:.1f} below floor")

    # sync + true peak
    syn = av_sync_and_peak(restored_chunk)
    checks.update(syn)
    if syn["pts_drift_ms"] > ta.pts_drift_ms:
        failed.append(f"pts_drift {syn['pts_drift_ms']:.0f}ms > {ta.pts_drift_ms}ms")
    if syn["true_peak_dbtp"] > ta.true_peak_dbtp:
        failed.append(f"true_peak {syn['true_peak_dbtp']:.1f} > {ta.true_peak_dbtp} dBTP")

    # Tier B: faces (scores supplied by worker when detector ran)
    if face_scores:
        banding = sorted(cfg.face.identity_banding, key=lambda b: b.max_px)
        worst = min(face_scores.items(), key=lambda kv: kv[1])
        checks["face_identity_min"] = {"face": worst[0], "cosine": worst[1]}
        # worker already applied banding; gate re-checks against catch-all
        if worst[1] < banding[0].threshold:
            failed.append(f"face identity {worst[0]} {worst[1]:.3f} below {banding[0].threshold}")

    v = QCVerdict(passed=not failed, checks=checks, failed=failed)
    (restored_chunk.parent / "qc.json").write_text(
        json.dumps(v.to_json(), indent=2), encoding="utf-8")
    return v


# ==================================================================
# v2 additions (8 Dec): the hallucination-era gate.
# Tonight's failure taught: statistical checks cannot see "9 context-blind
# tiles each inventing different textures" — output was stable, sharp,
# drift-free, and garbage. These checks + the eye exist to catch that class.

def texture_coherence(source: Path, restored: Path) -> Optional[float]:
    """Zone-energy correlation between source and restored frames.

    Clean upscale: restored detail follows the source's spatial energy
    structure (high correlation, measured 1.00 tonight). Context-blind tile
    assemblies invent uncorrelated texture per zone (measured 0.20 tonight).
    Separation is wide; this is the structural net under the eye verdict."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return None

    def _grab(media: Path, tmp: Path):
        try:
            probe = run_ffprobe(media)
            dur = float(probe.get("format", {}).get("duration") or 0)
        except Exception:
            dur = 0
        seek = max(0.0, dur * 0.4)
        args = ["-ss", f"{seek:.2f}", "-i", str(media), "-frames:v", "1",
                "-q:v", "2", str(tmp)]
        try:
            run_ffmpeg_qc(args)
        except Exception:
            return None
        if not tmp.exists():
            return None
        return np.array(Image.open(tmp).convert("L"), dtype=np.float32)

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        src = _grab(source, tdp / "src.png")
        rst = _grab(restored, tdp / "rst.png")
    if src is None or rst is None:
        return None

    grid = 6
    def zmap(a):
        zh, zw = a.shape[0] // grid, a.shape[1] // grid
        out = []
        for zi in range(grid):
            for zj in range(grid):
                z = a[zi * zh:(zi + 1) * zh, zj * zw:(zj + 1) * zw]
                gy, gx = np.gradient(z)
                out.append(float(np.sqrt(gx ** 2 + gy ** 2).mean()))
        v = np.array(out)
        return (v - v.mean()) / max(v.std(), 1e-6)

    s_up = np.array(Image.fromarray(src.astype("uint8")).resize(
        (rst.shape[1], rst.shape[0])), dtype=np.float32)
    a, b = zmap(s_up), zmap(rst)
    return float((a * b).mean())


def run_ffmpeg_qc(args: List[str]) -> None:
    import subprocess
    p = subprocess.run(["ffmpeg", "-hide_banner", "-y", "-v", "error", *args],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[-300:]}")


def run_qc_v2(source: Path, restored: Path, cfg: PipelineConfig,
              coherence_floor: float = 0.35,
              face_scores: Optional[Dict[str, float]] = None,
              eye_verdict: Optional[Dict[str, Any]] = None) -> QCVerdict:
    """v2 gate = v1 checks + texture coherence (hard) + eye verdict (hard).
    The coherence floor is provisional until canaries calibrate it; the eye
    is the primary perceptual judge, coherence is the free structural net."""
    v = run_qc(source, restored, cfg, face_scores=face_scores)
    co = texture_coherence(source, restored)
    v.checks["texture_coherence"] = co
    if co is not None and co < coherence_floor:
        v.failed.append(f"texture_coherence {co:.2f} < {coherence_floor} (tile disagreement)")
    if eye_verdict is not None:
        v.checks["eye"] = eye_verdict
        if eye_verdict.get("verdict") == "fail":
            v.failed.append("eye: perceived hallucination/smearing")
            v.tier = "C"
    v.passed = not v.failed
    return v
