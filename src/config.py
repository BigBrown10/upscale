"""Configuration loading with strict Pydantic validation.

pipeline.yaml is the single source of truth. Anything not expressible in the
schema fails fast at load time — the pipeline refuses to run on unvalidated
config (weights pinning, QC thresholds, GPU rules).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JobConfig(_Strict):
    rights_gate_seconds: int = Field(gt=0)
    purge_temp: bool


class IngestConfig(_Strict):
    allowed_demuxers: List[str]
    protocol_whitelist: str
    reject_vfr: bool


class NormalizeConfig(_Strict):
    intermediate_codec: str
    verify_601_to_709: bool


class CadenceConfig(_Strict):
    ivtc: str
    deinterlace_fallback: str
    deflicker: str
    degrain_before_restore: bool


class SceneSplitConfig(_Strict):
    detector: str
    threshold: float
    min_scene_len_frames: int
    temporal_overlap_frames: int


class GrainConfig(_Strict):
    degrain: bool
    regrain: str


class RestoreConfig(_Strict):
    bulk_model: str
    bulk_runner: str
    scale_pass1: int
    fallback_per_shot: str
    finish_model: str
    target_width: int
    target_height: int
    lanczos_final: bool
    tile_size: int
    tile_overlap: int
    batch_size: int
    temporal_overlap: int
    precision: Literal["bf16", "fp16"]
    backend_boot_check: str
    color_lock_vs_source: bool
    grain: GrainConfig

    @field_validator("tile_overlap")
    @classmethod
    def _overlap_at_least_20pct(cls, v: int, info) -> int:
        tile = info.data.get("tile_size")
        if tile is not None and v < tile * 0.2:
            raise ValueError(
                f"tile_overlap {v} is under 20% of tile_size {tile} — seam artifacts. "
                "Community rule: overlap >= tile/5 (512 -> 100-128)."
            )
        return v

    @field_validator("batch_size")
    @classmethod
    def _batch_4n_plus_1(cls, v: int) -> int:
        # 5/9/13/21... temporal-consistency batching rule for streaming VSR
        if v < 5 or (v - 1) % 4 != 0:
            raise ValueError(f"batch_size must be 4n+1 (5, 9, 13, 21...), got {v}")
        return v


class IdentityBand(_Strict):
    max_px: int
    threshold: float


class FaceConfig(_Strict):
    model: str
    detector: str
    det_thresh: float
    det_size: int
    min_face_px: int
    identity_threshold: float
    identity_banding: List[IdentityBand]
    match: Literal["per_track_average"]

    @field_validator("identity_banding")
    @classmethod
    def _bands_ascending(cls, v: List[IdentityBand]) -> List[IdentityBand]:
        sizes = [b.max_px for b in v]
        if sizes != sorted(sizes):
            raise ValueError("identity_banding must be ascending by max_px")
        if sizes[-1] != 9999:
            raise ValueError("identity_banding must end with a catch-all band (max_px 9999)")
        return v


class SeparationConfig(_Strict):
    model: str
    fallback_model: str


class ReplaceScoreConfig(_Strict):
    ducking: Literal["sidechaincompress"]
    duck_level_db: float


class LoudnormConfig(_Strict):
    mode: Literal["two_pass_linear"]
    streaming_lufs: float
    broadcast_lufs: float
    tp_dbtp: float
    lra_min: float
    lra_max: float
    resample_after: int


class SyncConfig(_Strict):
    drift_ms: int
    correction: str


class AudioConfig(_Strict):
    sample_rate: int
    bit_depth: int
    dehum_freqs: List[int]
    dehum_before_split: bool
    separation: SeparationConfig
    dialogue_enhance: str
    replace_score: ReplaceScoreConfig
    loudnorm: LoudnormConfig
    sync: SyncConfig


class TierAConfig(_Strict):
    musiq_floor: float
    clipiqa_floor: float
    flicker_ratio_max: float
    pts_drift_ms: int
    true_peak_dbtp: float


class TierBConfig(_Strict):
    arcface_per_track: bool


class TierCConfig(_Strict):
    vmaf_neg_advisory: float
    vmaf_regression_floor: float
    free_eye_triage: bool


class QCConfig(_Strict):
    tier_a: TierAConfig
    tier_b: TierBConfig
    tier_c: TierCConfig
    escalation: List[str]                       # ordered ladder; index = attempt-1
    max_attempts_per_chunk: int


class PinSpec(_Strict):
    hf_repo: Optional[str] = None
    revision: str  # full commit hash or sha256; "PIN_ON_FIRST_RUN" until set


class WeightsConfig(_Strict):
    pin_mode: Literal["sha256_or_hf_revision"]
    flashvsr_v1_1: PinSpec
    realesrgan_nomos8k: PinSpec
    pmrf: PinSpec
    mossformer2_se_48k: PinSpec
    bandit_dme: PinSpec

    def unpinned(self) -> List[str]:
        return [
            name for name in self.model_fields
            if name != "pin_mode" and getattr(self, name).revision == "PIN_ON_FIRST_RUN"
        ]


class ProresConfig(_Strict):
    codec: str
    profile: str
    audio: str


class WebConfig(_Strict):
    codec: str
    profile: str
    crf: int
    audio: str
    audio_bitrate: str


class DemoConfig(_Strict):
    height: int
    seconds: int
    selection: str
    labels: List[str]


class PackagerConfig(_Strict):
    prores: ProresConfig
    web: WebConfig
    demo: DemoConfig


class WorkersConfig(_Strict):
    gpu: Literal["rt4090"]  # 5090 is banned: sm120 BSA fallback ghosts/oversharpens
    max_workers: int
    lease_seconds: int
    backend_assert: str


class PipelineConfig(_Strict):
    job: JobConfig
    ingest: IngestConfig
    normalize: NormalizeConfig
    cadence: CadenceConfig
    scene_split: SceneSplitConfig
    restore: RestoreConfig
    face: FaceConfig
    audio: AudioConfig
    qc: QCConfig
    weights: WeightsConfig
    packager: PackagerConfig
    workers: WorkersConfig


def load_config(path: str | Path = "config/pipeline.yaml") -> PipelineConfig:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"pipeline config not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    return PipelineConfig.model_validate(raw)
