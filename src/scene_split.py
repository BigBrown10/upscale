"""Stage 3: scene-aware chunking.

PySceneDetect hard-cut split -> ordered chunk manifest. Chunks are the unit
of parallelism; boundaries only at hard cuts so seams are invisible.
Mock backend falls back to fixed-interval chunks when scenedetect isn't
installed (tests/CI) — real runs require the real detector.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .config import PipelineConfig


@dataclass
class Chunk:
    chunk_id: str          # chunk_0001, ordered
    start_frame: int
    end_frame: int         # exclusive
    start_s: float
    end_s: float

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame


def split_fixed_interval(total_frames: int, fps: float, cfg: PipelineConfig) -> List[Chunk]:
    """Deterministic fallback used in mock/CI mode."""
    min_len = cfg.scene_split.min_scene_len_frames
    chunks: List[Chunk] = []
    # target ~2.5s spans so tests stay fast but non-trivial
    span = max(min_len, int(fps * 2.5))
    start = 0
    idx = 1
    while start < total_frames:
        end = min(start + span, total_frames)
        if total_frames - end < min_len:  # avoid micro-tail
            end = total_frames
        chunks.append(Chunk(
            chunk_id=f"chunk_{idx:04d}", start_frame=start, end_frame=end,
            start_s=start / fps, end_s=end / fps,
        ))
        start = end
        idx += 1
    return chunks


def split_scenes(media: Path, cfg: PipelineConfig,
                 frame_count: Optional[int] = None) -> List[Chunk]:
    """Real scene detection. Returns ordered chunks."""
    try:
        from scenedetect import ContentDetector, SceneManager, open_video
    except ImportError:
        raise RuntimeError(
            "scenedetect not installed — real runs require it (pip install scenedetect)"
        )

    video = open_video(str(media))
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=cfg.scene_split.threshold))
    manager.detect_scenes(video, frame_num=frame_count)
    scenes = manager.get_scene_list()

    fps = video.frame_rate
    chunks: List[Chunk] = []
    idx = 1
    for start_t, end_t in scenes:
        s = int(start_t.get_frames())
        e = int(end_t.get_frames())
        if e - s < cfg.scene_split.min_scene_len_frames:
            if chunks:  # merge micro-scene into previous
                chunks[-1].end_frame = e
                chunks[-1].end_s = e / fps
                continue
        chunks.append(Chunk(
            chunk_id=f"chunk_{idx:04d}", start_frame=s, end_frame=e,
            start_s=s / fps, end_s=e / fps,
        ))
        idx += 1

    if not chunks:
        # pathological: no cuts found -> fixed intervals
        total = frame_count or video.duration.get_frames()
        chunks = split_fixed_interval(total, fps, cfg)
    return chunks


def write_manifest(chunks: List[Chunk], workspace: Path) -> Path:
    payload = {
        "order": [c.chunk_id for c in chunks],
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "start_frame": c.start_frame,
                "end_frame": c.end_frame,
                "start_s": round(c.start_s, 3),
                "end_s": round(c.end_s, 3),
                "frames": c.frames,
            }
            for c in chunks
        ],
    }
    path = workspace / "chunk_manifest.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def split(media: Path, workspace: Path, facts: dict, cfg: PipelineConfig,
          mock: bool = True, frame_count: Optional[int] = None) -> List[Chunk]:
    if mock:
        # estimate total frames from duration if not provided
        total = frame_count or int(facts["duration_s"] * facts["fps"])
        chunks = split_fixed_interval(total, facts["fps"], cfg)
    else:
        chunks = split_scenes(media, cfg, frame_count=frame_count)
    write_manifest(chunks, workspace)
    return chunks
