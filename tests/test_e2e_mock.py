"""E2E full-loop test (the 'full prod loop' gate): ingest -> split -> restore
(mock backend) -> QC -> audio -> join -> 3 deliverables + audit JSON.
Runs on CPU with zero weights in ~a minute. Also negative tests: rights gate,
bad config rejection, ledger state machine safety.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import load_config
from src.ingest import MediaError, RightsError, ingest
from src.ledger import ChunkState, JobLedger, LedgerError


def test_full_loop_mock(test_clip: Path, tmp_path: Path):
    from typer.testing import CliRunner
    from src.cli import app

    ws = tmp_path / "job"
    runner = CliRunner()
    result = runner.invoke(app, ["process", str(test_clip),
                                 "--workspace", str(ws), "--profile", "mock"])
    assert result.exit_code == 0, result.output
    assert "DONE" in result.output

    # deliverables exist and are non-trivial
    out = ws / "deliverables"
    for name in ("master_4k_prores.mov", "master_4k_web.mp4", "sales_demo_45s.mp4"):
        p = out / name
        assert p.exists(), f"missing {name}"
        assert p.stat().st_size > 10_000, f"{name} suspiciously small"

    # audit JSON written with the full event trail
    audit = json.loads((ws / "audit_report.json").read_text())
    kinds = {e["kind"] for e in audit["events"]}
    assert {"ingest", "split", "backend", "qc", "audio", "package"} <= kinds

    # ledger: every chunk reached a terminal joinable state
    ledger = JobLedger(ws)
    assert ledger.finished()
    assert len(ledger.joinable()) == len(ledger.chunks())

    # chunk manifest in order
    manifest = json.loads((ws / "chunk_manifest.json").read_text())
    assert manifest["order"] == [f"chunk_{i:04d}" for i in range(1, len(manifest["order"]) + 1)]


def test_rights_gate_blocks_long_media(test_clip: Path, tmp_path: Path):
    cfg = load_config()
    # force the gate: pretend the clip is long
    from unittest.mock import patch
    with patch("src.ingest.probe_streams") as fake:
        fake.return_value = {
            "duration_s": 3600, "width": 640, "height": 480, "fps": 30.0,
            "vfr": False, "field_order": "progressive", "pix_fmt": "yuv420p",
            "has_audio": True, "audio_sample_rate": 48000,
            "container": "mov,mp4", "n_streams": 2,
        }
        ws = tmp_path / "job2"
        with pytest.raises(RightsError):
            ingest(test_clip, ws, cfg, attestation=None)
        # with attestation it passes the gate
        ingest(test_clip, ws, cfg, attestation="a" * 64)


def test_ledger_rejects_illegal_transition(tmp_path: Path):
    led = JobLedger(tmp_path)
    led.create_job("abc", ["c1"], {"job_uuid": "j"})
    with pytest.raises(LedgerError):
        led.mark_qc("c1", True, {})  # PENDING -> QC_PASS is illegal


def test_ledger_lease_expiry_requeues(tmp_path: Path):
    led = JobLedger(tmp_path)
    led.create_job("abc", ["c1"], {"job_uuid": "j"})
    led.lease("c1", "w1", lease_seconds=-1)  # already expired
    expired = led.expire_stale_leases()
    assert expired == ["c1"]
    assert led.chunks()["c1"].state is ChunkState.PENDING
    # claimable again
    assert led.claim_next("w2", 100) == "c1"


def test_config_rejects_bad_overlap(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    good = Path("config/pipeline.yaml").read_text()
    bad.write_text(good.replace("tile_overlap: 128", "tile_overlap: 8"))
    with pytest.raises(Exception):
        load_config(bad)


def test_config_rejects_non_4n1_batch(tmp_path: Path):
    bad = tmp_path / "bad2.yaml"
    good = Path("config/pipeline.yaml").read_text()
    bad.write_text(good.replace("batch_size: 9", "batch_size: 8"))
    with pytest.raises(Exception):
        load_config(bad)
