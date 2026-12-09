"""CineVault-Restore CLI.

One command in, deliverables out:

  python -m src.cli process film.mp4 --workspace jobs/test01 [--profile mock]

Profiles: mock (CPU, no weights — full loop), gpu (rented 4090, wired later).
The rights gate, checkpoint resume, and audit trail are all here.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import typer

from .audio_track import master_audio
from .backend import make_backend
from .config import load_config
from .ingest import RightsError, ingest
from .ledger import JobLedger
from .packager import package
from .qc_gate import run_qc
from .scene_split import split

app = typer.Typer(help="CineVault-Restore: SD/HD film -> 4K masters", no_args_is_help=True)


def _extract_chunk(source: Path, workspace: Path, chunk: dict, out_path: Path) -> Path:
    """Cut one chunk from the source (mock/FFV1-safe)."""
    from .sandbox import run_ffmpeg
    dur = float(chunk["end_s"]) - float(chunk["start_s"])
    run_ffmpeg([
        "-ss", f"{chunk['start_s']:.3f}", "-i", str(source),
        "-t", f"{dur:.3f}", "-an", "-c:v", "libx264", "-crf", "0",
        "-pix_fmt", "yuv420p", str(out_path),
    ])
    return out_path


@app.command()
def process(
    media: Path = typer.Argument(..., exists=True, dir_okay=False, help="Input SD/HD film"),
    workspace: Path = typer.Option(Path("jobs/run"), "--workspace", "-w",
                                   help="Job workspace (checkpoint/resume dir)"),
    profile: str = typer.Option("mock", "--profile", help="mock | gpu"),
    attestation: Optional[str] = typer.Option(None, "--rights-attestation",
                                              help="SHA-256 of signed rights document (required >180s)"),
    purge_temp: bool = typer.Option(False, "--purge-temp", help="Secure-delete intermediates after delivery"),
    config_path: Path = typer.Option(Path("config/pipeline.yaml"), "--config"),
) -> None:
    """Run the full pipeline on one film."""
    t0 = time.time()
    cfg = load_config(config_path)
    workspace.mkdir(parents=True, exist_ok=True)
    audit: dict = {"profile": profile, "input": str(media), "events": []}

    def log(kind: str, **payload: object) -> None:
        entry = {"ts": time.time(), "kind": kind, **payload}
        audit["events"].append(entry)
        typer.echo(f"[{kind}] " + " ".join(f"{k}={v}" for k, v in payload.items()))

    # ---- Stage 0: ingest -------------------------------------------
    try:
        manifest = ingest(media, workspace, cfg, attestation=attestation)
    except RightsError as e:
        typer.secho(f"RIGHTS GATE: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    log("ingest", sha256=manifest["input_sha256"][:12],
        duration=round(manifest["streams"]["duration_s"], 1),
        interlaced=manifest["interlaced"])

    # ---- Stage 3: split + ledger ------------------------------------
    facts = manifest["streams"]
    chunks = split(media, workspace, facts, cfg, mock=(profile == "mock"))
    ledger = JobLedger(workspace)
    if not ledger.chunks():
        ledger.create_job(manifest["input_sha256"], [c.chunk_id for c in chunks],
                          {"job_uuid": workspace.name, "profile": profile})
    log("split", chunks=len(chunks))

    # ---- Workers: restore + QC per chunk (serial here; parallel in phase 2)
    backend = make_backend(cfg, profile)
    log("backend", name=backend.info().name)
    lease_s = float(cfg.workers.lease_seconds)

    while not ledger.finished():
        cid = ledger.claim_next("controller", lease_s)
        if cid is None:
            break  # nothing claimable (all DEAD/DONE)
        chunk_row = next(c for c in chunks if c.chunk_id == cid)
        cdir = workspace / "chunks" / cid
        cdir.mkdir(parents=True, exist_ok=True)
        attempts = ledger.chunks()[cid].attempts

        src_chunk = cdir / "source.mkv"
        if not src_chunk.exists():
            _extract_chunk(media, workspace, {
                "start_s": chunk_row.start_s, "end_s": chunk_row.end_s}, src_chunk)
        out_path = cdir / ("restored.mkv" if attempts == 0 else f"restored_a{attempts}.mkv")

        try:
            sha = backend.restore_chunk(src_chunk, out_path,
                                        cfg.restore.target_width, cfg.restore.target_height)
        except NotImplementedError as e:
            typer.secho(f"BACKEND: {e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=3)
        ledger.mark_restored(cid, sha)

        verdict = run_qc(src_chunk, out_path, cfg, profile=profile)
        ledger.mark_qc(cid, verdict.passed, verdict.to_json())
        log("qc", chunk=cid, passed=verdict.passed, failed=";".join(verdict.failed) or "-")

        if verdict.passed:
            ledger.mark_done(cid, via_fallback=(attempts >= 2))
        else:
            max_att = cfg.qc.max_attempts_per_chunk
            if attempts + 1 >= max_att:
                from .ledger import ChunkState
                # force-finish via deterministic fallback, flagged in audit
                ledger.mark_retry(cid)
                ledger.lease(cid, "controller", lease_s)
                fb = cdir / "restored_fallback.mkv"
                sha = backend.restore_chunk(src_chunk, fb,
                                            cfg.restore.target_width, cfg.restore.target_height)
                ledger.mark_restored(cid, sha)
                v2 = run_qc(src_chunk, fb, cfg, profile=profile)
                ledger.mark_qc(cid, v2.passed, v2.to_json())
                log("fallback", chunk=cid, passed=v2.passed)
                ledger.mark_done(cid, via_fallback=True)
            else:
                ledger.mark_retry(cid)
                log("retry", chunk=cid, attempt=attempts + 1)

    # ---- Audio (once) ------------------------------------------------
    audio_res = master_audio(media, workspace, cfg, profile=profile)
    log("audio", lufs=audio_res["loudnorm"]["measured"]["integrated_lufs"])

    # ---- Join + package ----------------------------------------------
    res = package(workspace, workspace / "chunks",
                  [c.chunk_id for c in chunks],
                  ledger.joinable(), Path(audio_res["mastered_wav"]),
                  media, cfg)
    log("package", **{k: v for k, v in res["deliverables"].items()})

    audit["deliverables"] = res["deliverables"]
    audit["seconds_elapsed"] = round(time.time() - t0, 1)
    (workspace / "audit_report.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    typer.secho(f"DONE in {audit['seconds_elapsed']}s — deliverables in {workspace / 'deliverables'}",
                fg=typer.colors.GREEN)


@app.command()
def resume(
    workspace: Path = typer.Argument(..., file_okay=False),
    config_path: Path = typer.Option(Path("config/pipeline.yaml"), "--config"),
) -> None:
    """Resume an interrupted job from its ledger."""
    ledger = JobLedger(workspace)
    pending = [c for c, s in ledger.chunks().items() if s.attempts == 0 and s.state.value == "PENDING"]
    typer.echo(f"ledger: {len(ledger.chunks())} chunks, "
               f"{len(ledger.joinable())} joinable, resume re-claims PENDING chunks "
               f"(stale leases expire automatically). "
               f"Run `process` with the same --workspace to continue.")


if __name__ == "__main__":
    app()
