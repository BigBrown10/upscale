# CineVault-Restore — Hard Rules

The doc of record is `docs/ARCHITECTURE.md`. Code changes must update the doc; stages are additive only.

## Model contract (pinned, license-checked)
- Video bulk: **FlashVSR v1.1** via **NVIDIA flashdreams** runner (Apache-2.0). Fallback per-shot: SeedVR2-3B (never bulk).
- Face: **PMRF** (MIT) primary; benchmark trio = PMRF / DiffBIR (Apache) / VQFR v2 (Apache).
- Face models FORBIDDEN in the paid pipeline: CodeFormer (S-Lab NC), GFPGAN (embedded NC components), InsightFace weights (NC), OSDFace (NC). Internal A/B eval only.
- Upscale finish: Real-ESRGAN **4xNomos8kSCHAT-L** (NOT UltraSharp).
- Audio: D/M/E separation (BandIt/CineSubNet class, fallback Demucs 2-stem), MossFormer2_SE_48K dialogue enhancement. DFN3 and BS-RoFormer 6-stem FORBIDDEN.
- All weights pinned by SHA-256 / HF full-commit revision in `config/pipeline.yaml`. Abort on mismatch.

## Pipeline order (fixed)
1. Ingest: ffprobe validation, SHA-256, rights gate (>180s requires --rights-attestation)
2. Normalize: FFV1 lossless intermediates; field-order + 601→709 verify
3. Cadence: per-shot detect → IVTC (fieldmatch+decimate) for telecined, QTGMC(Slower) fallback via VapourSynth sidecar (GPU runs use sidecar; mock runs skip)
4. Deflicker + degrain (sidecar) — grain management is NOT optional; degrain→restore→regrain
5. Scene split: PySceneDetect ContentDetector 27.0 → chunk manifest
6. Per-chunk (PARALLELIZABLE — this is the unit of work): restore @2x (tile 512 / overlap 128 / batch 4n+1 / temporal_overlap 8-16) → deterministic finish to 4K → face pass on detected faces (per-frame + temporal QC) → QC gate
7. Audio (parallel track, once): extract 48kHz/24-bit → de-hum (50/60Hz + harmonics) → declick → D/M/E split → MossFormer2 on dialogue → optional score swap with sidechaincompress ducking → two-pass loudnorm (linear=true), -27 LKFS dialogue-gated (streaming) / -23 (broadcast), TP -2.0, LRA 10-18, aresample=async=1:first_pts=0
8. QC gate → pass/fail → targeted retry (escalation ladder below) → audit_report.json
9. Join: lossless concat of verified chunks in manifest order → ProRes 422 HQ + pcm_s24le master; H.265 Main10 CRF 16 web; 45s split-screen demo

## QC gate (the PRD's VMAF/SSIM-vs-source gate is BANNED — it rewards blur)
- No-reference floor: MUSIQ + CLIPIQA+ (pyiqa). VMAF NEG advisory-only on aligned downscaled pairs; plain VMAF = regression/collapse detector only.
- Identity: ArcFace cosine on aligned 112px crops, threshold 0.85 as RESTORATION-FIDELITY bar, size-banded (faces <64px skip silently); det via SCRFD det_thresh 0.3, det_size 640. Judge per-TRACK averaged, never per-frame. InsightFace weights NC → detection uses it only if licensed, else SCRFD/other.
- Flicker: luma-delta variance ratio <1.5x source as first pass; warping-error when flow available.
- A/V: PTS drift <15ms; TP <=-2.0 dBTP; fix with aresample=async=1 + two-pass limiter.
- Escalation ladder (Strokeyard rule: never nuke good work on first failure): 1) targeted re-run of failed region (face crop / high guidance) → 2) SeedVR2 per-shot → 3) deterministic ESRGAN-only. Cheap NR-metrics first; expensive judges only on disputed chunks.

## Execution rules
- Mock-first: every component runs in `--mock-gpu` (CPU, no weights) — CI runs the full loop on synthetic clips. Real weights are a profile, never the only path.
- Worker = stateless chunk processor; joiner = state machine over `job.json` ledger. Chunks are idempotent (SHA-keyed outputs). Crash-safe: rerun any worker on any chunk, same output.
- Parallelism = scene chunks across N rented 4090s (never 5090 — sm120 BSA fallback ghosts/oversharpenes). Backend check on boot: must land Triton, not silent SDPA dense-fallback.
- Checkpoint: chunk DONE state in ledger before anything downstream touches it. Resume = rebuild plan from ledger diff.
- Audit JSON per job: every gate decision, retry, threshold, model revision — no exceptions.
- .env only for secrets; nothing secret in code or config. No telemetry. Per-job isolated workdir; purge intermediates on --purge-temp.
- Full-loop tests only (memory rule): every run = ingest → restore → QC → package. One-sided unit tests may exist but never gate a commit.
- Output English-only, plain language for user-facing summaries.
