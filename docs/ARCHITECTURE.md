# CineVault-Restore Architecture (doc of record)

Date: 2026-12-05. Research base: 6 agent research runs (video models, audio chain, QC gates, business, hardware verification, face models). PRD deltas are listed in §9.

## 1. System shape

```
                 ┌────────────────────────────────────────────┐
                 │              JOB LEDGER (job.json)         │
                 │  immutable event log + chunk state machine │
                 └───────┬───────────────────────┬────────────┘
                         │                       │
   ┌─────────────────────┴──────┐   ┌────────────┴─────────────┐
   │ CONTROLLER (one per job)   │   │ WORKERS (N, stateless)   │
   │ ingest → normalize →       │   │ claim chunk → restore →  │
   │ cadence → split → dispatch │   │ face → QC → upload →     │
   │ collect → audio → join →   │   │ mark DONE (idempotent)   │
   │ package → audit            │   └──────────────────────────┘
   └────────────────────────────┘
```

- **Controller**: single process. Owns the ledger, hands out chunk leases, runs the audio track once, runs the joiner.
- **Worker**: stateless chunk processor. Same Docker image everywhere. Claim → process → verify → mark. Any worker can process any chunk; outputs are SHA-keyed so retries are idempotent.
- **Ledger**: append-only events + derived chunk state machine (`PENDING → LEASED → RESTORED → QC_PASS | QC_FAIL → RETRYING → DONE | FALLBACK_DONE`). Crash-safe resume = diff ledger against workspace, re-dispatch missing.

## 2. Compute profile

| Backend | When | What runs |
|---|---|---|
| `mock` | default for tests/CI | numpy/PIL synthetic transforms — full pipeline, zero weights, zero GPU |
| `local` | dev box (Iris Xe) | audio chain + ingest + QC on CPU; video stays mock |
| `gpu` | rented 4090 | FlashVSR v1.1 (flashdreams runner) + Real-ESRGAN Nomos8k + PMRF + QC |

GPU rules (verified 2026-12-05):
- Rent RTX 4090 ($0.07–0.34/hr Vast/RunPod). **Never 5090** (sm120 BSA gap → silent dense fallback → ghosting, 0.8 fps, OOM >100 frames).
- On worker boot: verify attention backend landed on Triton/BSA, NOT silent SDPA fallback. Abort chunk if fallback detected.
- FlashVSR settings: tile 512, overlap 128, batch 4n+1, temporal_overlap 8–16. BF16 only.
  - Tiles per scale: scale 2 → 512. **Single-pass 4x@512 measured >44.4GB usable on L40S
    (OOM: 40.5GB held + 16GB conv ask, 8 Dec) — does NOT fit 48GB class.** 4x@512 single-pass
    is 80GB-class (A100/H100) only. On 24–48GB cards, path to 4x = **chained 2x@512**
    (two worker invocations: 2x, then 2x on the pass-1 output; every tile 512, no small-tile
    path), pending full-referee validation. The 256-tile 4x path stays banned — it was the
    root cause of tile hallucination (9 context-blind tiles on 640×480 inventing divergent
    texture).
  - QC on-box: flicker ratio, luma spread floor, duration drift, true peak,
    texture-coherence (clean 0.999 vs sharded 0.20, floor 0.35) + NVIDIA Nemotron eye
    as hard gate. Hallucination-shaped QC failures NEVER retry-into-delivery (8 Dec rule).
- Cost model: 90-min feature ≈ 2.5–13 GPU-h ≈ $1–10 all-in with QC/retries.

## 3. Stage contract

### 3.1 Ingest (`src/ingest.py`)
ffprobe JSON → stream validation (reject VFR-unnormalizable, corrupt headers) → SHA-256 of input → rights gate (`duration > 180s` requires `--rights-attestation <sha256>`) → interlace detection (idet) → write `source_manifest.json`. All ffmpeg/ffprobe invocations go through `sandbox.py`: `--network none`, protocol whitelist `file,pipe`, read-only root, per-job scratch.

### 3.2 Normalize + cadence (`src/normalize.py`)
FFV1 lossless intermediates; field-order + 601→709 matrix verification. Per-shot cadence detect → IVTC (fieldmatch+decimate) where telecined; QTGMC(Slower) fallback per-shot via VapourSynth sidecar (GPU profile only; mock skips). Deflicker (ReduceFlicker) + degrain here — before any neural pass.

### 3.3 Scene split (`src/scene_split.py`)
PySceneDetect ContentDetector threshold 27.0 → ordered chunk manifest with deterministic IDs (`chunk_0001`…). Chunk = unit of parallelism. Chunk boundaries only at hard cuts; chunks carry 8-frame temporal overlap context (never concatenated).

### 3.4 Worker restore (`src/video_track.py`)
Pass 1: FlashVSR v1.1 @2x. Pass 2: deterministic Real-ESRGAN 4xNomos8kSCHAT-L → lanczos → letterbox to 3840×2160. Faces: detect (SCRFD det_thresh 0.3, det_size 640) → faces >64px → PMRF on aligned crops → paste back. Regrain to match source grain character (degrain→restore→regrain). Color transfer vs source: module exists but **default OFF** (matching faded source preserves fade).

### 3.5 Audio (`src/audio_track.py`, parallel, once per job)
Status 8 Dec: **first real-world exercise PASSED** (`docker/audio_stage.py`, CPU-only).
Proven on House on Haunted Hill 1959 sample: extract 48k/24-bit → de-hum
(60 Hz + harmonics notches) → adeclick → two-pass loudnorm linear=true
(-27 LKFS / TP -2.0 / LRA 12 with aresample=48k async fix) → treated 24-bit WAV.
Self-measuring (prints before/after LUFS/dBTP). Wiring: runs on CPU between
video-DONE in the ledger and mux — never on the GPU worker (audio is CPU work;
keeps GPU leases video-only). MossFormer2 dialogue enhancement + D/M/E split
remain designed-but-unexercised (need dialogue-bearing sample).
Extract 48kHz/24-bit PCM → de-hum (notch 50/60 Hz + harmonics) → declick/decrackle → D/M/E separation (BandIt/CineSubNet class; fallback Demucs htdemucs_ft 2-stem) → MossFormer2_SE_48K on dialogue stem → optional `--replace-score`: sidechaincompress keyed on dialogue (NOT static -6dB) → re-sum + mono-compatibility check → two-pass loudnorm (linear=true): -27 LKFS dialogue-gated (streaming deliverable) or -23 (broadcast), TP -2.0 dBTP, LRA 10–18, `aresample=async=1:first_pts=0` + `aresample=48000` after loudnorm.

### 3.6 QC gate (`src/qc_gate.py`) — tiered, cheap-first
1. **Tier A (every chunk, ~free)**: MUSIQ + CLIPIQA+ floors (pyiqa); flicker luma-variance ratio <1.5× source; ffprobe PTS drift <15ms; ebur128 TP ≤ -2.0 dBTP.
2. **Tier B (faces present)**: ArcFace cosine on aligned 112px crops, per-TRACK average, threshold 0.85 size-banded, faces <64px skipped silently.
3. **Tier C (disputed only)**: VMAF NEG advisory on aligned downscaled pair; optional free-vision-model glance (OpenRouter) for "melted or fine" triage before re-run.
Failure → escalation ladder: targeted re-run of failed region → SeedVR2 per-shot → deterministic ESRGAN-only. Every decision → `audit_report.json`.

### 3.7 Joiner + packaging (`src/packager.py`)
Lossless concat of QC_PASS chunks in manifest order → mux mastered audio (drift-corrected) → outputs:
- `master_4k_prores.mov` — ProRes 422 HQ + pcm_s24le
- `master_4k_web.mp4` — H.265 Main10 CRF 16, AAC 320k
- `sales_demo_45s.mp4` — 1080p split-screen, highest-dialogue 45s window (dialogue-density from D/M/E dialogue stem energy), labeled ORIGINAL SD / RESTORED 4K.

## 4. Data contracts
- `job.json`: job_uuid, input hash, attestation, thresholds snapshot, chunk table {id, state, sha256 of outputs, attempts, worker_id, timestamps}, audio state, deliverables state. Append-only event stream + materialized view.
- Chunk outputs: `{workdir}/chunks/{chunk_id}/restored.mkv`, `qc.json` — content-addressed; worker re-run with same inputs must produce byte-identical or ledger-superseding outputs.
- Config: `config/pipeline.yaml` (thresholds, pinned revisions, cost caps) validated by Pydantic `src/config.py`.

## 5. Failure modes (top 8, from research)
1. FlashVSR silent SDPA fallback on wrong GPU → boot-time backend assert
2. VMAF-gate rewards blur → banned; NR floors + regression-only VMAF
3. Face restore drops identity below threshold on success → track-averaged, size-banded thresholds
4. 5090 rented by mistake → capability check at worker boot
5. Chunk seam artifact → hard-cut-only boundaries + seam QC + 8-frame overlap context
6. Audio upsampled by dynamic loudnorm → two-pass linear + aresample=48000
7. Weights drift → SHA-256/revision pin, abort on mismatch
8. Spot preemption mid-chunk → lease expiry → re-dispatch; idempotent outputs

## 6. Delivery topology (Phase 2)
Controller + ledger on cheap CPU box (or laptop); workers = RunPod serverless 4090 fleet via queue; artifacts to network volume; audio + join on CPU box. Same Docker image, `CV_ROLE=controller|worker`.

## 7. Legal gates
Rights attestation >180s; per-job isolated workspace; secure purge; no telemetry; weights pinned; model license matrix in CLAUDE.md is binding.

## 8. Test pyramid
- Unit: config, ledger, state machine, manifest (no media)
- Integration: synthetic 10s interlaced clip → full mock loop → 3 deliverables + audit JSON (the "full prod loop" gate)
- QC validation: canary clips (dark face, flicker gate, credits music) must classify correctly
- Nightly (when weights enabled): real 30s clip through GPU profile

## 9. PRD deltas (accepted research findings)
| PRD said | Research says | Decision |
|---|---|---|
| SeedVR2-3B bulk | 0.3–0.8 fps on 4090, hallucinates worst on 480p | FlashVSR v1.1 bulk; SeedVR2 per-shot fallback |
| tile 512/overlap 64 | seams | overlap 128, batch 4n+1, temporal_overlap 8-16 |
| VMAF≥82 + SSIM≥0.88 vs source | rewards blur; SeedVR2's own paper scores 34–53 | NR floors (MUSIQ/CLIPIQA), VMAF NEG advisory, VMAF regression-only |
| ArcFace 0.85 flat | restoration drops cosine ~0.06 even when better | track-averaged, size-banded, <64px skip |
| bwdif deinterlace | QTGMC SOTA; IVTC first for telecine | VapourSynth sidecar, IVTC→QTGMC |
| 6-stem BS-RoFormer | music tool, wrong for film | D/M/E (BandIt/CineSubNet), fallback Demucs 2-stem |
| DeepFilterNet3 on vocals | treats music as noise | MossFormer2_SE_48K |
| loudnorm -24, LRA 7 | ATSC-only; Netflix -27 dialogue-gated; LRA 7 too flat | -27 dialogue-gated streaming / -23 broadcast, LRA 10-18, two-pass |
| static -6dB score swap | crude | sidechaincompress keyed on dialogue |
| no de-hum/declick | first step of pro restoration | added stage 3.5 pre-split |
| color lock vs source | preserves fade | default OFF |
| CodeFormer/GFPGAN faces | NC licenses | PMRF (MIT) / DiffBIR (Apache) / VQFR v2 (Apache) benchmark trio |
| 1 GPU per movie | weeks | chunk-parallel workers on N×4090; hours |
