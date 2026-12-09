# Patterns Inherited from Prior Projects

This project was built standing on two of the author's earlier systems:
**Strokeyard** (comic-image generation with plan-first + referee loop) and
**NMAFC/repmem** (benchmark harness with lifecycle gates and judges).
This doc records what was taken, where it lives here, and what it taught.

## From Strokeyard

| Pattern | Strokeyard form | CineVault form |
|---|---|---|
| **Strict-JSON referee** | Eye returns `{"match": bool, "drift": []}` — no free text | `eye.py` returns `{"verdict", "issues", "severity"}` — parsed once, keys enforced |
| **Referee judges disputes, not everything** | Eye ran on contested drawings | Eye runs on QC-fail/borderline chunks only (config `free_eye_triage`) |
| **Canary suite before trust** | Wink test = emotion-overrides-identity trap | `tests/test_worked_failure.py` — synthesizes the exact artifact class that fooled the gate, gate must reject it |
| **Sequential+referee beats one-shot** | Sheets lost to iterative w/ rules | Worker refuses "retry-into-delivery": quality failures re-RESTORE, they don't re-encode |
| **Identity = reference set, not single frame** | Character judged across a set | Face identity judged per-TRACK averaged (config `match: per_track_average`) |
| **Key in .env, never code** | `strokeyard/.env` | `.env` with NVIDIA_API_KEY + HF_TOKEN; `eye.py` env-first loader |

## From NMAFC / repmem / benchmark harness

| Pattern | Origin form | CineVault form |
|---|---|---|
| **Provenance is decisive** | Two checkout trap — verify import path before trusting a run | Weights pinned by revision (`config/pipeline.yaml`), worker boot-aborts on unpinned |
| **LLM nowhere in the loop unless judging disputes** | repmem lifecycle: staleness = hash, contradiction = test | Math gates primary (flicker/coherence/drift); eye only after them or on conflict |
| **Concurrency-capped runner → JSON manifests** | `amb` EvalRunner | Controller dispatches chunk claims → `job.json` ledger → `audit_report.json` |
| **Judge with rubric + structured schema** | Memory-bench judge prompts | EYE_PROMPT: enumerated failure classes, forced JSON, severity field |
| **Tests must run the full prod loop** | Standing rule | 6-test suite gates on the full E2E, not units |
| **Hard-fail semantics (grader can't negotiate)** | "Green was logic inversion" lesson | HALLUCINATION/coherence/eye failures NEVER retry-into-delivery (8 Dec rule) |

## Lessons learned IN this project (new, not inherited)

1. **Inference-time tile hallucination** — diffusion models restoring small
   windows independently invent disagreeing detail; more tiles = more
   disagreement. Manifests as: torn slabs, double-ghosting when chained,
   patchwork smear. Root fixes: bigger tiles (whole-frame on L40S),
   context-aware blending, and a perceptual referee.
2. **Statistical gates cannot see perceptual garbage** — stable/sharp/
   drift-free output can still be nonsense. The eye exists because numbers
   passed what eyes reject.
3. **Energy-correlation coherence** — restored detail should correlate with
   the source's spatial energy structure. Clean: 0.999. Sharded: 0.204.
   Cheap, structural, fools nothing.
4. **Silent config overrides are landmines** — runner ignored `scale=4`
   until an env-var override was wired; every "worked on my box" asymmetry
   gets a grep-verified patch note now.
5. **Envs evaporate with boxes — recipes don't.** `docker/setup_box.sh`
   (proven, one paste) beats any tarball that lives on instance disk.

## Standing rules carried across projects

- `.env` only for secrets; never commit
- Never push without an explicit ask
- All output English (plain language for the user)
- Full-loop tests gate commits, not one-sided units
- Benchmarks bill the free tier first; document everything
