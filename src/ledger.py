"""Job ledger: append-only event log + chunk state machine.

This is the spine of the whole system. Every state change anywhere in the
pipeline becomes an event here; the chunk table is a materialized view.
Crash-safety and parallel-worker correctness fall out of three properties:

1. Events are append-only JSON lines — never mutated, only added.
2. Chunk state transitions are validated against a fixed machine.
3. Leases expire, so a dead worker's chunk is re-dispatchable.

The ledger lives inside the job workspace; the controller is the only
process that *writes* it (workers report through the controller's claim/
complete API or file-based atomic claims in single-box mode).
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class ChunkState(str, Enum):
    PENDING = "PENDING"
    LEASED = "LEASED"
    RESTORED = "RESTORED"          # neural pass finished, awaiting QC
    QC_PASS = "QC_PASS"
    QC_FAIL = "QC_FAIL"
    RETRYING = "RETRYING"
    DONE = "DONE"                  # QC passed (this run) — joinable
    FALLBACK_DONE = "FALLBACK_DONE"  # passed only via deterministic fallback
    DEAD = "DEAD"                  # exceeded max attempts; human review


_ALLOWED: Dict[ChunkState, set] = {
    ChunkState.PENDING: {ChunkState.LEASED},
    ChunkState.LEASED: {ChunkState.RESTORED, ChunkState.PENDING},  # back to PENDING = lease expired
    ChunkState.RESTORED: {ChunkState.QC_PASS, ChunkState.QC_FAIL},
    ChunkState.QC_FAIL: {ChunkState.RETRYING, ChunkState.DEAD},
    ChunkState.RETRYING: {ChunkState.LEASED},
    ChunkState.QC_PASS: {ChunkState.DONE},
    ChunkState.DONE: set(),
    ChunkState.FALLBACK_DONE: set(),
    ChunkState.DEAD: set(),
}


class LedgerError(ValueError):
    pass


@dataclass
class Event:
    ts: float
    kind: str
    payload: Dict[str, Any]

    def to_json(self) -> str:
        return json.dumps({"ts": self.ts, "kind": self.kind, "payload": self.payload}, sort_keys=True)

    @staticmethod
    def from_json(line: str) -> "Event":
        d = json.loads(line)
        return Event(ts=d["ts"], kind=d["kind"], payload=d["payload"])


@dataclass
class Chunk:
    chunk_id: str
    state: ChunkState = ChunkState.PENDING
    attempts: int = 0
    output_sha256: Optional[str] = None
    lease_owner: Optional[str] = None
    lease_expires: float = 0.0
    qc_verdict: Optional[Dict[str, Any]] = None
    updated_ts: float = field(default_factory=time.time)


class JobLedger:
    """Append-only events + derived chunk states. One file per job."""

    def __init__(self, job_dir: str | Path):
        self.job_dir = Path(job_dir)
        self.events_path = self.job_dir / "ledger_events.jsonl"
        self.state_path = self.job_dir / "job.json"
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self._events: List[Event] = []
        if self.events_path.exists():
            for line in self.events_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._events.append(Event.from_json(line))
        self._chunks: Dict[str, Chunk] = {}
        self._job_meta: Dict[str, Any] = {}
        self._replay()

    # ---- public API -------------------------------------------------

    def create_job(self, input_sha256: str, chunk_ids: List[str], meta: Dict[str, Any]) -> None:
        if self._chunks:
            raise LedgerError("job already initialized")
        self._append("job_created", {
            "job_uuid": meta.get("job_uuid", str(uuid.uuid4())),
            "input_sha256": input_sha256,
            "chunk_ids": list(chunk_ids),
            **{k: v for k, v in meta.items() if k != "job_uuid"},
        })

    def lease(self, chunk_id: str, worker_id: str, lease_seconds: float) -> None:
        ch = self._chunk(chunk_id)
        self._ensure_transition(ch, ChunkState.LEASED)
        self._append("chunk_leased", {
            "chunk_id": chunk_id, "worker_id": worker_id,
            "lease_expires": time.time() + lease_seconds,
        })

    def mark_restored(self, chunk_id: str, output_sha256: str) -> None:
        ch = self._chunk(chunk_id)
        self._ensure_transition(ch, ChunkState.RESTORED)
        self._append("chunk_restored", {"chunk_id": chunk_id, "output_sha256": output_sha256})

    def mark_qc(self, chunk_id: str, passed: bool, verdict: Dict[str, Any]) -> None:
        ch = self._chunk(chunk_id)
        target = ChunkState.QC_PASS if passed else ChunkState.QC_FAIL
        self._ensure_transition(ch, target)
        self._append("chunk_qc", {"chunk_id": chunk_id, "passed": passed, "verdict": verdict})

    def mark_retry(self, chunk_id: str) -> None:
        ch = self._chunk(chunk_id)
        self._ensure_transition(ch, ChunkState.RETRYING)
        self._append("chunk_retry", {"chunk_id": chunk_id})

    def mark_done(self, chunk_id: str, via_fallback: bool = False) -> None:
        ch = self._chunk(chunk_id)
        target = ChunkState.FALLBACK_DONE if via_fallback else ChunkState.DONE
        self._ensure_transition(ch, target)
        self._append("chunk_done", {"chunk_id": chunk_id, "via_fallback": via_fallback})

    def expire_stale_leases(self, now: Optional[float] = None) -> List[str]:
        """Return chunk ids whose leases lapsed -> back to PENDING (idempotent)."""
        now = now if now is not None else time.time()
        expired: List[str] = []
        for ch in self._chunks.values():
            if ch.state is ChunkState.LEASED and ch.lease_expires and ch.lease_expires < now:
                self._ensure_transition(ch, ChunkState.PENDING)
                self._append("lease_expired", {"chunk_id": ch.chunk_id})
                expired.append(ch.chunk_id)
        return expired

    def claim_next(self, worker_id: str, lease_seconds: float) -> Optional[str]:
        """Atomically claim the next PENDING chunk (single-box mode)."""
        self.expire_stale_leases()
        for ch in self._chunks.values():
            if ch.state is ChunkState.PENDING:
                self.lease(ch.chunk_id, worker_id, lease_seconds)
                return ch.chunk_id
        return None

    # ---- views ------------------------------------------------------

    def chunks(self) -> Dict[str, Chunk]:
        return dict(self._chunks)

    def joinable(self) -> List[str]:
        return [c.chunk_id for c in self._chunks.values()
                if c.state in (ChunkState.DONE, ChunkState.FALLBACK_DONE)]

    def finished(self) -> bool:
        return bool(self._chunks) and all(
            c.state in (ChunkState.DONE, ChunkState.FALLBACK_DONE, ChunkState.DEAD)
            for c in self._chunks.values()
        )

    def events(self) -> List[Event]:
        return list(self._events)

    # ---- internals ---------------------------------------------------

    def _chunk(self, chunk_id: str) -> Chunk:
        if chunk_id not in self._chunks:
            raise LedgerError(f"unknown chunk: {chunk_id}")
        return self._chunks[chunk_id]

    def _ensure_transition(self, ch: Chunk, target: ChunkState) -> None:
        if target not in _ALLOWED[ch.state]:
            raise LedgerError(
                f"illegal transition {ch.chunk_id}: {ch.state.value} -> {target.value}"
            )

    def _append(self, kind: str, payload: Dict[str, Any]) -> None:
        ev = Event(ts=time.time(), kind=kind, payload=payload)
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(ev.to_json() + "\n")
        self._events.append(ev)
        self._replay_event(ev)
        self._materialize()

    def _replay(self) -> None:
        for ev in self._events:
            self._replay_event(ev)

    def _replay_event(self, ev: Event) -> None:
        p = ev.payload
        k = ev.kind
        if k == "job_created":
            self._job_meta = dict(p)
            for cid in p["chunk_ids"]:
                self._chunks[cid] = Chunk(chunk_id=cid)
        elif k == "chunk_leased":
            ch = self._chunks[p["chunk_id"]]
            ch.state = ChunkState.LEASED
            ch.lease_owner = p["worker_id"]
            ch.lease_expires = p["lease_expires"]
        elif k == "lease_expired":
            ch = self._chunks[p["chunk_id"]]
            ch.state = ChunkState.PENDING
            ch.lease_owner = None
        elif k == "chunk_restored":
            ch = self._chunks[p["chunk_id"]]
            ch.state = ChunkState.RESTORED
            ch.output_sha256 = p["output_sha256"]
        elif k == "chunk_qc":
            ch = self._chunks[p["chunk_id"]]
            ch.state = ChunkState.QC_PASS if p["passed"] else ChunkState.QC_FAIL
            ch.qc_verdict = p["verdict"]
        elif k == "chunk_retry":
            ch = self._chunks[p["chunk_id"]]
            ch.state = ChunkState.RETRYING
            ch.attempts += 1
        elif k == "chunk_done":
            ch = self._chunks[p["chunk_id"]]
            ch.state = ChunkState.FALLBACK_DONE if p["via_fallback"] else ChunkState.DONE
        if k in ("chunk_leased", "chunk_restored", "chunk_qc", "chunk_retry", "chunk_done", "lease_expired"):
            self._chunks[p["chunk_id"]].updated_ts = ev.ts

    def _materialize(self) -> None:
        view = {
            "job_uuid": self._job_meta.get("job_uuid"),
            "input_sha256": self._job_meta.get("input_sha256"),
            "chunks": {
                cid: {
                    "state": ch.state.value,
                    "attempts": ch.attempts,
                    "output_sha256": ch.output_sha256,
                    "lease_owner": ch.lease_owner,
                    "qc_verdict": ch.qc_verdict,
                }
                for cid, ch in self._chunks.items()
            },
            "joinable": self.joinable(),
            "finished": self.finished(),
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(view, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.state_path)  # atomic on POSIX and Windows
