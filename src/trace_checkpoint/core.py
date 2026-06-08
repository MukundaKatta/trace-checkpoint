"""Append-only JSONL checkpoint for agent loops — crash and resume."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class CheckpointError(Exception):
    """Raised on unrecoverable checkpoint failures."""


# ---------------------------------------------------------------------------
# Checkpoint record
# ---------------------------------------------------------------------------

@dataclass
class CheckpointRecord:
    """A single turn record stored in the checkpoint file.

    Attributes:
        turn: turn number (1-based).
        ts: Unix timestamp of when the record was written.
        data: arbitrary dict — whatever the agent wants to persist.
        meta: optional dict for library-level metadata (run_id, label, etc.).
    """

    turn: int
    ts: float
    data: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "ts": self.ts,
            "data": self.data,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CheckpointRecord":
        return cls(
            turn=int(d["turn"]),
            ts=float(d["ts"]),
            data=d.get("data", {}),
            meta=d.get("meta", {}),
        )


# ---------------------------------------------------------------------------
# Checkpointer
# ---------------------------------------------------------------------------

class Checkpointer:
    """Append-only JSONL checkpointer for agent loops.

    Args:
        path: path to the checkpoint file (.jsonl). Parent dirs are created.
        label: optional label stored in each record's meta.
        run_id: optional run ID stored in each record's meta.

    Usage::

        ckpt = Checkpointer("checkpoints/run.jsonl")
        start_turn = ckpt.last_turn + 1  # 1 if no prior checkpoint

        for turn in range(start_turn, 100):
            response = call_llm(...)
            ckpt.save(turn=turn, data={"messages": messages, "response": response})

    To resume after a crash::

        ckpt = Checkpointer("checkpoints/run.jsonl")
        last = ckpt.last_record
        if last:
            messages = last.data["messages"]
            start_turn = last.turn + 1
    """

    def __init__(
        self,
        path: str | Path,
        *,
        label: str = "",
        run_id: str = "",
    ) -> None:
        self._path = Path(path)
        self._label = label
        self._run_id = run_id
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._path

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save(
        self,
        data: dict[str, Any],
        *,
        turn: int | None = None,
    ) -> CheckpointRecord:
        """Append a checkpoint record for the current turn.

        Args:
            data: dict of agent state to persist (messages, tool results, etc.).
            turn: explicit turn number. If None, auto-increments from last_turn + 1.

        Returns:
            The written CheckpointRecord.

        Raises:
            TypeError: if ``data`` is not a dict. The record contract guarantees
                ``data`` is a JSON object, so a non-dict value is rejected up
                front rather than written and discovered as a corrupt record on
                resume.
        """
        if not isinstance(data, dict):
            raise TypeError(
                f"save(data=...) expects a dict, got {type(data).__name__}"
            )
        if turn is None:
            turn = self.last_turn + 1
        meta: dict[str, Any] = {}
        if self._label:
            meta["label"] = self._label
        if self._run_id:
            meta["run_id"] = self._run_id
        record = CheckpointRecord(turn=turn, ts=time.time(), data=data, meta=meta)
        line = json.dumps(record.to_dict(), separators=(",", ":"))
        with self._path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return record

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def records(self) -> list[CheckpointRecord]:
        """Return all checkpoint records, in order."""
        if not self._path.exists():
            return []
        result: list[CheckpointRecord] = []
        for lineno, line in enumerate(
            self._path.read_text(encoding="utf-8").splitlines(), 1
        ):
            line = line.strip()
            if not line:
                continue
            try:
                result.append(CheckpointRecord.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                raise CheckpointError(
                    f"{self._path}:{lineno}: invalid checkpoint record: {e}"
                ) from e
        return result

    @property
    def last_record(self) -> CheckpointRecord | None:
        """The most recently written record, or None if no checkpoint exists."""
        recs = self.records()
        return recs[-1] if recs else None

    @property
    def last_turn(self) -> int:
        """The turn number of the last record, or 0 if none."""
        last = self.last_record
        return last.turn if last else 0

    @property
    def turn_count(self) -> int:
        """Total number of records in the checkpoint."""
        return len(self.records())

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Delete the checkpoint file (start fresh)."""
        if self._path.exists():
            self._path.unlink()

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "Checkpointer":
        return self

    def __exit__(self, *_: object) -> None:
        pass


# ---------------------------------------------------------------------------
# Convenience: load records from a file without creating a Checkpointer
# ---------------------------------------------------------------------------

def load_checkpoint(path: str | Path) -> list[CheckpointRecord]:
    """Load all records from a checkpoint file without creating a Checkpointer."""
    return Checkpointer(path).records()
