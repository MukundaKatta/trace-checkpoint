"""trace-checkpoint: append-only JSONL checkpointing for agent loops.

Public API:
    Checkpointer(path, *, label="", run_id="")
    CheckpointRecord  — turn, ts, data, meta
    CheckpointError   — base exception
    load_checkpoint(path) -> list[CheckpointRecord]
"""

from .core import (
    CheckpointError,
    CheckpointRecord,
    Checkpointer,
    load_checkpoint,
)

__all__ = [
    "Checkpointer",
    "CheckpointRecord",
    "CheckpointError",
    "load_checkpoint",
]
__version__ = "0.1.0"
