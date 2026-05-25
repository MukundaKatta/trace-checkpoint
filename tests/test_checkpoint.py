"""Tests for trace-checkpoint."""

import json
import sys
import os
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
from trace_checkpoint import (
    Checkpointer,
    CheckpointError,
    CheckpointRecord,
    load_checkpoint,
)


def tmp_path_fn():
    """Return a fresh temp file path (deleted on creation)."""
    f = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=True)
    p = Path(f.name)
    f.close()
    return p


# ---------------------------------------------------------------------------
# save / records
# ---------------------------------------------------------------------------

def test_save_creates_file():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        c.save({"msg": "hello"}, turn=1)
        assert p.exists()
    finally:
        p.unlink(missing_ok=True)


def test_save_appends():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        c.save({"x": 1}, turn=1)
        c.save({"x": 2}, turn=2)
        recs = c.records()
        assert len(recs) == 2
    finally:
        p.unlink(missing_ok=True)


def test_records_turn_numbers():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        c.save({"a": 1}, turn=1)
        c.save({"a": 2}, turn=2)
        recs = c.records()
        assert recs[0].turn == 1
        assert recs[1].turn == 2
    finally:
        p.unlink(missing_ok=True)


def test_records_data_preserved():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        c.save({"messages": ["hello", "world"], "cost": 0.05}, turn=1)
        rec = c.records()[0]
        assert rec.data["messages"] == ["hello", "world"]
        assert rec.data["cost"] == pytest.approx(0.05)
    finally:
        p.unlink(missing_ok=True)


def test_records_empty_when_no_file():
    p = tmp_path_fn()
    c = Checkpointer(p)
    assert c.records() == []


def test_save_returns_record():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        rec = c.save({"k": "v"}, turn=3)
        assert isinstance(rec, CheckpointRecord)
        assert rec.turn == 3
        assert rec.data["k"] == "v"
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# auto turn increment
# ---------------------------------------------------------------------------

def test_auto_turn_starts_at_one():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        rec = c.save({"x": 1})
        assert rec.turn == 1
    finally:
        p.unlink(missing_ok=True)


def test_auto_turn_increments():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        r1 = c.save({"x": 1})
        r2 = c.save({"x": 2})
        r3 = c.save({"x": 3})
        assert r1.turn == 1
        assert r2.turn == 2
        assert r3.turn == 3
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# last_record / last_turn / turn_count
# ---------------------------------------------------------------------------

def test_last_record_none_when_empty():
    p = tmp_path_fn()
    c = Checkpointer(p)
    assert c.last_record is None


def test_last_record_returns_last():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        c.save({"n": 1}, turn=1)
        c.save({"n": 2}, turn=2)
        assert c.last_record.turn == 2
        assert c.last_record.data["n"] == 2
    finally:
        p.unlink(missing_ok=True)


def test_last_turn_zero_when_empty():
    p = tmp_path_fn()
    c = Checkpointer(p)
    assert c.last_turn == 0


def test_last_turn_matches_last_record():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        c.save({}, turn=7)
        assert c.last_turn == 7
    finally:
        p.unlink(missing_ok=True)


def test_turn_count_zero_when_empty():
    p = tmp_path_fn()
    c = Checkpointer(p)
    assert c.turn_count == 0


def test_turn_count_matches_saves():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        for _ in range(5):
            c.save({})
        assert c.turn_count == 5
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# meta: label and run_id
# ---------------------------------------------------------------------------

def test_label_in_meta():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p, label="research")
        rec = c.save({"x": 1})
        assert rec.meta["label"] == "research"
    finally:
        p.unlink(missing_ok=True)


def test_run_id_in_meta():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p, run_id="run-abc")
        rec = c.save({"x": 1})
        assert rec.meta["run_id"] == "run-abc"
    finally:
        p.unlink(missing_ok=True)


def test_no_label_no_meta_key():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        rec = c.save({"x": 1})
        assert "label" not in rec.meta
        assert "run_id" not in rec.meta
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# timestamp
# ---------------------------------------------------------------------------

def test_ts_is_positive_float():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        rec = c.save({})
        assert rec.ts > 0
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# file format (raw JSON lines)
# ---------------------------------------------------------------------------

def test_file_is_valid_jsonl():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        c.save({"a": 1}, turn=1)
        c.save({"b": 2}, turn=2)
        lines = [l for l in p.read_text().splitlines() if l.strip()]
        for line in lines:
            obj = json.loads(line)
            assert "turn" in obj
            assert "ts" in obj
            assert "data" in obj
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------

def test_clear_removes_file():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        c.save({})
        c.clear()
        assert not p.exists()
    finally:
        p.unlink(missing_ok=True)


def test_clear_resets_last_turn():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        c.save({}, turn=5)
        c.clear()
        assert c.last_turn == 0
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_invalid_json_raises():
    p = tmp_path_fn()
    p.write_text("not json\n")
    try:
        c = Checkpointer(p)
        with pytest.raises(CheckpointError, match="invalid checkpoint record"):
            c.records()
    finally:
        p.unlink(missing_ok=True)


def test_missing_turn_field_raises():
    p = tmp_path_fn()
    p.write_text('{"ts": 1.0, "data": {}}\n')
    try:
        c = Checkpointer(p)
        with pytest.raises(CheckpointError):
            c.records()
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# load_checkpoint convenience
# ---------------------------------------------------------------------------

def test_load_checkpoint_returns_records():
    p = tmp_path_fn()
    try:
        c = Checkpointer(p)
        c.save({"n": 1}, turn=1)
        c.save({"n": 2}, turn=2)
        recs = load_checkpoint(p)
        assert len(recs) == 2
        assert recs[1].data["n"] == 2
    finally:
        p.unlink(missing_ok=True)


def test_load_checkpoint_empty_file():
    p = tmp_path_fn()
    recs = load_checkpoint(p)
    assert recs == []


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------

def test_context_manager():
    p = tmp_path_fn()
    try:
        with Checkpointer(p, label="ctx") as c:
            c.save({"x": 42})
        assert load_checkpoint(p)[0].data["x"] == 42
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Resume pattern
# ---------------------------------------------------------------------------

def test_resume_from_last_turn():
    p = tmp_path_fn()
    try:
        # First run: save 3 turns then "crash"
        c1 = Checkpointer(p)
        for turn in range(1, 4):
            c1.save({"state": turn}, turn=turn)

        # Second run: resume from last_turn + 1
        c2 = Checkpointer(p)
        assert c2.last_turn == 3
        assert c2.last_record.data["state"] == 3
        start = c2.last_turn + 1
        assert start == 4
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Parent dir creation
# ---------------------------------------------------------------------------

def test_parent_dirs_created(tmp_path):
    nested = tmp_path / "a" / "b" / "run.jsonl"
    c = Checkpointer(nested)
    c.save({"x": 1})
    assert nested.exists()
