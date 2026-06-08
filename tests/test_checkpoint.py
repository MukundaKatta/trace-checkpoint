"""Tests for trace-checkpoint.

These tests use only the Python standard library (``unittest``) so they run
without any third-party dependencies::

    python3 -m unittest discover -s tests
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from trace_checkpoint import (  # noqa: E402
    Checkpointer,
    CheckpointError,
    CheckpointRecord,
    load_checkpoint,
)


class CheckpointTestCase(unittest.TestCase):
    """Base test case that provides a fresh temp checkpoint path per test."""

    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "run.jsonl"

    def tearDown(self) -> None:
        self._dir.cleanup()


# ---------------------------------------------------------------------------
# save / records
# ---------------------------------------------------------------------------

class TestSaveAndRecords(CheckpointTestCase):
    def test_save_creates_file(self):
        c = Checkpointer(self.path)
        c.save({"msg": "hello"}, turn=1)
        self.assertTrue(self.path.exists())

    def test_save_appends(self):
        c = Checkpointer(self.path)
        c.save({"x": 1}, turn=1)
        c.save({"x": 2}, turn=2)
        self.assertEqual(len(c.records()), 2)

    def test_records_turn_numbers(self):
        c = Checkpointer(self.path)
        c.save({"a": 1}, turn=1)
        c.save({"a": 2}, turn=2)
        recs = c.records()
        self.assertEqual(recs[0].turn, 1)
        self.assertEqual(recs[1].turn, 2)

    def test_records_data_preserved(self):
        c = Checkpointer(self.path)
        c.save({"messages": ["hello", "world"], "cost": 0.05}, turn=1)
        rec = c.records()[0]
        self.assertEqual(rec.data["messages"], ["hello", "world"])
        self.assertAlmostEqual(rec.data["cost"], 0.05)

    def test_records_empty_when_no_file(self):
        c = Checkpointer(self.path)
        self.assertEqual(c.records(), [])

    def test_save_returns_record(self):
        c = Checkpointer(self.path)
        rec = c.save({"k": "v"}, turn=3)
        self.assertIsInstance(rec, CheckpointRecord)
        self.assertEqual(rec.turn, 3)
        self.assertEqual(rec.data["k"], "v")

    def test_save_rejects_non_dict_data(self):
        c = Checkpointer(self.path)
        with self.assertRaises(TypeError):
            c.save(["not", "a", "dict"])  # type: ignore[arg-type]
        # A rejected save must not create a partial file.
        self.assertFalse(self.path.exists())

    def test_blank_lines_are_skipped(self):
        c = Checkpointer(self.path)
        c.save({"x": 1}, turn=1)
        # Inject blank lines around the record.
        existing = self.path.read_text(encoding="utf-8")
        self.path.write_text("\n" + existing + "\n  \n", encoding="utf-8")
        recs = c.records()
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].turn, 1)


# ---------------------------------------------------------------------------
# auto turn increment
# ---------------------------------------------------------------------------

class TestAutoTurn(CheckpointTestCase):
    def test_auto_turn_starts_at_one(self):
        c = Checkpointer(self.path)
        rec = c.save({"x": 1})
        self.assertEqual(rec.turn, 1)

    def test_auto_turn_increments(self):
        c = Checkpointer(self.path)
        r1 = c.save({"x": 1})
        r2 = c.save({"x": 2})
        r3 = c.save({"x": 3})
        self.assertEqual(r1.turn, 1)
        self.assertEqual(r2.turn, 2)
        self.assertEqual(r3.turn, 3)

    def test_auto_turn_continues_after_reopen(self):
        c1 = Checkpointer(self.path)
        c1.save({"x": 1})
        c1.save({"x": 2})
        # Reopen and keep going without passing an explicit turn.
        c2 = Checkpointer(self.path)
        rec = c2.save({"x": 3})
        self.assertEqual(rec.turn, 3)


# ---------------------------------------------------------------------------
# last_record / last_turn / turn_count
# ---------------------------------------------------------------------------

class TestProperties(CheckpointTestCase):
    def test_last_record_none_when_empty(self):
        c = Checkpointer(self.path)
        self.assertIsNone(c.last_record)

    def test_last_record_returns_last(self):
        c = Checkpointer(self.path)
        c.save({"n": 1}, turn=1)
        c.save({"n": 2}, turn=2)
        self.assertEqual(c.last_record.turn, 2)
        self.assertEqual(c.last_record.data["n"], 2)

    def test_last_turn_zero_when_empty(self):
        c = Checkpointer(self.path)
        self.assertEqual(c.last_turn, 0)

    def test_last_turn_matches_last_record(self):
        c = Checkpointer(self.path)
        c.save({}, turn=7)
        self.assertEqual(c.last_turn, 7)

    def test_turn_count_zero_when_empty(self):
        c = Checkpointer(self.path)
        self.assertEqual(c.turn_count, 0)

    def test_turn_count_matches_saves(self):
        c = Checkpointer(self.path)
        for _ in range(5):
            c.save({})
        self.assertEqual(c.turn_count, 5)

    def test_path_property(self):
        c = Checkpointer(self.path)
        self.assertEqual(c.path, Path(self.path))


# ---------------------------------------------------------------------------
# meta: label and run_id
# ---------------------------------------------------------------------------

class TestMeta(CheckpointTestCase):
    def test_label_in_meta(self):
        c = Checkpointer(self.path, label="research")
        rec = c.save({"x": 1})
        self.assertEqual(rec.meta["label"], "research")

    def test_run_id_in_meta(self):
        c = Checkpointer(self.path, run_id="run-abc")
        rec = c.save({"x": 1})
        self.assertEqual(rec.meta["run_id"], "run-abc")

    def test_no_label_no_meta_key(self):
        c = Checkpointer(self.path)
        rec = c.save({"x": 1})
        self.assertNotIn("label", rec.meta)
        self.assertNotIn("run_id", rec.meta)

    def test_meta_persists_to_file(self):
        c = Checkpointer(self.path, label="research", run_id="run-001")
        c.save({"x": 1})
        rec = load_checkpoint(self.path)[0]
        self.assertEqual(rec.meta["label"], "research")
        self.assertEqual(rec.meta["run_id"], "run-001")


# ---------------------------------------------------------------------------
# timestamp
# ---------------------------------------------------------------------------

class TestTimestamp(CheckpointTestCase):
    def test_ts_is_positive_float(self):
        c = Checkpointer(self.path)
        rec = c.save({})
        self.assertIsInstance(rec.ts, float)
        self.assertGreater(rec.ts, 0)


# ---------------------------------------------------------------------------
# file format (raw JSON lines)
# ---------------------------------------------------------------------------

class TestFileFormat(CheckpointTestCase):
    def test_file_is_valid_jsonl(self):
        c = Checkpointer(self.path)
        c.save({"a": 1}, turn=1)
        c.save({"b": 2}, turn=2)
        lines = [l for l in self.path.read_text().splitlines() if l.strip()]
        self.assertEqual(len(lines), 2)
        for line in lines:
            obj = json.loads(line)
            self.assertIn("turn", obj)
            self.assertIn("ts", obj)
            self.assertIn("data", obj)

    def test_record_round_trip(self):
        rec = CheckpointRecord(turn=4, ts=1.5, data={"k": "v"}, meta={"m": 1})
        restored = CheckpointRecord.from_dict(rec.to_dict())
        self.assertEqual(restored, rec)


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------

class TestClear(CheckpointTestCase):
    def test_clear_removes_file(self):
        c = Checkpointer(self.path)
        c.save({})
        c.clear()
        self.assertFalse(self.path.exists())

    def test_clear_resets_last_turn(self):
        c = Checkpointer(self.path)
        c.save({}, turn=5)
        c.clear()
        self.assertEqual(c.last_turn, 0)

    def test_clear_is_idempotent(self):
        c = Checkpointer(self.path)
        # Clearing a checkpoint that was never written must not raise.
        c.clear()
        c.clear()
        self.assertFalse(self.path.exists())


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling(CheckpointTestCase):
    def test_invalid_json_raises(self):
        self.path.write_text("not json\n")
        c = Checkpointer(self.path)
        with self.assertRaises(CheckpointError) as ctx:
            c.records()
        self.assertIn("invalid checkpoint record", str(ctx.exception))

    def test_missing_turn_field_raises(self):
        self.path.write_text('{"ts": 1.0, "data": {}}\n')
        c = Checkpointer(self.path)
        with self.assertRaises(CheckpointError):
            c.records()

    def test_error_message_includes_line_number(self):
        self.path.write_text('{"turn": 1, "ts": 1.0, "data": {}}\nbroken\n')
        c = Checkpointer(self.path)
        with self.assertRaises(CheckpointError) as ctx:
            c.records()
        # The bad record is on line 2.
        self.assertIn(":2:", str(ctx.exception))


# ---------------------------------------------------------------------------
# load_checkpoint convenience
# ---------------------------------------------------------------------------

class TestLoadCheckpoint(CheckpointTestCase):
    def test_load_checkpoint_returns_records(self):
        c = Checkpointer(self.path)
        c.save({"n": 1}, turn=1)
        c.save({"n": 2}, turn=2)
        recs = load_checkpoint(self.path)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[1].data["n"], 2)

    def test_load_checkpoint_empty_file(self):
        self.assertEqual(load_checkpoint(self.path), [])


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------

class TestContextManager(CheckpointTestCase):
    def test_context_manager(self):
        with Checkpointer(self.path, label="ctx") as c:
            c.save({"x": 42})
        self.assertEqual(load_checkpoint(self.path)[0].data["x"], 42)

    def test_context_manager_returns_self(self):
        c = Checkpointer(self.path)
        with c as entered:
            self.assertIs(entered, c)


# ---------------------------------------------------------------------------
# Resume pattern
# ---------------------------------------------------------------------------

class TestResume(CheckpointTestCase):
    def test_resume_from_last_turn(self):
        # First run: save 3 turns then "crash".
        c1 = Checkpointer(self.path)
        for turn in range(1, 4):
            c1.save({"state": turn}, turn=turn)

        # Second run: resume from last_turn + 1.
        c2 = Checkpointer(self.path)
        self.assertEqual(c2.last_turn, 3)
        self.assertEqual(c2.last_record.data["state"], 3)
        self.assertEqual(c2.last_turn + 1, 4)


# ---------------------------------------------------------------------------
# Parent dir creation
# ---------------------------------------------------------------------------

class TestParentDirs(CheckpointTestCase):
    def test_parent_dirs_created(self):
        nested = Path(self._dir.name) / "a" / "b" / "run.jsonl"
        c = Checkpointer(nested)
        c.save({"x": 1})
        self.assertTrue(nested.exists())


if __name__ == "__main__":
    unittest.main()
