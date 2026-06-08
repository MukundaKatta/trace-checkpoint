# trace-checkpoint

[![CI](https://github.com/MukundaKatta/trace-checkpoint/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/trace-checkpoint/actions/workflows/ci.yml)

Append-only JSONL checkpointing for LLM agent loops — crash and resume.

Zero dependencies. Python 3.10+. MIT.

## The problem

Long agent runs crash. API timeouts, OOM, keyboard interrupts, EC2 spot termination.
Without a checkpoint, you restart from scratch and re-pay for all the turns you already
completed.

`trace-checkpoint` writes one JSONL record per agent turn. On restart, you load the
last record and pick up from there.

## Install

```bash
pip install trace-checkpoint
```

## Save and resume

```python
from trace_checkpoint import Checkpointer

ckpt = Checkpointer("checkpoints/run.jsonl", label="research", run_id="run-001")

# Resume from the next turn (1 if no checkpoint exists, since last_turn is 0)
start_turn = ckpt.last_turn + 1

for turn in range(start_turn, 100):
    response = call_llm(messages)
    messages.append({"role": "assistant", "content": response.text})

    # Save state after each successful turn
    ckpt.save({"messages": messages, "turn": turn})

    if is_done(response):
        break
```

After a crash:

```python
ckpt = Checkpointer("checkpoints/run.jsonl")
last = ckpt.last_record
if last:
    messages = last.data["messages"]
    start_turn = last.turn + 1
    print(f"Resuming from turn {start_turn}")
```

## Auto turn numbering

If you don't pass `turn=`, the checkpointer auto-increments:

```python
ckpt = Checkpointer("run.jsonl")
ckpt.save({"x": 1})  # turn 1
ckpt.save({"x": 2})  # turn 2
ckpt.save({"x": 3})  # turn 3
```

## Context manager

```python
with Checkpointer("run.jsonl") as ckpt:
    for turn in range(start_turn, 50):
        response = call_llm(...)
        ckpt.save({"messages": messages})
```

## Checkpoint file format

Each record is a JSON line:

```json
{"turn":1,"ts":1716566401.2,"data":{"messages":[...]},"meta":{"label":"research","run_id":"run-001"}}
```

Human-readable, grep-able, recoverable with any JSON parser.

## API

### `Checkpointer(path, *, label="", run_id="")`

Create (or reopen) a checkpointer backed by `path`.

#### Methods

```python
ckpt.save(data, *, turn=None) -> CheckpointRecord
ckpt.records() -> list[CheckpointRecord]
ckpt.clear() -> None                # delete the checkpoint file (idempotent)
```

`save()` requires `data` to be a `dict` (the on-disk `data` field is always a
JSON object). Passing anything else raises `TypeError` and writes nothing, so a
bad call can't leave a corrupt record behind to be discovered on resume.

#### Properties

```python
ckpt.last_record  -> CheckpointRecord | None
ckpt.last_turn    -> int   # 0 if no records
ckpt.turn_count   -> int
```

### `CheckpointRecord`

```python
@dataclass
class CheckpointRecord:
    turn: int
    ts: float             # Unix timestamp
    data: dict            # your agent state
    meta: dict            # label, run_id, etc.
```

### `load_checkpoint(path) -> list[CheckpointRecord]`

Load all records without creating a `Checkpointer`.

### `CheckpointError`

Raised when the checkpoint file contains invalid JSON or is missing required
fields. The message includes the file path and the offending line number, e.g.
`checkpoints/run.jsonl:42: invalid checkpoint record: ...`.

## Development

The library has no runtime or test dependencies. Run the test suite with the
standard-library test runner:

```bash
python -m unittest discover -s tests
```

CI runs this on Python 3.10–3.13 via GitHub Actions (see
`.github/workflows/ci.yml`).

## License

MIT
