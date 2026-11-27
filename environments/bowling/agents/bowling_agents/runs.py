"""A training run's folder: metrics, status and files that survive a crash."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

STOP_REQUEST = "stop-request"  # An empty file with this name asks a run to save and stop.


def replace_with_retry(source, target):
    """Replace a file atomically, tolerating a reader briefly holding it open on Windows."""
    for attempt in range(8):
        try:
            Path(source).replace(target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(0.02 * 2**attempt, 0.5))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    replace_with_retry(temporary, path)


def atomic_copy(source, target):
    target = Path(target)
    temporary = target.with_name(target.name + ".pending")
    shutil.copyfile(source, temporary)
    replace_with_retry(temporary, target)


def write_status(path, value):
    """A status file that cannot be written must not stop training."""
    try:
        atomic_json(path, value)
    except OSError as exc:
        print(f"Warning: could not update {path}: {exc}", file=sys.stderr, flush=True)


@contextmanager
def run_lock(output):
    """Keep two processes from writing the same run; a crash releases the lock."""
    with (Path(output) / "run.lock").open("a+b") as lock:
        if lock.seek(0, os.SEEK_END) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is already using {output}") from exc
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    result = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            # An interrupted final record is not complete yet.
    return result


def flat_metrics(row):
    values = {key: row[key] for key in ("step", "seconds")}
    for group in ("validation", "training"):
        values.update({f"{group}.{key}": value for key, value in row[group].items()})
    return values


def write_metrics(output, row):
    """Append one validation to ``history.jsonl`` (everything) and ``metrics.csv`` (a table)."""
    output = Path(output)
    with (output / "history.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(row) + "\n")
    path = output / "metrics.csv"
    values = flat_metrics(row)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values))
        if needs_header:
            writer.writeheader()
        writer.writerow(values)


def recover_metrics(output, step):
    """After resuming at ``step``, set aside rows written after it so they are not repeated."""
    output = Path(output)
    for name in ("history.jsonl", "validation-episodes.jsonl"):
        path = output / name
        rows = read_jsonl(path)
        kept = [row for row in rows if row["step"] <= step]
        discarded = [row for row in rows if row["step"] > step]
        if discarded:
            archive = output / f"recovery-after-{step}-{name}"
            with archive.open("a", encoding="utf-8") as stream:
                stream.writelines(json.dumps(row) + "\n" for row in discarded)
        temporary = path.with_name(name + ".pending")
        temporary.write_text("".join(json.dumps(row) + "\n" for row in kept), encoding="utf-8")
        replace_with_retry(temporary, path)
    rows = read_jsonl(output / "history.jsonl")
    temporary = output / "metrics.csv.pending"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(flat_metrics(rows[0])))
            writer.writeheader()
            writer.writerows(flat_metrics(row) for row in rows)
    replace_with_retry(temporary, output / "metrics.csv")
