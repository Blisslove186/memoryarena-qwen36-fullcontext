import gzip
import json
import os
import uuid
from datetime import datetime, timezone


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with part.open("x", encoding="utf8", errors="backslashreplace") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(part, path)


def event(directory, kind, *, filename="trace.jsonl.gz", **fields):
    record = {"time": datetime.now(timezone.utc).isoformat(), "kind": kind, **fields}
    # One gzip member per event; completed steps remain readable after an interruption.
    with (directory / filename).open("ab") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=2) as gz:
            gz.write(
                (
                    json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                ).encode("utf-8", errors="backslashreplace")
            )
        stream.flush()
        os.fsync(stream.fileno())
