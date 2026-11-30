"""Replace artifacts only after their complete new contents are written."""

import json
import os
import tempfile
from contextlib import contextmanager
from itertools import islice
from pathlib import Path


@contextmanager
def atomic_open(path, *, mode="wb", encoding=None):
    """Yield a temporary stream, then close and atomically replace the destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode=mode,
            encoding=encoding,
            dir=path.parent,
            prefix=f".{path.name}-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            yield stream
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def atomic_write_text(path, content):
    atomic_write_chunks(path, (content,))


def atomic_write_chunks(path, chunks):
    """Replace a UTF-8 file after every chunk has been written successfully."""
    with atomic_open(path, mode="w", encoding="utf-8") as stream:
        for chunk in chunks:
            stream.write(chunk)


def iter_json_chunks(data):
    """Encode strict, indented JSON in batches, including the trailing newline."""
    chunks = json.JSONEncoder(indent=2, allow_nan=False).iterencode(data)
    # Indented grid reports emit one short token per cell. Group writes without
    # retaining the complete document or calling the stream for every cell.
    while batch := list(islice(chunks, 2048)):
        yield "".join(batch)
    yield "\n"


def atomic_write_json(path, data):
    """Stream a strict, indented JSON document before replacing the destination."""
    atomic_write_chunks(path, iter_json_chunks(data))
