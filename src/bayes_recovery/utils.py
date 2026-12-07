"""Small helpers shared by all modules: stable hashing and atomic JSON files."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


def stable_hash(*parts) -> str:
    """SHA-256 of a canonical JSON encoding.

    Used for fault random numbers, tool groups, cache keys and file names, so every run with the
    same inputs reproduces the same draws regardless of worker scheduling.
    """
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj) -> None:
    """Write JSON atomically (temporary file + rename) so interrupted runs never leave partial files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as handle:
        json.dump(obj, handle, ensure_ascii=False, allow_nan=False)
        tmp = handle.name
    os.replace(tmp, path)
