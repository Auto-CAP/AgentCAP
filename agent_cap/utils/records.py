"""Reading and writing record files (JSONL logs, tables, results).

Run logs are the system of record: written once, append-only, never changed here.
Everything computed from them is derived data that can be rebuilt, so it is
written whole or not at all, and says which inputs it came from.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def read_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], List[int]]:
    """``(rows, damaged)``: the objects of a JSONL file, and the numbers of the lines that
    are not one. A writer killed mid-line leaves such a line; the caller decides whether
    that is acceptable, and never loses it silently."""
    rows, damaged = [], []
    with Path(path).open("r", encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = None
            if isinstance(row, dict):
                rows.append(row)
            else:
                damaged.append(n)
    return rows, damaged


def write_atomic(path: Path, chunks: Iterable[str]) -> None:
    """Write a file so that readers see the old content or the new, never a part of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.writelines(chunks)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)  # mkstemp makes the file private
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def sha256_files(*paths: Path) -> str:
    """One digest over the contents of the files, in order."""
    digest = hashlib.sha256()
    for path in paths:
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def provenance() -> Dict[str, Optional[str]]:
    """When, and with which commit of this repository, a derived file is made."""
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None  # installed without a checkout
    return {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "agentcap_commit": commit}


def quantile(values: Iterable[float], q: float) -> Optional[float]:
    """The value at rank ``q`` (0 to 1): 0.5 is the median, 0.95 what 1 in 20 exceeds."""
    ranked = sorted(values)
    return ranked[min(len(ranked) - 1, int(round(q * (len(ranked) - 1))))] if ranked else None


__all__ = ["provenance", "quantile", "read_jsonl", "sha256_files", "write_atomic"]
