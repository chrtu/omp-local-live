"""status.json in the state dir: which overrides revision the bridge runs on, and the last failure. The bridge writes
it; the MCP server reads it. Imports nothing heavy, so both sides can use it."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path

STATUS_FILE = "status.json"
STATUS_MAX_BYTES = 64 * 1024


def read_status(directory: Path) -> dict | None:
    """The bridge's status.json; None before the bridge first writes it, when it is not a small regular file, or when
    it is nested too deeply to parse.

    O_NOFOLLOW and O_NONBLOCK keep a symlink or FIFO from blocking or redirecting the read.
    """
    try:
        fd = os.open(directory / STATUS_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return None
            raw = f.read(STATUS_MAX_BYTES + 1)
        status = json.loads(raw.decode("utf-8")) if len(raw) <= STATUS_MAX_BYTES else None
    except (OSError, ValueError, RecursionError):
        return None
    return status if isinstance(status, dict) else None


def write_status(directory: Path, status: dict) -> None:
    """Replaces status.json atomically. Each write has its own temp file (mkstemp is 0600), so writers never collide."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=STATUS_FILE, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp, directory / STATUS_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
