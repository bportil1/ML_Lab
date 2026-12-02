"""Atomic commit of native typed XML manifest bytes, without overwrites."""
from __future__ import annotations
import os
from pathlib import Path
import tempfile


def commit_immutable_manifest(destination: Path, payload: bytes) -> None:
    fd, temporary = tempfile.mkstemp(prefix='.typed-', suffix='.tmp', dir=destination.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != payload:
                raise ValueError('Existing typed manifest differs from expected content (integrity mismatch)')
    finally:
        os.unlink(temporary)
