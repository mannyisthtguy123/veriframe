"""Pod-wide exclusion shared by Studio and CLI (including multiple server workers)."""
from contextlib import contextmanager
from pathlib import Path
import fcntl


@contextmanager
def production_lease():
    path = Path("workspace/.production.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another planning, editing or rendering job is active. Stop it first.") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
