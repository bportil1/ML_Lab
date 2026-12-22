"""In-process observations for explicitly launched ML_Lab workers.

Thread CPU time covers the worker thread only. Native pool threads and GPU
work are not attributed here. No hardware discovery or benchmark is performed.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import threading
import time


class JobObservations:
    def __init__(self):
        self._lock = threading.RLock()
        self._jobs = {}

    @contextmanager
    def worker(self, job_id, kind):
        started = time.monotonic()
        cpu = time.thread_time() if hasattr(time, "thread_time") else None
        with self._lock:
            self._jobs[(kind, job_id)] = {
                "job_id": job_id, "kind": kind, "worker_state": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "_started": started, "thread_cpu_seconds": None,
            }
        try:
            yield
        finally:
            with self._lock:
                row = self._jobs[(kind, job_id)]
                row["worker_state"] = "finished"
                row["elapsed_seconds"] = time.monotonic() - started
                if cpu is not None:
                    row["thread_cpu_seconds"] = max(0, time.thread_time() - cpu)

    def snapshots(self):
        with self._lock:
            rows = []
            for row in self._jobs.values():
                copy = {key: value for key, value in row.items() if key != "_started"}
                if row["worker_state"] == "running":
                    copy["elapsed_seconds"] = time.monotonic() - row["_started"]
                rows.append(copy)
        return sorted(rows, key=lambda row: row["started_at"], reverse=True)
