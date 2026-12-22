from ml_lab.ui.job_observation import JobObservations


def test_observation_lifecycle_and_scope():
    jobs = JobObservations()
    other = JobObservations()
    with jobs.worker("one", "training"):
        row = jobs.snapshots()[0]
        assert row["worker_state"] == "running"
        assert row["elapsed_seconds"] >= 0
        assert row["thread_cpu_seconds"] is None
        assert not other.snapshots()
    row = jobs.snapshots()[0]
    assert row["worker_state"] == "finished"
    assert row["elapsed_seconds"] >= 0
    assert row["thread_cpu_seconds"] is None or row["thread_cpu_seconds"] >= 0


def test_failure_still_finishes_observation():
    jobs = JobObservations()
    try:
        with jobs.worker("two", "profile"):
            raise RuntimeError("test")
    except RuntimeError:
        pass
    assert jobs.snapshots()[0]["worker_state"] == "finished"
