"""Explicit file selection, immutable checkpoints, and independent input binding."""
from pathlib import Path
import pytest

from ml_lab.artifacts.workbench import state, update, transform_input


def test_selection_binding_and_branching(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text("x\n1\n")
    second.write_text("x\n2\n")
    instance = "test-instance"
    update(tmp_path, instance, "select", path="first.csv")
    update(tmp_path, instance, "bind")
    root = update(tmp_path, instance, "checkpoint", label="Baseline")["checkpoints"][0]
    update(tmp_path, instance, "select", path="second.csv")
    assert transform_input(tmp_path, instance) == first
    update(tmp_path, instance, "select", checkpoint_id=root["id"])
    branches = update(tmp_path, instance, "checkpoint", label="Branch")["checkpoints"]
    assert any(c["parent_id"] == root["id"] for c in branches)
    first.write_text("x\n3\n")
    with pytest.raises(ValueError, match="changed"):
        transform_input(tmp_path, instance)
    assert (tmp_path / root["path"]).read_text() == "x\n1\n"


def test_project_boundary_and_instance_isolation(tmp_path):
    (tmp_path / "a.csv").write_text("x\n1\n")
    update(tmp_path, "one", "select", path="a.csv")
    assert not state(tmp_path, "two")["selection"]
    with pytest.raises(ValueError):
        update(tmp_path, "one", "select", path="../outside.csv")
