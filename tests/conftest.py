"""Allow a complete collection without writing prohibited synthetic artifacts."""
import pytest


def pytest_addoption(parser):
    parser.addoption("--mock-session-only", action="store_true", help="Skip earlier tiny model optimization/generation tests")
    parser.addoption("--cpu-synthetic-only", action="store_true", help="Skip legacy model execution tests")
    parser.addoption("--no-artifact-files", action="store_true",
                     help="Skip legacy data tests that write synthetic media/pickles/text")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--mock-session-only"):
        for item in items:
            if item.path.name in ("test_phase2.py", "test_peft_compat.py"):
                item.add_marker(pytest.mark.skip(reason="--mock-session-only: no model optimization/generation"))
    if config.getoption("--cpu-synthetic-only"):
        for item in items:
            if item.path.name == "test_peft_compat.py" or item.name == "test_gpu_smoke_opt_in":
                item.add_marker(pytest.mark.skip(reason="--cpu-synthetic-only: no model execution"))
    if not config.getoption("--no-artifact-files"):
        return
    binary_modules = {"test_compare_poses.py", "test_check_poses.py", "test_extract.py",
                      "test_overlay.py", "test_frame_cap.py", "test_stats.py",
                      "test_references.py"}
    for item in items:
        # Read-only manifest/leakage tests and in-memory eval tests still run.
        writes_binary = item.path.name in binary_modules
        writes_binary |= item.path.name == "test_shard.py" and "tmp_path" in item.fixturenames
        writes_text = item.path.name == "test_edge_flags.py" and "tmp_path" in item.fixturenames
        if writes_binary or writes_text:
            item.add_marker(pytest.mark.skip(reason="--no-artifact-files: legacy synthetic artifact writer"))
