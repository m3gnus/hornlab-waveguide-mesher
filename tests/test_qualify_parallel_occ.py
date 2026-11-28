"""The parallel-OCC qualification kit's verdict (scripts/qualify_parallel_occ.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "qualify_parallel_occ.py"


def _kit():
    spec = importlib.util.spec_from_file_location("qualify_parallel_occ", _PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _row(setting, parallel, **fields):
    return {"model": "step:a", "variant": "one-role", "shell": True, "setting": setting,
            "parallel": parallel, **fields}


CUT = {"planes": ["x0"], "route": "shell", "entities": "e", "groups": "g", "parentage": "p",
       "mesh": "m", "counts": [0, 2, 7, 6], "triangles": 10}


def test_runs_that_raised_never_count_as_matching():
    kit = _kit()
    rows = [_row("serial-r0", False, error="RuntimeError: no gmsh"),
            _row("parallel-t0-r0", True, error="RuntimeError: no gmsh")]
    result = kit.compare(rows)
    assert result["errors"] and result["identical"] == 0 and result["parallel_compared"] == 0


def test_a_setting_missing_a_run_is_reported():
    kit = _kit()
    rows = [_row("serial-r0", False, **CUT), {**_row("serial-r0", False, **CUT), "model": "step:b"},
            _row("parallel-t0-r0", True, **CUT)]
    result = kit.compare(rows)
    assert result["missing"] == {"parallel-t0-r0": 1}


def test_identical_cuts_count_as_geometry_and_refusals_do_not():
    kit = _kit()
    rows = [_row("serial-r0", False, **CUT), _row("parallel-t0-r0", True, **CUT),
            {**_row("serial-r0", False, refused="no"), "model": "step:b"},
            {**_row("parallel-t0-r0", True, refused="no"), "model": "step:b"}]
    result = kit.compare(rows)
    assert (result["compared"], result["identical"], result["geometry_compared"],
            result["parallel_compared"]) == (2, 2, 1, 2)
    assert not result["errors"] and not result["missing"] and not result["mismatches"]


def test_no_parallel_setting_is_refused(tmp_path):
    kit = _kit()
    code = kit.main(["--synthetic", "--threads", "", "--cpus", "", "--out", str(tmp_path / "q.json")])
    assert code == 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="CPU affinity: Linux here")
def test_a_cpu_limit_is_applied_on_linux():
    import os

    kit = _kit()
    before = os.sched_getaffinity(0)
    try:
        assert kit._limit_cpus(1) == 1
    finally:
        os.sched_setaffinity(0, before)
