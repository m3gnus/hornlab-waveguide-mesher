"""Exercise legacy/default-object identity on every successful FREEFORM fixture.

This observes the normal fixture builds in test_freeform_* and test_surface_fit,
so new fixtures automatically join the gate without a second fixture catalog.
"""
from __future__ import annotations

import inspect
from collections.abc import Mapping
from contextlib import contextmanager

import numpy as np
import pytest


@pytest.fixture(scope="module", autouse=True)
def sparse_deviation_report(request):
    """Sample few facets for the report on how far a mesh sits from its CAD.

    Every build ends with this measurement. It cannot change the mesh or fail
    the build, but at the default 256 facets it costs more than the meshing on
    a typical test horn. A module that reads the report sets
    ``READS_DEVIATION_REPORT = True`` and gets the default. An explicit budget
    is always kept.
    """
    if getattr(request.module, "READS_DEVIATION_REPORT", False):
        yield
        return
    from hornlab_mesher import mesher, tessellation

    default = inspect.signature(mesher.build_mesh_with_info).parameters[
        "surface_deviation_triangle_budget"].default
    observe = tessellation.observe_surface_deviation

    def sparse(gmsh, *, triangle_budget):
        return observe(gmsh, triangle_budget=4 if triangle_budget == default else triangle_budget)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tessellation, "observe_surface_deviation", sparse)
        yield


@pytest.fixture
def inspect_built_mesh(monkeypatch):
    """Inspect the raw build while its operation-owned Gmsh model is current."""
    from hornlab_mesher import mesher

    @contextmanager
    def inspect(check):
        original = mesher._postprocess_mesh
        calls = 0

        def postprocess(*args, **kwargs):
            nonlocal calls
            info = original(*args, **kwargs)
            check()
            calls += 1
            return info

        with monkeypatch.context() as patch:
            patch.setattr(mesher, "_postprocess_mesh", postprocess)
            yield
        assert calls == 1, "the built mesh inspection must run exactly once"

    return inspect


@pytest.fixture(autouse=True)
def legacy_gate_all_existing_freeform_fixtures(request, monkeypatch):
    if not (request.node.path.name.startswith("test_freeform_") or
            request.node.path.name == "test_surface_fit.py"):
        return
    from hornlab_mesher import freeform

    original_key = freeform._freeform_cache_key
    original_store = freeform._cache_store
    definitions = {}
    checking = False

    def remember(params):
        key = original_key(params)
        if not checking:
            definitions[key] = params
        return key

    def check(key, geometry):
        nonlocal checking
        original_store(key, geometry)
        if checking or key not in definitions:
            return
        params = definitions[key]
        if any(freeform._parse_anchors(params[k], p).extended
               for k, p in (("profileH", "H"), ("profileV", "V"))):
            return
        checking = True
        try:
            # These validated inputs may contain immutable maps; only copy the
            # profile blocks that are rewritten, leaving callable morphs intact.
            converted = dict(params)
            for name in ("profileH", "profileV"):
                converted[name] = dict(params[name])
                converted[name]["points"] = [
                    dict(row) if isinstance(row, Mapping) else
                    {"z": row[0], "r": row[1], "join": "smooth",
                     **({"angleDeg": row[2]} if len(row) == 3 else {})}
                    for row in params[name]["points"]]
            other = freeform.build_freeform_geometry(converted)
            assert type(other._profile_h) is freeform._PlaneSpline
            assert type(other._profile_v) is freeform._PlaneSpline
            z = np.linspace(geometry._profile_h.anchors[0, 0],
                            geometry._profile_h.anchors[-1, 0], 2001)
            for old, new in zip(geometry.evaluate_radii(z), other.evaluate_radii(z)):
                assert (old == new).all(), request.node.nodeid
            assert geometry.report() == other.report(), request.node.nodeid
        finally:
            checking = False

    monkeypatch.setattr(freeform, "_freeform_cache_key", remember)
    monkeypatch.setattr(freeform, "_cache_store", check)
