#!/usr/bin/env python3
"""Qualify OCC's parallel booleans for the symmetry auto-cut: serial against parallel.

Runs ``auto_cut_occ_geometry`` on STEP models (and a built-in synthetic set)
once serially and again with ``Geometry.OCCParallel`` on, at several thread
settings and repeats, each setting in its own process, and compares the
results: every entity (tag, type, mass, box, boundary), the groups, the
parentage, and the bytes of a fixed-size surface mesh. Parallel booleans may
be enabled on a platform only when every comparison is identical there.

The mesher itself never enables parallel booleans; this script only measures.
See docs/parallel-occ-qualification.md for how to run it and read the result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PLANES_DEFAULT = "x0,y0"


# -- the worker: one setting, every model ------------------------------------


def _limit_cpus(count: int) -> int | None:
    """Restrict this process to ``count`` CPUs before OCC starts its thread
    pool. Returns the count applied, or None where the platform cannot."""
    if count <= 0:
        return None
    if hasattr(os, "sched_setaffinity"):  # Linux
        available = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(available[:count]))
        return len(os.sched_getaffinity(0))
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetProcessAffinityMask.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        kernel32.GetProcessAffinityMask.restype = wintypes.BOOL
        kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel32.GetProcessAffinityMask(handle, ctypes.byref(process_mask), ctypes.byref(system_mask)):
            return None
        # The first ``count`` CPUs this process may use, as on Linux.
        bits = [bit for bit in range(8 * ctypes.sizeof(ctypes.c_size_t)) if process_mask.value >> bit & 1]
        chosen = bits[:count]
        mask = sum(1 << bit for bit in chosen)
        if mask and kernel32.SetProcessAffinityMask(handle, mask):
            return len(chosen)
        return None
    return None  # macOS has no CPU affinity


def _synthetic_models() -> dict[str, Any]:
    """Small models built in OCC, so the kit runs without a STEP corpus."""
    import gmsh

    occ = gmsh.model.occ

    def box():
        occ.addBox(-40, -30, -20, 80, 60, 40)

    def bored_box():
        body = occ.addBox(-40, -30, 0, 80, 60, 50)
        bore = occ.addCylinder(0, 0, -1, 0, 0, 52, 6)
        occ.cut([(3, body)], [(3, bore)])

    def filleted_box():
        body = occ.addBox(-40, -30, -20, 80, 60, 40)
        occ.synchronize()
        occ.fillet([body], [abs(t) for _d, t in gmsh.model.getEntities(1)], [4.0])

    def conical_horn():
        # Axisymmetric: periodic faces with seams, as revolved horns have.
        outer = occ.addCone(0, 0, 0, 0, 0, 60, 14, 72)
        inner = occ.addCone(0, 0, -1, 0, 0, 62, 11, 70)
        occ.cut([(3, outer)], [(3, inner)])

    def open_shell():
        body = occ.addBox(-30, -20, 0, 60, 40, 25)
        bore = occ.addCylinder(0, 0, -1, 0, 0, 27, 8)
        occ.cut([(3, body)], [(3, bore)])
        occ.synchronize()
        top = max((t for _d, t in gmsh.model.getEntities(2)),
                  key=lambda t: sum(gmsh.model.getBoundingBox(2, t)[k] for k in (2, 5)))
        occ.remove(gmsh.model.getEntities(3), recursive=False)
        occ.remove([(2, top)], recursive=True)

    def touching_boxes():
        occ.addBox(-40, -30, -20, 80, 60, 20)
        occ.addBox(-40, -30, 0, 80, 60, 20)

    return {"box": box, "bored-box": bored_box, "filleted-box": filleted_box,
            "conical-horn": conical_horn, "open-shell": open_shell, "touching-boxes": touching_boxes}


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def _signature(result: Any, mesh_divisions: float) -> dict[str, Any]:
    import gmsh

    entities = []
    for dim in (3, 2, 1, 0):
        for _d, tag in gmsh.model.getEntities(dim):
            mass = round(gmsh.model.occ.getMass(dim, tag), 9) if dim else 0.0
            box = [round(v, 9) for v in gmsh.model.getBoundingBox(dim, tag)]
            boundary = ([t for _x, t in gmsh.model.getBoundary([(dim, tag)], combined=False, oriented=True)]
                        if dim else [])
            entities.append([dim, tag, gmsh.model.getType(dim, tag), mass, box, boundary])
    groups = [[g.name, list(g.selector.surface_tags)] for g in result.groups]
    parentage = {str(k): list(v) for k, v in sorted(result.parent_to_children.items())}
    bb = gmsh.model.getBoundingBox(-1, -1)
    diagonal = sum((bb[k + 3] - bb[k]) ** 2 for k in range(3)) ** 0.5
    gmsh.option.setNumber("General.NumThreads", 1)
    gmsh.option.setNumber("Mesh.MaxNumThreads2D", 1)
    gmsh.option.setNumber("Mesh.MeshSizeMax", diagonal / mesh_divisions)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
    gmsh.model.mesh.generate(2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cut.msh"
        gmsh.write(str(path))
        mesh_bytes = path.read_bytes()
    triangles = sum(len(tags) for etype, tags in zip(*gmsh.model.mesh.getElements(2)[:2]))
    return {"entities": _sha(entities), "groups": _sha(groups), "parentage": _sha(parentage),
            "mesh": hashlib.sha256(mesh_bytes).hexdigest()[:16], "counts": [
                len(gmsh.model.getEntities(d)) for d in (3, 2, 1, 0)], "triangles": int(triangles)}


def _run_one(source: str, build: Any, variant: str, planes: tuple[str, ...], shell: bool,
             parallel: bool, threads: int, mesh_divisions: float) -> dict[str, Any]:
    import gmsh

    from hornlab_mesher import OccSurfaceGroup, OccSurfaceRole, OccSurfaceSelector, auto_cut_occ_geometry

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        # Session-wide, as the WG mesher child would set it: the STEP import
        # and every boolean run with it.
        gmsh.option.setNumber("Geometry.OCCParallel", 1 if parallel else 0)
        gmsh.option.setNumber("General.NumThreads", threads)
        gmsh.model.add("qualify")
        t0 = time.perf_counter()
        if build is None:
            gmsh.model.occ.importShapes(source)
        else:
            build()
        gmsh.model.occ.synchronize()
        bb = gmsh.model.getBoundingBox(-1, -1)
        entities = gmsh.model.getEntities(3) or gmsh.model.getEntities(2)
        gmsh.model.occ.translate(entities, -0.5 * (bb[0] + bb[3]), -0.5 * (bb[1] + bb[4]), 0)
        gmsh.model.occ.synchronize()
        t_import = time.perf_counter() - t0
        surfaces = [t for _d, t in gmsh.model.getEntities(2)]
        if variant == "one-role":
            groups = [OccSurfaceGroup("all", OccSurfaceSelector(surfaces), OccSurfaceRole("opaque"))]
        else:
            low = min(surfaces, key=lambda t: gmsh.model.getBoundingBox(2, t)[2])
            groups = [OccSurfaceGroup("src", OccSurfaceSelector([low]), OccSurfaceRole("source")),
                      OccSurfaceGroup("rest", OccSurfaceSelector([t for t in surfaces if t != low]),
                                      OccSurfaceRole("rigid"))]
        t0 = time.perf_counter()
        try:
            result = auto_cut_occ_geometry(groups, planes=planes, shell_cut=shell)
        except RuntimeError as exc:
            return {"refused": str(exc)[:300], "t_import": t_import, "t_cut": time.perf_counter() - t0}
        t_cut = time.perf_counter() - t0
        t0 = time.perf_counter()
        signature = _signature(result, mesh_divisions)
        return {"planes": list(result.planes), "route": (result.report.get("cut") or {}).get("route"),
                **signature, "t_import": t_import, "t_cut": t_cut, "t_mesh": time.perf_counter() - t0}
    finally:
        gmsh.finalize()


def _expand(items: list[str]) -> list[str]:
    """STEP paths, with ``@file`` expanded to the paths it lists."""
    steps: list[str] = []
    for item in items:
        if item.startswith("@"):
            steps += [line.strip() for line in Path(item[1:]).read_text(encoding="utf-8").splitlines()
                      if line.strip()]
        else:
            steps.append(item)
    return steps


def _worker(args: argparse.Namespace) -> int:
    applied = _limit_cpus(args.cpus)
    if args.cpus > 0 and applied is None:
        # A setting named for a CPU limit must run under it, or not at all.
        print(f"cannot limit this process to {args.cpus} CPUs here", file=sys.stderr)
        return 3
    planes = tuple(p for p in args.planes.split(",") if p)
    models: list[tuple[str, str, Any]] = []
    if args.synthetic:
        models += [(f"synthetic:{name}", name, build) for name, build in _synthetic_models().items()]
    seen = set()
    for step in _expand(args.steps):
        key = f"step:{hashlib.sha256(Path(step).read_bytes()).hexdigest()[:12]}"
        if key not in seen:  # the same file listed twice runs once
            seen.add(key)
            models.append((key, step, None))
    with open(args.out, "a", encoding="utf-8") as handle:
        for key, source, build in models:
            for variant in args.variants.split(","):
                for shell in ([False, True] if args.shell == "both" else [args.shell == "on"]):
                    row = {"model": key, "variant": variant, "shell": shell, "setting": args.setting,
                           "parallel": args.parallel, "threads": args.threads, "cpus": applied,
                           "repeat": args.repeat}
                    try:
                        row.update(_run_one(source, build, variant, planes, shell, args.parallel,
                                            args.threads, args.mesh_divisions))
                    except Exception as exc:  # recorded, compared like any result
                        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
                    handle.flush()
    return 0


# -- the driver: every setting, then the comparison ---------------------------


COMPARED = ("planes", "route", "refused", "error", "entities", "groups", "parentage", "mesh", "counts",
            "triangles")


def _environment() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "machine": platform.machine(),
                            "python": platform.python_version(), "cpu_count": os.cpu_count()}
    try:
        import gmsh

        info["gmsh"] = gmsh.__version__
        gmsh.initialize()
        try:
            info["gmsh_build"] = gmsh.option.getString("General.BuildOptions")
        finally:
            gmsh.finalize()
        import importlib.metadata

        import hornlab_mesher

        try:
            info["hornlab_mesher"] = importlib.metadata.version("hornlab-waveguide-mesher")
        except importlib.metadata.PackageNotFoundError:
            info["hornlab_mesher"] = "not installed"
        source = Path(hornlab_mesher.__file__).resolve().parent
        commit = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=False)
        if commit.returncode == 0:
            info["hornlab_mesher_commit"] = commit.stdout.strip()
    except Exception as exc:
        info["environment_error"] = str(exc)
    return info


def _settings(threads: list[int], cpus: list[int], repeats: int) -> list[dict[str, Any]]:
    settings = [{"setting": f"serial-r{r}", "parallel": False, "threads": 1, "cpus": 0, "repeat": r}
                for r in range(2)]
    for t in threads:
        for r in range(repeats):
            settings.append({"setting": f"parallel-t{t}-r{r}", "parallel": True, "threads": t, "cpus": 0,
                             "repeat": r})
    for c in cpus:
        for r in range(repeats):
            settings.append({"setting": f"parallel-cpus{c}-r{r}", "parallel": True, "threads": 0, "cpus": c,
                             "repeat": r})
    return settings


def compare(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Every row against the first serial run of the same model/variant/shell
    setting. A run that raised is an error, never a match; a refused cut
    matches only a refusal and compares no geometry; a setting that lacks a
    run the reference has is missing."""
    reference: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        if row["setting"] == "serial-r0":
            reference[(row["model"], row["variant"], row["shell"])] = row
    compared = identical = geometry = parallel = 0
    errors = [{"model": r["model"], "setting": r["setting"], "error": r["error"]} for r in rows if "error" in r]
    mismatches = []
    speed: dict[str, list[float]] = {}
    seen: dict[str, set[tuple]] = {}
    for row in rows:
        key = (row["model"], row["variant"], row["shell"])
        seen.setdefault(row["setting"], set()).add(key)
        ref = reference.get(key)
        if ref is None:
            mismatches.append({"model": row["model"], "variant": row["variant"], "shell": row["shell"],
                               "setting": row["setting"], "fields": ["no serial reference"]})
            continue
        if row is ref or "error" in row or "error" in ref:
            continue
        compared += 1
        parallel += bool(row.get("parallel"))
        fields = [f for f in COMPARED if row.get(f) != ref.get(f)]
        if fields:
            mismatches.append({"model": row["model"], "variant": row["variant"], "shell": row["shell"],
                               "setting": row["setting"], "fields": fields})
        else:
            identical += 1
            geometry += "mesh" in row
        if "t_cut" in row and "t_cut" in ref and ref["t_cut"] > 0:
            speed.setdefault(row["setting"].rsplit("-r", 1)[0], []).append(row["t_cut"] / ref["t_cut"])
    missing = {setting: len(set(reference) - keys) for setting, keys in seen.items() if set(reference) - keys}
    ratio = {k: sorted(v)[len(v) // 2] for k, v in speed.items()}
    return {"compared": compared, "identical": identical, "geometry_compared": geometry,
            "parallel_compared": parallel, "errors": errors, "missing": missing,
            "refused_references": sum("refused" in r for r in reference.values()),
            "mismatches": mismatches, "median_cut_time_ratio_vs_serial": ratio,
            "references": len(reference)}


def _driver(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows_path = out.with_suffix(".rows.jsonl")
    if rows_path.exists():
        rows_path.unlink()
    steps = _expand(args.steps)
    if not steps and not args.synthetic:
        print("nothing to run: give STEP files (or @list) and/or --synthetic", file=sys.stderr)
        return 2
    threads = [int(t) for t in args.threads.split(",") if t]
    cpus = [int(c) for c in args.cpus.split(",") if c]
    if cpus and not (hasattr(os, "sched_setaffinity") or sys.platform == "win32"):
        print("note: CPU limits are not supported on this platform; skipped", file=sys.stderr)
        cpus = []
    settings = _settings(threads, cpus, args.repeats)
    if not any(setting["parallel"] for setting in settings):
        print("nothing to qualify: no parallel setting (give --threads or --cpus and --repeats >= 1)",
              file=sys.stderr)
        return 2
    # The workers read the STEP list from a file: a long corpus on the
    # command line can pass Windows' command-line limit.
    steps_path = out.with_suffix(".steps.txt")
    steps_path.write_text("".join(f"{step}\n" for step in steps), encoding="utf-8")
    started = time.time()
    for setting in settings:
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--out", str(rows_path),
                   "--setting", setting["setting"], "--threads", str(setting["threads"]),
                   "--cpus", str(setting["cpus"]), "--repeat", str(setting["repeat"]),
                   "--planes", args.planes, "--variants", args.variants, "--shell", args.shell,
                   "--mesh-divisions", str(args.mesh_divisions)]
        if setting["parallel"]:
            command.append("--parallel")
        if args.synthetic:
            command.append("--synthetic")
        if steps:
            command.append(f"@{steps_path}")
        print(f"[{time.time() - started:7.0f} s] {setting['setting']}", flush=True)
        code = subprocess.run(command, check=False).returncode
        if code:
            print(f"worker for {setting['setting']} exited with {code}", file=sys.stderr)
            return code
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {"environment": _environment(), "settings": [s["setting"] for s in settings],
               "models": len({r["model"] for r in rows}), "runs": len(rows), **compare(rows),
               "seconds": round(time.time() - started, 1)}
    serial_repeat = [m for m in summary["mismatches"] if m["setting"].startswith("serial")]
    summary["serial_repeatable"] = not serial_repeat
    share = summary["geometry_compared"] / summary["compared"] if summary["compared"] else 0.0
    summary["geometry_share"] = round(share, 3)
    summary["qualified"] = (summary["parallel_compared"] > 0 and not summary["mismatches"]
                            and not summary["errors"] and not summary["missing"]
                            and share >= args.min_geometry_share)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("models", "runs", "compared", "identical", "geometry_compared",
                                              "parallel_compared", "geometry_share", "serial_repeatable",
                                              "qualified", "median_cut_time_ratio_vs_serial", "seconds")},
                     indent=2))
    for error in summary["errors"][:20]:
        print("ERROR", json.dumps(error))
    for setting, count in summary["missing"].items():
        print("MISSING", setting, count)
    for mismatch in summary["mismatches"][:20]:
        print("MISMATCH", json.dumps(mismatch))
    return 0 if summary["qualified"] else 1


def _compare_files(paths: list[str]) -> int:
    """Compare the serial reference rows of runs made on different machines."""
    tables = []
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        tables.append({(r["model"], r["variant"], r["shell"]): r for r in rows if r["setting"] == "serial-r0"})
    keys = set(tables[0]).intersection(*tables[1:])
    same = [k for k in keys if all(all(t[k].get(f) == tables[0][k].get(f) for f in COMPARED) for t in tables[1:])]
    print(json.dumps({"serial_runs": {path: len(t) for path, t in zip(paths, tables)},
                      "common_runs": len(keys), "identical_across_files": len(same)}, indent=2))
    # A run one file lacks is not compared; name it rather than drop it silently.
    for path, table in zip(paths, tables):
        for key in sorted(set(table) - keys):
            print("ONLY IN", path, key)
    for key in sorted(set(keys) - set(same)):
        fields = sorted({f for t in tables[1:] for f in COMPARED if t[key].get(f) != tables[0][key].get(f)})
        print("DIFFERS", key, fields)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="*", help="STEP files, or @file listing one path per line")
    parser.add_argument("--out", default="parallel-occ-qualification.json",
                        help="summary JSON (rows go to <out>.rows.jsonl)")
    parser.add_argument("--synthetic", action="store_true", help="also run the built-in synthetic models")
    parser.add_argument("--threads", default="0,1,2,8",
                        help="General.NumThreads values for the parallel runs (0 = gmsh's default)")
    parser.add_argument("--cpus", default="1,2,4",
                        help="CPU limits for parallel runs, Linux and Windows only ('' to skip)")
    parser.add_argument("--repeats", type=int, default=3, help="repeats per parallel setting")
    parser.add_argument("--planes", default=PLANES_DEFAULT, help="planes the auto-cut may cut")
    parser.add_argument("--variants", default="one-role,two-roles", help="role layouts to run")
    parser.add_argument("--shell", choices=("off", "on", "both"), default="both",
                        help="the one-shell cut (shell_cut) for what is not cut as solids")
    parser.add_argument("--mesh-divisions", type=float, default=40.0,
                        help="surface mesh size = model diagonal / this")
    parser.add_argument("--min-geometry-share", type=float, default=0.8,
                        help="share of comparisons that must compare a cut's geometry (not a refusal)")
    parser.add_argument("--compare", nargs="+", metavar="ROWS",
                        help="compare the serial rows of runs from different machines, then exit")
    # Internal: one setting in its own process.
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--parallel", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--setting", default="", help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.compare:
        return _compare_files(args.compare)
    if args.worker:
        args.threads = int(args.threads)
        args.cpus = int(args.cpus)
        return _worker(args)
    return _driver(args)


if __name__ == "__main__":
    sys.exit(main())
