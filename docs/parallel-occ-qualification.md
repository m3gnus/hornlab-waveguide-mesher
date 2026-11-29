# Parallel OCC booleans: qualification kit

The symmetry auto-cut (`auto_cut_occ_geometry`) runs its OCC booleans serially. OCC can
run them in parallel (`Geometry.OCCParallel = 1`), which made the slow cut families two
to three times faster on one Mac, but the mesher does not enable it, and the WG mesher
child enables it only on platforms listed as qualified (none so far). A platform
qualifies when parallel booleans give exactly the serial result there: every entity,
tag, group, parentage claim and mesh byte, across thread settings and repeats.

`scripts/qualify_parallel_occ.py` measures that. It does not change any default.

## What it does

For every model (STEP files you give it, plus a built-in synthetic set with
`--synthetic`), role layout (`one-role`, `two-roles`) and shell-cut setting (`shell_cut` on and off), it
runs `auto_cut_occ_geometry` (planes `x0,y0` by default) and records:

- the cut planes, cut route, refusal or error;
- every entity of the cut model: tag, type, mass, box and oriented boundary (hashed);
- each group's surface tags and the parent-to-children map (hashed);
- the bytes of a surface mesh of the cut model at a fixed size (diagonal / 40, meshed
  with one thread, so only the booleans can differ);
- import, cut and mesh times.

Each setting runs in its own process, because OCC sizes its thread pool once per
process. The settings are:

| setting | `Geometry.OCCParallel` | varies |
|---|---|---|
| `serial-r0`, `serial-r1` | 0 | none (r1 shows the serial run is repeatable) |
| `parallel-t<N>-r<k>` | 1 | gmsh `General.NumThreads` = N (0 = gmsh default), k repeats |
| `parallel-cpus<N>-r<k>` | 1 | the process is limited to N CPUs (Linux, Windows) |

`Geometry.OCCParallel` is set for the whole session before the import, as the WG child
would set it. Every row is compared field by field with `serial-r0` of the same model,
layout and shell-cut setting.

## How to run

Use the Python environment WG uses (the same gmsh and mesher versions as the build to be
qualified). From the mesher checkout:

```
python scripts/qualify_parallel_occ.py --synthetic @corpus.txt --out results/<platform>.json
```

- `@corpus.txt` lists STEP files, one path per line (the real-return corpus; it is not
  in this repository). STEP paths may also be given directly. Without STEPs, use
  `--synthetic` alone (a smoke test, not a qualification).
- Defaults: `--threads 0,1,2,8`, `--cpus 1,2,4` (ignored on macOS, which has no CPU
  affinity), `--repeats 3`, `--shell both`, `--variants one-role,two-roles`.
  A shorter run: `--threads 0,8 --cpus "" --repeats 2 --shell on`.
- It is a heavy job (on the shared Mac it goes through the compute broker): runs =
  models x layouts x shell settings x (2 + repeats x (threads + cpus)). With the
  defaults and about 75 STEPs that is several hours; the shorter run above is about
  25 minutes on an M-series Mac.
- macOS, Linux and Windows run the same command (Windows: `py -3 scripts\qualify_parallel_occ.py ...`).

## Reading the result

The driver prints a summary and writes `<out>` (summary JSON), `<out minus .json>.rows.jsonl`
(every run) and `.steps.txt` (the STEP list the workers read). Exit code 0 means qualified, which
needs all of:

- at least one parallel run compared, and every parallel and repeated serial run identical to
  `serial-r0` (`MISMATCH` lines list the differing fields: `entities`, `mesh`, `route`, ...);
- no run that raised (`ERROR` lines; an unreadable STEP is an error too, so give readable files);
- every setting ran every model of the reference (`MISSING` lines);
- at least `--min-geometry-share` (default 0.8) of the comparisons compared a cut's geometry
  (a refused cut matches only a refusal and compares nothing).

`serial_repeatable: false` means the serial cut itself is not repeatable on that machine, which
voids the comparison. `median_cut_time_ratio_vs_serial` gives the speed-up per setting (below 1 is
faster). A CPU limit the platform cannot apply stops that worker (exit 3) instead of running
unlimited under the limit's name. The summary records the gmsh build and the mesher's version and
commit.

To compare platforms with each other (not needed for qualification; serial results may
legitimately differ between platforms):

```
python scripts/qualify_parallel_occ.py --compare mac.rows.jsonl linux.rows.jsonl windows.rows.jsonl
```

It compares the `serial-r0` rows each file shares (`DIFFERS` lines name the fields) and lists
with `ONLY IN` the runs only some files have; give every machine the same inputs. A STEP model
is keyed by its bytes, so a copy with other line endings counts as a different model.

## Enabling it

Only after the kit passes on each platform's CI-equivalent machine with the gmsh and OCC
build WG ships, add that platform to WG's `_OCC_PARALLEL_QUALIFIED_PLATFORMS`
(`server/cadlink/intake/child_main.py`). That changes how imported meshes are built on
that platform, so it also needs a `meshing_semantics` entry and a decision on replays of
earlier packages (they were built serially).
