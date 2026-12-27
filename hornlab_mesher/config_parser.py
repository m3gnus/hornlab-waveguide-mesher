from __future__ import annotations

from .errors import ConfigError, UserRefusal, ath_refusal, join_ath_refusals

import ast
import json
import logging
import math
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal, InvalidOperation
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Mapping
from .throat_stretch import canonical_stretch_params, validate_stretch_composition, stretch_coefficients
from .text_import import TEXT_IMPORT_VERSION_KEY, TEXT_IMPORT_VERSION, TEXT_IMPORT_V1, TEXT_IMPORT_V2, TEXT_IMPORT_V3, TEXT_IMPORT_V4, TEXT_IMPORT_V5, text_import_at_least, text_uses_import_geometry, text_geometry_version
from .text_import import ATH_AXIAL_RULE_KEY, ATH_AXIAL_LEGACY, ath_axial_sampling_rule, ath_throat_extension_segments
from .profile_common import eval_param

import numpy as np

try:  # pragma: no cover - exercised only on Python 3.10
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


logger = logging.getLogger(__name__)




ATH_LF_BLOCKS = frozenset({"LFSource.A", "LFSource.B", "LFSource.Below"})
ATH_LF_MEMBERS = frozenset({"Radius", "Spacing", "Resolution", "DrivingWeight", "SID"})
ATH_ENCLOSURE_LF_KEYS = frozenset(
    {"Dim", *ATH_LF_BLOCKS}
    | {f"{block}.{key}" for block in ATH_LF_BLOCKS for key in ATH_LF_MEMBERS}
)


def ath_enclosure_dim(value):
    """Four overall side distances; no width/height/depth interpretation."""
    parts = str(value).split(",")
    try:
        values = tuple(float(part) for part in parts)
    except (ValueError, OverflowError) as exc:
        raise ath_refusal("Mesh.Enclosure.Dim must contain four positive finite distances (+X, +Y, -X, -Y)") from exc
    if len(values) != 4 or any(not np.isfinite(v) or v <= 0 for v in values):
        raise ath_refusal("Mesh.Enclosure.Dim must contain four positive finite distances (+X, +Y, -X, -Y)")
    return values


def ath_enclosure_sources(items, *, quadrants=None):
    """Read LF metadata once for the ATH parser and WG's existing importer.

    Rows have no identity: WG's open migration owns UUIDs. Notes use WG's
    existing (key, value, note) import-report shape. Native parsing preserves
    ATH's omitted-weight rigid state; WG deliberately drives by default.
    The third result is an optional full-domain quadrant override.
    """
    rows, notes = [], []
    sid_sources = {}
    if any(k == "LFSource.Below" or k.startswith("LFSource.Below.") for k in items):
        notes.append(("Mesh.Enclosure.LFSource.Below", "", "LFSource.Below is ignored by ATH V2026-09a; no woofer imported."))
    for key, anchor in (("A", "above"), ("B", "below")):
        prefix = f"LFSource.{key}"
        if not any(k == prefix or k.startswith(prefix + ".") for k in items):
            continue
        def number(field, default):
            raw = items.get(prefix + "." + field, default)
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ath_refusal(f"{prefix}.{field} must be finite") from exc
            if not np.isfinite(value):
                raise ath_refusal(f"{prefix}.{field} must be finite")
            return value
        radius = number("Radius", 0)
        if radius == 0:
            notes.append(("Mesh.Enclosure." + prefix + ".Radius", str(radius), "Radius is omitted or zero; no woofer imported."))
            continue
        resolution = number("Resolution", 10)
        if radius < 0 or resolution <= 0:
            raise ath_refusal(f"{prefix} Radius and Resolution must be positive")
        ath = {"key": key}
        weight = number("DrivingWeight", 1)
        if prefix + ".DrivingWeight" in items:
            ath["weight"] = weight
        else:
            notes.append(("Mesh.Enclosure." + prefix + ".DrivingWeight", "", "Imported as prescribed, 0 dB; ATH treats an omitted weight as 0."))
        if prefix + ".SID" in items:
            sid = number("SID", 0)
            if sid != int(sid) or sid < 0:
                raise ath_refusal(f"{prefix}.SID must be a nonnegative integer; omit an unassigned SID")
            if sid == 0:
                notes.append(("Mesh.Enclosure." + prefix + ".SID", "0",
                              "SID 0 is reserved for the waveguide; LF SID is left unset. ATH SID=0 polars select HF."))
            elif sid in sid_sources:
                notes.append(("Mesh.Enclosure." + prefix + ".SID", str(int(sid)),
                              f"SID {int(sid)} already selects {sid_sources[sid]} (ATH's first match); {prefix} SID is left unset."))
            else:
                ath["sid"] = int(sid)
                sid_sources[sid] = prefix
        rows.append(dict(label="LF " + key, enabled=True, radius_mm=radius,
                         shape={"kind": "ath_cone"}, resolution_mm=resolution,
                         placement={"anchor": anchor, "gap_mm": number("Spacing", 10)},
                         drive={"kind": "rigid" if weight == 0 else "prescribed"}, ath=ath))
    override = None
    if rows and _maybe_number(quadrants) in {1, 12}:
        override = 1234
        notes.append(("Mesh.Quadrants", str(quadrants),
                      "ATH drops B and mirrors A in quadrants 1/12; imported A and B remain independent woofers in full domain."))
    return rows, notes, override

def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    suffix = config_path.suffix.lower()
    text = config_path.read_text(encoding="utf-8")
    if suffix == ".json":
        return json.loads(text)
    if suffix in {".toml", ".tml"}:
        return tomllib.loads(text)
    if suffix in {".cfg", ".txt"}:
        return parse_text_config(text)
    raise ath_refusal(f"unsupported config extension {suffix!r}; use .toml, .json, .cfg, or .txt")


def _maybe_number(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    if not text:
        return value
    try:
        out = float(text)
    except ValueError:
        return text
    if not np.isfinite(out):
        return text
    return int(out) if out.is_integer() else out


def _eval_constant_param(value: Any) -> float:
    """Use the shared expression evaluator only when no azimuth is referenced."""
    if isinstance(value, str):
        tree = ast.parse(value.replace("^", "**"), mode="eval")
        if any(isinstance(node, ast.Name) and node.id == "p" for node in ast.walk(tree)):
            raise ath_refusal("azimuth-varying expression")
    return eval_param(value)


def ath_profile_members(declarations: Iterable[Mapping[str, str]]) -> dict[str, str]:
    """ATH retains omitted members; the last assignment to each member wins.

    Shared with WG's text reader. The retained ATH repeated/merged OSSE
    witnesses replace L and a while retaining a0, k, s, n and q.
    """
    members: dict[str, str] = {}
    for declaration in declarations:
        members.update(declaration)
    return members


def _parse_ath_blocks(
    content: str, *, merge_profiles: bool = False,
) -> tuple[dict[str, dict[str, str]], dict[str, str], list[tuple[str, ...]]]:
    """Split an ATH text config into top-level blocks, top-level keys and nested blocks.

    ``blocks`` maps each top-level block name to its own ``key = value`` lines.
    ``nested`` lists the ancestry of nested blocks. Supported enclosure LF
    members are flattened into their parent; other nested contents remain
    unread and are refused unless their outermost block is ignored.
    """
    blocks: dict[str, dict[str, str]] = {}
    flat: dict[str, str] = {}
    nested: list[tuple[str, ...]] = []
    stack: list[str] = []
    profiles: dict[str, list[dict[str, str]]] = {}

    for lineno, raw_line in enumerate(content.splitlines(), 1):
        line = raw_line.split(";", 1)[0].strip()
        if not line:
            continue
        start = line.split("=", 1)
        if len(start) == 2 and start[1].strip() == "{":
            name = start[0].strip()
            if stack:
                nested.append((*stack, name))
                if stack == ["Mesh.Enclosure"] and name in ATH_LF_BLOCKS:
                    blocks[stack[0]][name] = ""
            else:
                if name in _PROFILE_BLOCKS:
                    if name in blocks and not merge_profiles:
                        raise ath_refusal(f"{name} = {{...}} is a second profile beside {name}; only one profile block is supported")
                    blocks[name] = {}
                    profiles.setdefault(name, []).append(blocks[name])
                else:
                    blocks.setdefault(name, {})
            stack.append(name)
            continue
        if line == "}":
            if not stack:
                raise ath_refusal(f"line {lineno}: '}}' closes no block")
            stack.pop()
            continue
        if "=" not in line:
            # Supported blocks contain key/value members. Refuse malformed
            # openers here before their members can leak into the parent.
            # Ignored subtrees and unsupported script blocks keep their own
            # handling, including the named refusal for an unsupported block.
            if not stack:
                raise ath_refusal(f"line {lineno}: cannot read {line!r}; expected 'key = value' or 'name = {{'")
            if len(stack) == 1 and stack[0] in (*_PROFILE_BLOCKS, *_KNOWN_BLOCKS):
                raise ath_refusal(f"line {lineno}: block {stack[0]!r} cannot read {line!r}; "
                    "expected 'key = value' or 'name = {'")
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if not stack:
            flat[key] = value
        elif len(stack) == 1:
            blocks[stack[0]][key] = value
        elif len(stack) == 2 and stack[0] == "Mesh.Enclosure" and stack[1] in ATH_LF_BLOCKS:
            blocks[stack[0]][f"{stack[1]}.{key}"] = value
    # ATH takes the rest of the file into a report or solver block that is never closed.
    if stack and not _ath_item_ignored(stack[0], block=True):
        raise ath_refusal(f"block {stack[-1]!r} is never closed")
    for name, declarations in profiles.items():
        if len(declarations) > 1:
            blocks[name] = ath_profile_members(declarations)
    return blocks, flat, nested


def _ath_bool(value: Any) -> Any:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return 1
        if lowered in {"0", "false", "no", "off"}:
            return 0
    return value


# ATH items this importer reads past on purpose. They configure ATH's output
# files, its reports and the solver project it writes, not the horn, so a mesh
# built without them is the mesh the config describes. Everything else that is
# not recognised is refused (``_reject_unrecognised_ath_items``): an item the
# importer merely skipped used to build a simpler horn with nothing to show for
# it. Keep this list to items that cannot change geometry or the source; it is
# documented in ``docs/config-schema.md``.
_IGNORED_ATH_PREFIXES: tuple[str, ...] = (
    # Solver project: frequencies, observation maps and fields, driving values.
    # ``ABEC.SimType`` is the one geometry-relevant member and is read explicitly.
    "ABEC.",
    "Simulation.",
    # Output locations and file switches; the CLI owns output paths.
    "Output.",
    # Lumped-element driver model coupled in the solver project.
    "LE.",
    # Settings for ATH's external Gmsh run; this mesher owns its own meshing.
    "Gmsh.",
)
# Mesh output switches: the file format and the mesher run, not the horn.
_IGNORED_ATH_MESH_OUTPUT_KEYS = frozenset(
    f"Mesh.{name}" for name in ("Algorithm", "Binary", "MshFileVersion", "Wireframe")
)
_IGNORED_ATH_KEYS = frozenset(
    {
        "LE",
        # Items of ATH's global ``ath.cfg`` that sometimes travel in a horn file.
        "OutputRootDir",
        "MeshCmd",
        "GnuplotPath",
        "Report",  # as a line instead of a block
        # ATH User Guide 4.1.1: only active for Throat.Profile = 3, which
        # this importer refuses in _reject_unsupported_ath_keys.
        "CircArc.TermAngle",
        *_IGNORED_ATH_MESH_OUTPUT_KEYS,
    }
)
# Block names are compared without their ``:<tag>`` suffix (``GridExport:f360``).
# ATH reads the ABEC and Output settings only from dotted names, so an
# ``ABEC = {...}`` block does not even select the topology.
_IGNORED_ATH_BLOCKS = frozenset({"ABEC", "Output", "Report", "GridExport", "FRDExport", "RespExport"})

# Top-level keys read directly rather than through a mapping table.
_KNOWN_TOP_LEVEL_KEYS = frozenset({"ABEC.SimType", "Simulation.SimType", "Scale", "Throat.Profile", "Length.Mode", "NAC"})
_KNOWN_BLOCKS = frozenset({"Mesh", "Morph", "MORPH", "GCurve", "GCURVE", "Mesh.Enclosure", "Mesh.Roundover", "Source"})
_PROFILE_BLOCKS = ("R-OSSE", "ROSSE", "OSSE")
# Namespaces with their own, older handling: unknown ``Mesh.*`` keys are refused
# by ``_reject_unsupported_ath_keys`` and unknown ``Morph.*``/``GCurve.*`` keys
# are warned about by ``_warn_ignored_ath_keys``.
_SELF_CHECKED_PREFIXES = ("Mesh.", "Morph.", "MORPH.", "GCurve.", "GCURVE.")

_ENCLOSURE_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("Depth", "depth_mm"),
    ("EdgeRadius", "edge_mm"),
    ("EdgeType", "edge_type"),
    ("FrontResolution", "enc_front_resolution"),
    ("BackResolution", "enc_back_resolution"),
)
# Mesh.Enclosure item of a saved import: the front stands at the first profile.
SAVED_FRONT_KEY = "FrontAtFirstProfile"
_ENCLOSURE_KEYS = frozenset({src for src, _dst in _ENCLOSURE_KEY_MAP} | {"Spacing"} | ATH_ENCLOSURE_LF_KEYS)
_SOURCE_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("Shape", "sourceShape"),
    ("Radius", "sourceRadius"),
    ("Curv", "sourceCurv"),
    ("Velocity", "sourceVelocity"),
    ("VelocityProfile", "sourceVelocityProfile"),
)
_SOURCE_KEYS = frozenset(src for src, _dst in _SOURCE_KEY_MAP)

# Why the better-known unsupported items are refused, keyed by item name without
# its ``:<tag>``. Anything absent from this table is refused with the generic
# reason only.
_UNSUPPORTED_ATH_REASONS: dict[str, str] = {
    "HornGeometry": "only HornGeometry = 2, a horn of Horn.Adapter and Horn.Part blocks, is implemented",
    "Throat.Ext.Ctrl": "controls require a fresh ATH import with top-level coordinates and a scalar, unterminated OSSE body",
    "Scale.Z": "a separate axial scale is not implemented",
    "Rot": "Rot in this position has not been checked against ATH output",
    "Length": "Length in this position has not been checked against ATH output",
    "Profile": "a profile read from a point file is not implemented",
    "Mesh.Enclosure": (
        "enclosure members inside Mesh and scalar enclosure markers are not supported; "
        "use supported top-level Mesh.Enclosure.* keys or a separate Mesh.Enclosure = {...} block"
    ),
    "Plan": "user-defined enclosure plans are not implemented",
    "BEE": "the LF enclosure is not implemented",
    "Source.Array": "source arrays are not implemented",
    "FusionRotaryProfile": "the rotary profile with flange and joint is not implemented",
    "arcterm": "the arc termination is not implemented",
    "trunc": "throat truncation is not implemented",
}


def _ath_base_name(name: str) -> str:
    return name.split(":", 1)[0].strip()


def _ath_item_disabled(name: str) -> bool:
    """ATH scripts park an item by prefixing its name with an underscore."""
    return name.startswith("_")


def _ath_ignore_reason(name: str, *, block: bool) -> str | None:
    base = _ath_base_name(name)
    if _ath_item_disabled(base):
        return "underscore-prefixed ATH item is disabled"
    if block and base.startswith("Source.") and _ath_item_disabled(base[len("Source."):]):
        return _ath_ignore_reason(base[len("Source."):], block=True)
    if not (base.startswith(_IGNORED_ATH_PREFIXES) or base in (_IGNORED_ATH_BLOCKS if block else _IGNORED_ATH_KEYS)):
        return None
    if base.startswith(("ABEC.", "Simulation.")):
        return "ATH solver-run/project settings do not change geometry or the source"
    if base.startswith("Output.") or base == "OutputRootDir":
        return "ATH output paths and file switches are owned by this mesher's CLI"
    if base.startswith("LE.") or (base == "LE" and not block):
        return "ATH's lumped-element driver model is a solver-project setting"
    if base.startswith("Gmsh.") or base == "MeshCmd":
        return "this mesher owns its meshing instead of ATH's external mesh command"
    if not block and base == "GnuplotPath":
        return "ATH's plotting executable does not change geometry or the source"
    if not block and base == "Report":
        return "ATH report layout"
    if not block and base in _IGNORED_ATH_MESH_OUTPUT_KEYS:
        return "ATH mesh-output setting: this mesher owns its meshing and writes its own mesh files"
    if not block and base == "CircArc.TermAngle":
        return "ATH applies it only to Throat.Profile = 3; this importer supports only the OS-SE profile (1)"
    if block and base in {"ABEC", "Output"}:
        return f"ATH reads these settings only when written as {base}.<name> = <value>"
    if block and base in _IGNORED_ATH_BLOCKS:
        return "ATH report layout" if base == "Report" else "ATH coordinate/response export settings"
    return None


def _ath_item_ignored(name: str, *, block: bool) -> bool:
    return _ath_ignore_reason(name, block=block) is not None


_IGNORED_ITEMS: ContextVar[list[tuple[str, str, str]] | None] = ContextVar("ignored_ath_items", default=None)


@contextmanager
def collect_ignored_ath_items() -> Iterator[list[tuple[str, str, str]]]:
    """Also hand the caller every item the log calls ignored: name, value, reason.

    A block's value is empty. The log goes to a server's operator; an
    application needs the names to tell its user.
    """
    items: list[tuple[str, str, str]] = []
    token = _IGNORED_ITEMS.set(items)
    try:
        yield items
    finally:
        _IGNORED_ITEMS.reset(token)


def _report_ignored_ath_item(name: str, reason: str, *, value: str | None = None, block: bool = False) -> None:
    """One diagnostic format for every deliberately unused ATH item."""
    collected = _IGNORED_ITEMS.get()
    if collected is not None:
        collected.append((name, value or "", reason))
    written = name + (" = {...} (whole subtree)" if block else f" = {value}" if value is not None else "")
    logger.warning("[hornlab-mesher] ignoring %s: %s", written, reason)


def _ath_warning_key_map(namespace: str) -> tuple[tuple[str, str], ...] | None:
    if namespace in {"Morph", "MORPH"}:
        return _MORPH_KEY_MAP
    if namespace in {"GCurve", "GCURVE"}:
        return _GCURVE_KEY_MAP
    return None


def _report_ignored_ath_items(
    flat: Mapping[str, str],
    blocks: Mapping[str, Mapping[str, str]],
    nested: list[tuple[str, ...]],
    *,
    profile_block: str | None,
    circular_arc: bool,
) -> None:
    """Report skipped parents once; their descendants need no separate warning."""
    for key, value in flat.items():
        if key in {"ABEC.SimType", "Simulation.SimType"}:  # These select geometry topology.
            continue
        if key == "CircArc.TermAngle" and circular_arc:
            continue
        reason = _ath_ignore_reason(key, block=False)
        for prefix in (*_SELF_CHECKED_PREFIXES, "Mesh.Enclosure.", "Source."):
            if key.startswith(prefix) and _ath_item_disabled(key[len(prefix):]):
                reason = _ath_ignore_reason(key[len(prefix):], block=False)
        if profile_block == "OSSE" and blocks.get("OSSE"):
            if key == "Length":
                reason = "ATH uses the OSSE block's L and ignores top-level Length"
        if reason:
            _report_ignored_ath_item(key, reason, value=value)
        else:
            namespace, _, member = key.partition(".")
            key_map = _ath_warning_key_map(namespace)
            if key_map is not None:
                _warn_ignored_ath_keys(namespace + ".", {member: value}, key_map)

    skipped: list[tuple[str, ...]] = []
    for name, items in blocks.items():
        reason = _ath_ignore_reason(name, block=True)
        if reason:
            _report_ignored_ath_item(name, reason, block=True)
            skipped.append((name,))
            continue
        key_map = _ath_warning_key_map(name)
        if key_map is not None:
            _warn_ignored_ath_keys(name + ".", items, key_map)
        for key, value in items.items():
            reason = None
            if _ath_item_disabled(key):
                reason = _ath_ignore_reason(key, block=False)
            elif name == "Mesh" and f"{name}.{key}" in _IGNORED_ATH_MESH_OUTPUT_KEYS:
                reason = _ath_ignore_reason(f"{name}.{key}", block=False)
            if reason:
                _report_ignored_ath_item(f"{name}.{key}", reason, value=value)
    for path in nested:
        if any(path[:len(parent)] == parent for parent in skipped):
            continue
        if _ath_item_disabled(path[-1]):
            _report_ignored_ath_item(".".join(path), _ath_ignore_reason(path[-1], block=True), block=True)
            skipped.append(path)


def _ath_nested_ignored(path: tuple[str, ...]) -> bool:
    return _ath_item_ignored(path[0], block=True) or any(_ath_item_disabled(name) for name in path)


def _ath_refusal_reason(lookup: str, candidates: list[str]) -> str | None:
    reason = _UNSUPPORTED_ATH_REASONS.get(lookup)
    if reason is None and lookup and lookup not in candidates:
        close = get_close_matches(lookup, candidates, n=1, cutoff=0.8)
        # ATH names are case-sensitive. A wrong-case name still deserves a remedy.
        if not close:
            close = [name for name in candidates if name.casefold() == lookup.casefold()][:1]
        if close:
            reason = f"did you mean {close[0]}?"
            if close[0].casefold() == lookup.casefold():
                reason += " (ATH names are case-sensitive)"
    return reason


def _missing_ath_profile_details(flat: Mapping[str, str], blocks: Mapping[str, Mapping[str, str]]) -> str:
    """Name supplied candidates before explaining that no profile was selected."""
    candidates = sorted({*_PROFILE_BLOCKS, "Length", "Coverage.Angle", "Throat.Diameter", "Throat.Angle", "Term.n"})
    details = []
    for name in blocks:
        if not _ath_item_ignored(name, block=True):
            reason = _ath_refusal_reason(_ath_base_name(name), candidates)
            details.append(f"{name} = {{...}} ({reason or 'this block does not select a supported OSSE or R-OSSE profile'})")
    for key in flat:
        if not _ath_item_ignored(key, block=False) or key == "ABEC.SimType":
            reason = _ath_refusal_reason(key, candidates)
            details.append(f"{key} ({reason or 'this key alone does not select a profile; set Length or supply an OSSE or R-OSSE block'})")
    return "supplied ATH profile candidate(s): " + "; ".join(details) + ". " if details else ""


def _reject_unrecognised_ath_items(
    flat: Mapping[str, str],
    blocks: Mapping[str, Mapping[str, str]],
    nested: list[tuple[str, ...]],
    *,
    known_flat: set[str],
    profile_block: str | None,
    known_profile: set[str],
) -> None:
    """Refuse every item that would otherwise be read and then dropped.

    The importer looks up the items it supports by name, so an item it does
    not know never reaches the builder: ``Scale.Z``, a ``Horn.Part`` block, an
    ``arcterm`` inside ``R-OSSE`` or a mistyped ``Coverage.Angel`` all used to
    import cleanly as a simpler horn. ``known_flat`` and ``known_profile`` are
    collected from the mapping tables as ``parse_text_config`` applies them, so
    a key added to a table is recognised here without a second list to update.
    """
    # (item as written, name to look up a reason or a near match for)
    unknown: list[tuple[str, str]] = []

    for key in flat:
        if key in known_flat:
            continue
        if key in {"Mesh.Enclosure", "Enclosure"}:
            unknown.append((key, "Mesh.Enclosure"))
            continue
        if key.startswith("Mesh.Enclosure."):
            # Enclosure members share this final check with the block form.
            member = key[len("Mesh.Enclosure.") :]
            if member in _ENCLOSURE_KEYS or _ath_item_disabled(member):
                continue
            unknown.append((key, member))
            continue
        elif key.startswith(_SELF_CHECKED_PREFIXES):
            continue
        if key.startswith("Source."):
            member = key[len("Source.") :]
            if member in _SOURCE_KEYS or _ath_item_disabled(member):
                continue
        elif _ath_item_ignored(key, block=False):
            continue
        unknown.append((key, key))

    for name, items in blocks.items():
        if name == profile_block:
            members, known = items, known_profile
        elif name == "Mesh.Enclosure":
            members, known = items, _ENCLOSURE_KEYS
        elif name == "Mesh.Roundover":
            members, known = items, {"Radius", "Segments"}
        elif name == "Source":
            members, known = items, _SOURCE_KEYS
        elif name == "Mesh":
            unknown.extend(
                (f"Mesh.{key}", "Mesh.Enclosure") for key in items
                if key == "Enclosure" or key.startswith("Enclosure.")
            )
            continue
        elif name in _KNOWN_BLOCKS or _ath_item_ignored(name, block=True):
            continue
        elif name in _PROFILE_BLOCKS:
            beside = profile_block or "the flat profile keys"
            unknown.append((f"{name} = {{...}} (a second profile beside {beside})", ""))
            continue
        else:
            unknown.append((f"{name} = {{...}}", _ath_base_name(name)))
            continue
        unknown.extend(
            (f"{name}.{key}", key) for key in members if key not in known and not _ath_item_disabled(key)
        )

    for path in nested:
        if _ath_nested_ignored(path) or (len(path) == 2 and path[0] == "Mesh.Enclosure" and path[1] in ATH_LF_BLOCKS):
            continue
        unknown.append((f"{'.'.join(path)} = {{...}}", _ath_base_name(path[-1])))

    if not unknown:
        return
    candidates = sorted(known_flat | known_profile | _ENCLOSURE_KEYS)
    details = []
    for item, lookup in unknown:
        reason = _ath_refusal_reason(lookup, candidates)
        details.append(f"{item} ({reason})" if reason else item)
    raise ath_refusal("unsupported item(s) in ATH config: "
        + "; ".join(details)
        + ". These items are not supported and may affect the model. "
        "Remove them, or prefix a name with '_' to disable it.")


# Recognised ``Mesh.*`` keys. Kept beside the mapping tables in
# ``parse_ath_config`` that consume them -- if you add a name there, add it
# here or the importer will refuse the very key you just added.
_KNOWN_MESH_KEYS = frozenset(
    {
        "AngularSegments",
        "CornerSegments",
        "LengthSegments",
        "WallThickness",
        "VerticalOffset",
        "Quadrants",
        "ThroatResolution",
        "MouthResolution",
        "RearResolution",
        "SubdomainSlices",
        "InterfaceOffset",
        "InterfaceResolution",
        "SamplingMode",
        "SurfaceFit",
        "ZMapPoints",
        "ZMap",
        # Import geometry controls; block members are also exposed to consumers.
        "RearShape",
        "RearShape.FrontOffset",
        "RearShape.Step",
        "Roundover",
        "Roundover.Radius",
        "Roundover.Segments",
        "ThroatSegments",
        "ThroatExtSegments",
        # Deferred to the final unread-item check, after C4 composition.
        "Enclosure",
    }
)


# ``Morph.*`` and ``GCurve.*`` names, mapped onto the internal parameter names.
# Both tables carry ATH's own vocabulary; the entries marked below are the only
# deliberate additions. Anything else in these two namespaces is ignored -- ATH
# ignores it as well -- and warned about by ``_warn_ignored_ath_keys``, so the
# tables double as the set of recognised keys.
_MORPH_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("TargetShape", "morphTarget"),
    ("TargetWidth", "morphWidth"),
    ("TargetHeight", "morphHeight"),
    ("CornerRadius", "morphCorner"),
    ("Rate", "morphRate"),
    ("FixedPart", "morphFixed"),
    ("AllowShrinkage", "morphAllowShrinkage"),
    # Not an ATH key -- ATH's morph targets take no exponent -- but this parser
    # also reads configs written for this mesher, whose superellipse target
    # (``Morph.TargetShape = 3``) needs one. Same footing as ``Mesh.SurfaceFit``.
    ("Exponent", "morphExponent"),
)
_GCURVE_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("Type", "gcurveType"),
    ("Width", "gcurveWidth"),
    ("AspectRatio", "gcurveAspectRatio"),
    ("Dist", "gcurveDist"),
    ("Rot", "gcurveRot"),
    ("SF", "gcurveSF"),
    ("SF.a", "gcurveSfA"),
    ("SF.b", "gcurveSfB"),
    ("SF.m1", "gcurveSfM1"),
    ("SF.m2", "gcurveSfM2"),
    ("SF.n1", "gcurveSfN1"),
    ("SF.n2", "gcurveSfN2"),
    ("SF.n3", "gcurveSfN3"),
    ("SE.n", "gcurveSeN"),
)


def _reject_unsupported_ath_keys(
    flat: Mapping[str, str],
    profile_items: Mapping[str, str],
    mesh_items: Mapping[str, str],
    blocks: Mapping[str, Mapping[str, str]] = {},
    *,
    circular_arc: bool = False,
) -> None:
    """Fail loudly on imported keys that change geometry we cannot build.

    ``circular_arc`` says that the caller builds ``Throat.Profile = 3``.
    """
    # Multi-source ATH models (contour-drawn domes, secondary LF sources,
    # per-source velocity profiles) define driving surfaces this mesher cannot
    # build; a silent drop would mesh a default cap source instead of the
    # configured crossover model.
    #
    # Only the indexed ``Source.Velocity.<n>`` form is such a marker. Scalar
    # ``Source.Velocity`` is a single-source item -- it picks the velocity
    # DIRECTION of the one driving surface (1 = normal to the element surface,
    # 2 = axial), per the ATH user guide -- and matching it here rejected two
    # ordinary single-source configs in the reference archive that carry the
    # default ``Source.Velocity = 1``. It is validated with the other
    # ``Source.*`` items instead.
    multi_source_keys = sorted(
        key
        for key in {*flat, *profile_items, *blocks}
        if key == "Source.Contours"
        or key.startswith("LFSource")
        or key.startswith("Source.Velocity.")
    )
    if multi_source_keys:
        raise ath_refusal("multi-source ATH configs are not supported by this mesher "
            f"(saw {', '.join(multi_source_keys)}); only the single cap/disc throat source is implemented")
    throat_profile = _maybe_number(profile_items.get("Throat.Profile", flat.get("Throat.Profile")))
    if throat_profile == 3 and not circular_arc and not any(name in blocks for name in _PROFILE_BLOCKS):
        raise ath_refusal("Throat.Profile = 3: active flat circular-arc import is not supported "
            "through preview, solve meshes and export. Default and high-angle profiles "
            "do not yet match ATH")
    if throat_profile is not None and throat_profile != 1 and not circular_arc:
        raise ath_refusal(f"Throat.Profile = {throat_profile} is not supported; only the OS-SE profile (1) is implemented")
    rollback_keys = sorted(
        key
        for key in {*flat, *profile_items, *blocks}
        if key == "Rollback" or key.startswith("Rollback.")
    )
    if rollback_keys:
        raise ath_refusal(f"Rollback is not supported by this mesher (saw {', '.join(rollback_keys)})")
    rear_shape = _maybe_number(mesh_items.get("RearShape"))
    if rear_shape == 5 or any(key in mesh_items for key in ("RearCubic", "RearCubic.N")):
        raise ath_refusal(
            "Mesh.RearShape = 5 / Mesh.RearCubic / Mesh.RearCubic.N are unsupported: "
            "the cubic rear construction is unverified; retained ATH probes emitted no cubic rear. "
            "Use Mesh.RearShape = 1 or 3 and remove Mesh.RearCubic controls.")
    if rear_shape is not None and rear_shape not in {1, 3}:
        raise ath_refusal(f"Mesh.RearShape = {rear_shape} is not supported; only the full rear (1) and Opus rear (3) are implemented")
    # The user guide spells the throat-extension slice count ``ThroatSegments``;
    # current ATH builds read ``ThroatExtSegments``.
    if "ThroatSegments" in mesh_items:
        raise ath_refusal("Mesh.ThroatSegments is not supported; remove it or use Mesh.ZMapPoints")

    # Every other key in this namespace is read through an explicit whitelist,
    # so an unrecognised one was silently discarded and the mesher used its
    # default instead. That is a wrong answer, not a cosmetic gap: mistyping
    # `Mesh.ThroatResolution` as `Mesh.ThroatResolutin` meshed at the default 4
    # rather than the requested 9 -- a 16,730-triangle mesh instead of 15,060,
    # with a clean exit code and no diagnostic. Every downstream solve inherits
    # it. Real ATH configs only ever use the recognised names (checked across
    # the 46 configs in the reference archive), so refusing is safe as well as
    # correct, and it matches how this function already treats every other
    # unsupported key.
    unknown = sorted(
        key
        for key in mesh_items
        if key not in _KNOWN_MESH_KEYS and not key.startswith("Enclosure.") and not _ath_item_disabled(key)
        and f"Mesh.{key}" not in _IGNORED_ATH_MESH_OUTPUT_KEYS
    )
    if unknown:
        details = []
        for key in unknown:
            close = get_close_matches(key, sorted(_KNOWN_MESH_KEYS), n=1, cutoff=0.7)
            details.append(f"Mesh.{key}" + (f" (did you mean Mesh.{close[0]}?)" if close else ""))
        raise ath_refusal("unrecognised mesh key(s): "
            + ", ".join(details)
            + ". They would be ignored and the mesher would silently use its "
            "defaults, so the mesh would not match the config.")


def _warn_ignored_ath_keys(
    namespace: str,
    items: Mapping[str, str],
    key_map: tuple[tuple[str, str], ...],
) -> None:
    """Say which keys of an ATH namespace were read and then dropped, and why.

    ``Morph.*`` and ``GCurve.*`` names that ATH does not define used to be
    accepted here as aliases for the ones it does -- ``Morph.Width`` for
    ``Morph.TargetWidth``, ``GCurve.Distance`` for ``GCurve.Dist``. ATH itself
    meshes such a config with the key dropped and its default in force, so
    honouring the written value built a different waveguide from the one ATH
    builds off the same file. The aliases are gone; ignoring these keys is what
    ATH does.

    Ignoring them *quietly* is not. Whoever wrote the key meant to change the
    geometry, so name it, name the value going unused, and point at the key
    that would have done the job. Unlike ``Mesh.*``, an unrecognised name here
    is a warning rather than a refusal: ATH meshes these configs, and refusing
    would leave the importer unable to read a file ATH accepts.
    """

    known = sorted(src for src, _dst in key_map)
    for key in sorted(items):
        if key in known or _ath_item_disabled(key):
            continue
        close = get_close_matches(key, known, n=1, cutoff=0.6)
        _report_ignored_ath_item(
            namespace + key,
            "ATH has no such key, so this mesher drops it too; recognized keys and defaults remain in force."
            + (f" Did you mean {namespace}{close[0]}?" if close else ""),
            value=items[key],
        )


_ATH_BOX_SIDES = (("space_r_mm", 0, 1.0), ("space_t_mm", 1, 1.0), ("space_l_mm", 0, -1.0), ("space_b_mm", 1, -1.0))


def _match_ath_enclosure(config: dict[str, Any], *, whole_mm: bool, quadrants: Any = None) -> None:
    """Give a new import the box that ATH V2026-09a builds on an uneven mouth.

    Front: ATH takes the end of its first profile (p = 0), whichever
    ``Mesh.Quadrants`` is set, and not the most forward point.
    Sides: ATH measures the whole horn, also when it builds a part of it, and
    looks only at its own ``Mesh.AngularSegments`` places. Rounded up to whole
    mm, the finer grid here can end 1 mm further out; the margin takes up the
    difference. To the right and at the top ATH takes the next whole mm also for
    an edge that is one already (150 gives 151), to the left and at the bottom
    it does not, unless the file builds a half or a quarter: that part is mirrored.
    ``quadrants`` is what the file says, also where woofers need the whole horn.
    On a guiding curve the last digit of ATH's own arithmetic decides, mostly the
    same way on both sides: the margins stay, and the box can be 1 mm smaller.
    Both are judged on the whole horn: a caller may build another part of it
    than the file names.
    """
    from .builders.enclosure import _round_extent_outward_mm, first_profile_end_z
    from .config_builder import resolve_geometry

    geometry = None
    for part in (1234, config["mesh"].get("quadrants", 1234)):
        try:
            geometry = resolve_geometry({**config, "mesh": {**config["mesh"], "quadrants": part}}).geometry
            break
        except (ArithmeticError, ValueError):
            continue  # the build reports it
    if getattr(geometry, "enclosure", None) is None:
        return
    mouth = geometry.inner_points[:, -1, :]
    if float(mouth[:, 2].max()) - first_profile_end_z(geometry.inner_points) > 1.0e-6:
        config["enclosure"]["front_at_first_profile"] = True
    if not whole_mm:
        return
    places = None if (config.get("morph") or {}).get("morphTarget") else _ath_mouth_places(config)
    planes = () if geometry.closed else geometry.symmetry_planes
    # Without Mesh.Quadrants ATH builds a quarter.
    mirrored = {"12": (1,), "14": (0,), "1234": ()}.get(str(quadrants).strip(), (0, 1))
    margins = {(axis, sign): float(getattr(geometry.enclosure, name)) for name, axis, sign in _ATH_BOX_SIDES}
    woofer_below = any(row.get("radiator_id") == "ath-lf-B" for row in config["enclosure"].get("woofers", ()))
    # A morph draws the mouth edge itself, also on a guiding curve.
    drawn = bool((config.get("morph") or {}).get("morphTarget"))
    on_curve = not drawn and str((config.get("gcurve") or {}).get("gcurveType", "0")).strip() not in {"0", "0.0"}
    # How the box builder rounds this design: see measure_enclosure_box_bounds.
    tolerance = 0.0 if geometry.enclosure.ath_lf_envelope else 1.0e-9
    found: dict[str, float] = {}
    rooms: dict[int, float] = {}
    for name, axis, sign in _ATH_BOX_SIDES:
        # Behind a cut stands the mirror image of the part that is built.
        side = 1.0 if "xy"[axis] in planes else sign
        built = float((side * mouth[:, axis]).max())
        edge = built if places is None else float((sign * places[:, axis]).max())
        if places is not None and axis in mirrored:
            edge = max(edge, float(places[:, axis].max()))
        # ATH does not read the margin of a side it does not build. The woofer
        # below the horn is kept here, where ATH drops it, and needs its room.
        copied = axis in mirrored and not (axis == 1 and woofer_below)
        margin = margins[axis, 1.0 if copied else sign]
        # On a curve the step is a guess, needed only where nothing else keeps the box off the wall.
        next_mm = (sign > 0.0 or axis in mirrored) and (not on_curve or margin <= 0.0)
        seen = math.floor(edge + 1.0e-9) + 1.0 if next_mm else _round_extent_outward_mm(edge)
        change = seen - _round_extent_outward_mm(built, tolerance if side > 0.0 else 1.0e-9)
        room, stated = seen + margin - built, seen - change + margins[axis, sign] - built
        # The wall here keeps its own outline: leave it a front to end on, or
        # on a mirrored side what the built side has.
        if (change or margin != margins[axis, sign]) and room >= min(1.0, rooms[axis] if copied and sign < 0.0 else 1.0) - 1.0e-6:
            found[name] = margin + change
        else:
            room = stated
        if room <= 1.0e-9 and (sign > 0.0 or axis not in mirrored):
            return  # the box ends at the wall here, whatever the other margins are
        rooms.setdefault(axis, room)
    config["enclosure"].update(found)


def _ath_mouth_places(config: Mapping[str, Any]) -> np.ndarray | None:
    """The mouth edge of the whole horn at the places around it where ATH looks."""
    from .config_builder import build_geometry_params
    from .profile_sampling import build_point_grid_arrays

    mesh = config["mesh"]
    count = mesh.get("angularSegments") or mesh.get("angular_segments") or 64
    try:
        count = 8 * math.ceil(max(int(count), 8) / 8)
        params = build_geometry_params({**config, "mesh": {**config["mesh"], "quadrants": 1234}})[0]
        angles = (np.arange(count) * 2.0 * np.pi / count).tolist()
        grid = build_point_grid_arrays({**params, "_acoustic_mouth_angles": angles})["inner_grid"]
    except (ArithmeticError, ValueError, KeyError):
        return None
    mouth = np.asarray(grid, dtype=float)[:, -1, :2]
    return mouth if len(mouth) == count and np.isfinite(mouth).all() else None


def parse_text_config(content: str) -> dict[str, Any]:
    """Parse the text `.cfg` shape used by imported waveguide configs."""
    held: list[UserRefusal] = []  # faults of a new ATH import that do not keep the rest from being judged
    try:
        config = _parse_text_config(content, held)
    except ConfigError as exc:
        if held:
            raise join_ath_refusals([*held, exc] if isinstance(exc, UserRefusal) else held) from exc
        raise
    if held:
        raise join_ath_refusals(held)
    return config


def _parse_text_config(content: str, held: list[UserRefusal]) -> dict[str, Any]:
    content = content.removeprefix("\ufeff")
    try:
        imported_geometry = text_uses_import_geometry(content)
        saved_geometry_version = text_geometry_version(content)
        v2_geometry = imported_geometry and saved_geometry_version != TEXT_IMPORT_V1
        v3_geometry = imported_geometry and (
            saved_geometry_version is None or text_import_at_least(saved_geometry_version, TEXT_IMPORT_V3))
        v5_geometry = imported_geometry and (
            saved_geometry_version is None or text_import_at_least(saved_geometry_version, TEXT_IMPORT_V5))
        axial_rule, ath_version = ath_axial_sampling_rule(content) if imported_geometry and saved_geometry_version != TEXT_IMPORT_V1 else (None, None)
    except ValueError as exc:
        if isinstance(exc, UserRefusal):
            raise
        raise ConfigError(str(exc)) from exc
    if imported_geometry and saved_geometry_version is None:
        from .ath_text_values import check_ath_text_characters

        check_ath_text_characters(content)
    if imported_geometry and saved_geometry_version is None:
        from .ath_horn_parts import import_text, uses_horn_parts

        if uses_horn_parts(content):
            config, notes = import_text(content)
            for key, value, reason in notes:
                _report_ignored_ath_item(key, reason, value=value)
            return config
    blocks, flat, nested = _parse_ath_blocks(
        content, merge_profiles=imported_geometry and saved_geometry_version is None,
    )
    if imported_geometry and saved_geometry_version is None:
        from .text_import import ath_osse_block_noops

        for key, value, reason in ath_osse_block_noops(flat, blocks, ath_version=ath_version):
            if key.startswith("OSSE."):
                blocks["OSSE"].pop(key.removeprefix("OSSE."))
            else:
                flat.pop(key)
            _report_ignored_ath_item(key, reason, value=value)
        from .ath_text_values import read_ath_text_values

        flat_form = not any(blocks.get(name) for name in _PROFILE_BLOCKS)
        axial_rule, ath_version = ath_axial_sampling_rule(content, flat_form=flat_form)
        for key, value, note in read_ath_text_values(
                flat, blocks, legacy=axial_rule == ATH_AXIAL_LEGACY, held=held):
            logger.warning("[hornlab-mesher] %s = %s: %s", key, value, note)
    # Only previously refused, fresh ATH inputs may acquire this construction.
    # Saved/native readers retain their existing interpretation and refusals.
    throat_controls = (flat.pop("Throat.Ext.Ctrl", None)
                       if imported_geometry and saved_geometry_version is None else None)
    # These C functions have an output argument as well as a return value;
    # there is no scalar expression equivalent. Refuse at import, by name.
    expression_flat = {key: value for key, value in flat.items()
                       if not _ath_item_ignored(key, block=False)}
    for items in (expression_flat, *(items for name, items in blocks.items()
                          if not _ath_item_ignored(name, block=True))):
        for key, value in items.items():
            try:
                tree = ast.parse(value.replace("^", "**"), mode="eval")
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id in {"frexp", "modf"}):
                    raise ath_refusal(f"{key}: function {node.func.id} returns two values and is not supported")
    # Field precedence must not conceal an unsupported coefficient in an
    # enabled section. Wholly ignored subtrees have unrelated member names.
    for items in (flat, *(items for name, items in blocks.items() if not _ath_item_ignored(name, block=True))):
        try:
            stretch_coefficients({key: _maybe_number(items[key]) for key in ("s1", "s2") if key in items})
        except ConfigError as exc:
            raise ath_refusal(str(exc)) from exc
    formula = None
    profile_block: str | None = None
    profile_items: Mapping[str, str] = {}
    saved_profile_layers = saved_geometry_version is not None or not imported_geometry
    # Since V5, and only without a profile block that owns the horn.
    circular_arc = (v5_geometry and _maybe_number(flat.get("Throat.Profile")) == 3
                    and not any(blocks.get(name) for name in _PROFILE_BLOCKS))
    if "R-OSSE" in blocks:
        formula = "R-OSSE"
        profile_block = "R-OSSE"
    elif "ROSSE" in blocks:
        formula = "R-OSSE"
        profile_block = "ROSSE"
    elif "OSSE" in blocks:
        formula = "OSSE"
        profile_block = "OSSE"
    if profile_block is not None:
        # The application writer emits an empty OSSE selector beside its flat
        # controls. Only a populated block owns the formula parameters, as in
        # the application's text reader.
        profile_items = ({**flat, **blocks[profile_block]} if saved_profile_layers
                         else blocks[profile_block] or flat)
    elif any(key in flat for key in ("Coverage.Angle", "Length", "Term.n")):
        formula = "OSSE"
        profile_items = flat
    if formula is None:
        raise ath_refusal(_missing_ath_profile_details(flat, blocks)
            + "text config must contain an OSSE or R-OSSE block "
            "(ICW is not available via the ATH text format; configure it through the "
            "dict/contract path, e.g. build_from_config({'profile': {'formula': 'ICW', ...}}))")

    # ATH reads Throat.Ext.* and Slot.Length ONLY at top level, even for
    # block-style configs (verified against ath.exe: an R-OSSE block copy is
    # ignored while the top-level key grows the horn). Honouring in-block
    # copies would silently build geometry real ATH ignores, so reject them
    # and merge the top-level values into the profile mapping instead.
    if profile_items is not flat:
        extension_keys = ("Throat.Ext.Length", "Throat.Ext.Angle", "Slot.Length")
        in_block = [key for key in extension_keys if key in blocks[profile_block]]
        if in_block:
            raise ath_refusal(f"{', '.join(in_block)} must be top-level keys — ATH ignores them inside "
                f"the {formula} block; move them out of the block")
        merged_profile = dict(profile_items)
        for key in extension_keys:
            if key in flat:
                merged_profile[key] = flat[key]
        profile_items = merged_profile

    # Names each mapping table was applied to, for the final check that nothing
    # in the file went unread. A flat config keeps its profile keys at top
    # level, so there the profile tables recognise top-level keys.
    known_flat: set[str] = set(_KNOWN_TOP_LEVEL_KEYS)
    known_profile: set[str] = {"Throat.Profile"}
    axial_scale = None
    if v2_geometry:
        unit_axial_scale = False
        if "Scale.Z" in flat:
            try:
                unit_axial_scale = _eval_constant_param(flat["Scale.Z"]) == 1
            except (SyntaxError, TypeError, ValueError, ArithmeticError):
                pass
        if unit_axial_scale:
            known_flat.add("Scale.Z")
            if not v3_geometry or _maybe_number(flat.get("Scale", 1)) == 1:
                _report_ignored_ath_item(
                    "Scale.Z", "a unit axial scale does not change the geometry",
                    value=flat["Scale.Z"],
                )
            else:
                # An explicit unit axis still overrides a nonunit global Scale.
                axial_scale = 1.0
        elif "Scale.Z" in flat and v3_geometry:
            try:
                axial_scale = _eval_constant_param(flat["Scale.Z"])
                if not np.isfinite(axial_scale) or axial_scale <= 0:
                    raise ValueError("nonpositive scale")
            except (SyntaxError, TypeError, ValueError, ArithmeticError) as exc:
                raise ath_refusal("Scale.Z must be a positive finite constant; azimuth-dependent axial scaling is not supported") from exc
            known_flat.add("Scale.Z")
        if formula == "R-OSSE":
            for key in ("arcterm", "trunc"):
                if key in flat:
                    # ATH reads these only inside the R-OSSE block.
                    known_flat.add(key)
                    _report_ignored_ath_item(
                        key, "ATH ignores this item at top level; use the supported R-OSSE block form where available",
                        value=flat[key],
                    )
    if profile_block is not None:
        known_flat.update(("Throat.Ext.Length", "Throat.Ext.Angle", "Slot.Length"))
        if profile_block == "OSSE":
            # ATH reads the length of a block-defined OSSE horn from the block's
            # L and ignores a top-level Length beside it: the exported grid is
            # byte-identical with and without the key (ath.exe V2026-08c).
            known_flat.update(("Length", "Rot"))
        elif v3_geometry or _maybe_number(flat.get("Rot")) == 0:
            # Current imports have measured top-level R-OSSE rotation. Older
            # contracts still admit only an explicit inactive numeric zero.
            known_flat.add("Rot")
        if v2_geometry and formula == "R-OSSE" and "Rot" in blocks[profile_block]:
            # ATH ignores rotation inside this block; top-level Rot owns it.
            known_profile.add("Rot")
            _report_ignored_ath_item(
                f"{profile_block}.Rot", "ATH ignores rotation inside the R-OSSE block",
                value=blocks[profile_block]["Rot"],
            )

    def mapped(items: Mapping[str, str], pairs: tuple[tuple[str, str], ...]) -> dict[str, Any]:
        if items is flat:
            known_flat.update(src for src, _dst in pairs)
        elif items is profile_items:
            known_profile.update(src for src, _dst in pairs)
            if saved_profile_layers and profile_block is not None:
                known_flat.update(src for src, _dst in pairs)
        out: dict[str, Any] = {}
        layers = (items,)
        blocked: set[str] = set()
        if items is profile_items and saved_profile_layers and profile_block is not None:
            block_items = blocks[profile_block]
            layers = (flat, block_items)
            blocked = {dst for src, dst in pairs if src in block_items}
            if any(key in block_items for key in ("r0", "Throat.Diameter")):
                blocked.update(("r0", "throat_diameter"))
        for layer in layers:
            for src, dst in pairs:
                if src in layer and not (layer is flat and dst in blocked):
                    out[dst] = _maybe_number(layer[src])
        return out

    def prefixed(prefix: str) -> dict[str, str]:
        return {
            key[len(prefix) :]: value
            for key, value in flat.items()
            if key.startswith(prefix) and len(key) > len(prefix)
        }

    common_profile = mapped(
        profile_items,
        (
            ("r0", "r0"),
            ("Throat.Diameter", "throat_diameter"),
            ("a", "a"),
            ("Coverage.Angle", "a"),
            ("a0", "a0"),
            ("Throat.Angle", "a0"),
            ("k", "k"),
            ("OS.k", "k"),
            ("Term.k", "k"),
            ("q", "q"),
            ("Term.q", "q"),
            ("s1", "s1"),
            ("s2", "s2"),
            ("Throat.Ext.Length", "throatExtLength"),
            ("Throat.Ext.Angle", "throatExtAngle"),
            ("Slot.Length", "slotLength"),
        ),
    )
    if "throat_diameter" in common_profile:
        diameter = common_profile.pop("throat_diameter")
        try:
            radius = _eval_constant_param(diameter) / 2.0
        except (SyntaxError, TypeError, ValueError, OverflowError) as exc:
            raise ath_refusal(f"Throat.Diameter must be a positive finite number; got {diameter!r}. "
                "Use a numeric value or constant numeric expression in millimetres; "
                "azimuth-varying diameter expressions are not supported.") from exc
        if not np.isfinite(radius) or radius <= 0:
            raise ath_refusal(f"Throat.Diameter must be a positive finite number that yields a positive radius; got {diameter!r}")
        common_profile.setdefault("r0", radius)

    if formula == "OSSE":
        profile = {
            **common_profile,
            **({"_athLengthMode": "total"} if imported_geometry else {}),
            **mapped(
                profile_items,
                (
                    ("L", "L"),
                    ("Length", "L"),
                    ("n", "n"),
                    ("Term.n", "n"),
                    ("s", "s"),
                    ("Term.s", "s"),
                    # Not an ATH key: ATH V2025-06 ignores OS.h (checked
                    # against ath.exe: an OS.h = 10 grid is identical to one
                    # without it). Waveguide Generator writes it for its
                    # half-sine bulge, so it is honoured here on the same
                    # footing as Morph.Exponent and Mesh.SurfaceFit.
                    ("h", "h"),
                    ("OS.h", "h"),
                    ("Rot", "rot"),
                ),
            ),
        }
        if circular_arc:
            profile["throatProfile"] = 3
            profile.update(mapped(flat, (("CircArc.Radius", "circArcRadius"), ("CircArc.TermAngle", "circArcTermAngle"))))
    else:
        profile = {
            **common_profile,
            **({"_athLengthMode": "total"} if imported_geometry else {}),
            **mapped(
                profile_items,
                (
                    ("R", "R"),
                    ("m", "m"),
                    ("b", "b"),
                    ("r", "r"),
                    ("tmax", "tmax"),
                ),
            ),
        }

    if v2_geometry and profile_block == "OSSE" and "r0" in blocks["OSSE"]:
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", blocks["OSSE"]["r0"].strip()):
            raise ath_refusal("OSSE.r0 must be a literal number; ATH reads only a leading number from expressions")

    if formula == "OSSE":
        if "L" not in profile:
            raise ath_refusal("ATH OSSE text configs must set Length")
        if imported_geometry and saved_geometry_version is None:
            # ATH permits source-only models with Length = 0, but this text
            # importer cannot build them. Catch a constant zero before the
            # profile sampler, without changing saved/native interpretation or
            # treating a value at one azimuth as a constant.
            length = profile["L"]
            try:
                source_only = bool(str(length).strip()) and _eval_constant_param(length) == 0
            except (SyntaxError, TypeError, ValueError, ArithmeticError):
                source_only = False
            if source_only:
                raise ath_refusal("OSSE Length = 0 describes a source-only model, which this ATH text importer "
                    "does not support; use a positive Length")
        if "OSSE" in blocks:
            # ATH V2025-12 and V2026-09a ignore OSSE.Rot and read only
            # top-level Rot. Saved v1/native text retains its authoring mapping.
            if v2_geometry:
                profile.pop("rot", None)
                if "Rot" in blocks["OSSE"]:
                    _report_ignored_ath_item("OSSE.Rot", "ATH ignores rotation inside the OSSE block; use top-level Rot", value=blocks["OSSE"]["Rot"])
                profile.update(mapped(flat, (("Rot", "rot"),)))
            elif "Rot" not in blocks["OSSE"]:
                profile.update(mapped(flat, (("Rot", "rot"),)))
        # ATH defaults for keys the import may omit. a0 follows the Ath 4.8.2
        # User Guide 4.1.1. Term.s does not: the guide says 0.7, but ATH
        # V2025-12 and V2026-09a both build an omitted s exactly as s = 0.5
        # (byte-identical profile exports; fixtures/ath_import/ath-v2025-12).
        # Native TOML/JSON configs keep the package defaults in config_builder.
        if imported_geometry:
            if v2_geometry:
                profile.setdefault("a", 45)
            profile.setdefault("a0", 0)
            profile.setdefault("s", 0.5)

    if v2_geometry and formula == "R-OSSE":
        if v3_geometry and "Rot" in flat and _maybe_number(flat["Rot"]) != 0:
            profile.update(mapped(flat, (("Rot", "rot"),)))
        for key, value in {"R": 200, "a": 40, "a0": 0, "r": .25, "m": .9, "b": .4, "q": 3.5}.items():
            profile.setdefault(key, value)

    if "Length.Mode" in flat:
        profile["_athLengthMode"] = flat["Length.Mode"].strip()

    mesh_items = {**prefixed("Mesh."), **blocks.get("Mesh", {})}
    mesh = mapped(
        mesh_items,
        (
            ("AngularSegments", "angularSegments"),
            ("CornerSegments", "cornerSegments"),
            ("LengthSegments", "lengthSegments"),
            ("WallThickness", "wallThickness"),
            ("VerticalOffset", "verticalOffset"),
            ("Quadrants", "quadrants"),
            ("ThroatResolution", "throatResolution"),
            ("MouthResolution", "mouthResolution"),
            ("RearResolution", "rearResolution"),
            ("SubdomainSlices", "subdomainSlices"),
            ("InterfaceOffset", "interfaceOffset"),
            ("InterfaceResolution", "interfaceResolution"),
            ("SamplingMode", "samplingMode"),
            # Not an ATH key -- ATH has no equivalent -- but this parser also
            # reads WG-authored text configs, and without a mapping the
            # acoustic patch fit was reachable from TOML only. That put the
            # interpolating fit out of reach of exactly the users most likely
            # to want it: those importing an ATH config.
            ("SurfaceFit", "surfaceFit"),
            ("RearShape", "athRearShape"),
            ("RearShape.FrontOffset", "athRearFrontOffset"),
            ("RearShape.Step", "athRearStep"),
        ),
    )
    if "ThroatExtSegments" in mesh_items:
        if not v3_geometry:
            raise ath_refusal("Mesh.ThroatExtSegments requires ath-2026-09a-v3; keep the saved design unchanged or explicitly reimport a copy with the v3 stamp")
        if (formula == "OSSE" and axial_rule == ATH_AXIAL_LEGACY
                and saved_geometry_version is not None
                and not text_import_at_least(saved_geometry_version, TEXT_IMPORT_V5)):
            raise ath_refusal("Mesh.ThroatExtSegments requires the current ATH OSSE sampling rule")
        try:
            mesh["athThroatExtSegments"] = ath_throat_extension_segments(
                {"athThroatExtSegments": mesh_items["ThroatExtSegments"]})
        except ValueError as exc:
            raise ath_refusal(str(exc)) from exc
    if "NAC" in flat and saved_geometry_version != TEXT_IMPORT_V1:
        try:
            nac = Decimal(flat["NAC"])
            if not nac.is_finite() or nac != nac.to_integral_value():
                raise ath_refusal("expected an integer")
        except (InvalidOperation, ValueError) as exc:
            raise ath_refusal(f"NAC must be a finite integer, got {flat['NAC']!r}") from exc
        mesh["_athNacPresent"] = True
        logger.warning(
            "[hornlab-mesher] NAC present: preserving Mesh.AngularSegments without "
            "the CornerSegments adjustment; ignoring NAC's value (ATH ring-spline splitting only)"
        )
    # ATH SubdomainSlices index the segments 0..LengthSegments-1, where the
    # last slice is the mouth; internal indices address grid rings, so shift
    # by one (Ath 4.8.2 User Guide 6.7). An explicit empty value stays empty.
    raw_slices = mesh_items.get("SubdomainSlices")
    if raw_slices is not None and str(raw_slices).strip():
        shifted: list[str] = []
        for part in str(raw_slices).split(","):
            part = part.strip()
            if not part:
                continue
            try:
                number = Decimal(part)
                # Bound magnitude before integer conversion, and retain the
                # original token so float rounding cannot erase a fraction.
                if not np.isfinite(float(part)) or not number.is_finite() or number != number.to_integral_value():
                    raise ath_refusal("expected a finite integral value")
                shifted.append(str(int(number) + 1))
            except (InvalidOperation, ValueError, OverflowError) as exc:
                raise ath_refusal(f"Mesh.SubdomainSlices must be finite integers, got {part!r}") from exc
        mesh["subdomainSlices"] = ",".join(shifted)

    zmap_points = mesh_items.get("ZMapPoints", mesh_items.get("ZMap"))
    if zmap_points is not None:
        mesh["zMapPoints"] = zmap_points
    if imported_geometry:
        mesh.setdefault("samplingMode", "zmap" if zmap_points is not None else "ath-default-zmap")
    # ATH defaults for keys the import may omit, verified against ath.exe
    # V2025-12 by byte-identical mesh probes (absent vs explicit value):
    # WallThickness 5, ThroatResolution 4, MouthResolution 8, RearResolution 15.
    mesh.setdefault("wallThickness", 5)
    mesh.setdefault("throatResolution", 4)
    if imported_geometry:
        mesh.setdefault("mouthResolution", 8)
    mesh.setdefault("rearResolution", 15)
    morph_items = {
        **prefixed("Morph."),
        **prefixed("MORPH."),
        **blocks.get("Morph", {}),
        **blocks.get("MORPH", {}),
    }
    morph = mapped(morph_items, _MORPH_KEY_MAP)
    if "morphTarget" in morph and imported_geometry:
        from .ath_text_values import ATH_DEFAULT_CORNER_MM

        morph.setdefault("morphCorner", ATH_DEFAULT_CORNER_MM)
        # ATH's effective Morph.FixedPart default is 0.2, not the 0 its user
        # guide documents: ath.exe V2025-06 builds a byte-identical grid with
        # the key absent and with ``Morph.FixedPart = 0.2``, and an explicit 0
        # differs. The m2-clone reference omits the key and relies on it.
        morph.setdefault("morphFixed", 0.2)
        # ATH morphs Slot.Length like the rest of the horn (ath.exe probe:
        # a 15 mm slot with FixedPart 0 blends from the first slice), unlike
        # this mesher's own contract, which keeps a slot straight.
        morph["_morphKeepsSlot"] = False
    if "morphAllowShrinkage" in morph:
        morph["morphAllowShrinkage"] = _ath_bool(morph["morphAllowShrinkage"])

    gcurve_items = {
        **prefixed("GCurve."),
        **prefixed("GCURVE."),
        **blocks.get("GCurve", {}),
        **blocks.get("GCURVE", {}),
    }
    gcurve = mapped(gcurve_items, _GCURVE_KEY_MAP)

    enc_items = {**prefixed("Mesh.Enclosure."), **blocks.get("Mesh.Enclosure", {})}
    enclosure: dict[str, Any] = {}
    # Written by the application into a saved import; ATH has no such setting,
    # so in a new file it stays an unknown key.
    saved_front = None
    if saved_geometry_version is not None and SAVED_FRONT_KEY in enc_items:
        saved_front = enc_items.pop(SAVED_FRONT_KEY)
        blocks.get("Mesh.Enclosure", {}).pop(SAVED_FRONT_KEY, None)
        flat.pop("Mesh.Enclosure." + SAVED_FRONT_KEY, None)
    if enc_items:
        enclosure = mapped(enc_items, _ENCLOSURE_KEY_MAP)
        if saved_front is not None and _ath_bool(saved_front):
            enclosure["front_at_first_profile"] = True
        if "Dim" in enc_items:
            enclosure["dim_mm"] = ath_enclosure_dim(enc_items["Dim"])
        spacing = enc_items.get("Spacing")
        if spacing:
            parts = [part.strip() for part in spacing.split(",")]
            if len(parts) < 4:
                # ATH documents last-value repetition for the resolution lists
                # only; what it does with a short Spacing is not established.
                raise ath_refusal(f"Mesh.Enclosure Spacing = {spacing} must list four margins (+x, +y, -x, -y)")
            if len(parts) >= 4:
                enclosure.update(
                    {
                        "space_l_mm": _maybe_number(parts[2] if v2_geometry else parts[0]),
                        "space_t_mm": _maybe_number(parts[1]),
                        "space_r_mm": _maybe_number(parts[0] if v2_geometry else parts[2]),
                        "space_b_mm": _maybe_number(parts[3]),
                    }
                )

    source_items = {**prefixed("Source."), **blocks.get("Source", {})}
    source = mapped(source_items, _SOURCE_KEY_MAP)
    if "sourceShape" in source:
        # ATH enum: 1 = spherical cap, 2 = flat disc. Internal enum: 1 = cap, 0 = flat disc.
        ath_shape = source["sourceShape"]
        if ath_shape == 2:
            source["sourceShape"] = 0
        elif ath_shape != 1:
            raise ath_refusal(f"Source.Shape = {ath_shape!r} is not supported; use 1 (cap) or 2 (flat disc)")
    if "sourceVelocity" in source:
        # ATH enum: 1 = normal to the element surface, 2 = axial (pistonic
        # motion along z). It selects a boundary condition rather than
        # geometry -- the cap or disc is meshed identically either way. Keep
        # the direction on the parsed config for consumers such as WG; a mesh
        # alone cannot carry this solver boundary condition.
        ath_velocity = source["sourceVelocity"]
        if ath_velocity not in (1, 2):
            raise ath_refusal(f"Source.Velocity = {ath_velocity!r} is not supported; "
                "use 1 (normal to the element surface) or 2 (axial source motion)")

    nested_names = {path[-1]: {} for path in nested if not _ath_nested_ignored(path)
                    and not (len(path) == 2 and path[0] == "Mesh.Enclosure" and path[1] in ATH_LF_BLOCKS)}
    _reject_unsupported_ath_keys(flat, profile_items, mesh_items, {**nested_names, **blocks}, circular_arc=circular_arc)

    try:
        validate_stretch_composition(
            {**profile, **gcurve,
             "rot": profile.get("rot", _maybe_number(flat.get("Rot", "0")))},
            formula,
            length_supplied="Length" in flat,
        )
    except ConfigError as exc:
        raise ath_refusal(str(exc)) from exc

    # ABEC.SimType selects the mesh topology: 1 = infinite baffle (the ATH
    # default), 2 = free standing. An enclosure implies a free-standing sim.
    sim_type = _maybe_number(flat.get("ABEC.SimType", flat.get("Simulation.SimType")))
    if sim_type is None:
        sim_type = 2 if enclosure or not imported_geometry or saved_geometry_version is not None else 1
    if sim_type not in (1, 2):
        raise ath_refusal(f"ABEC.SimType = {sim_type!r} is not supported; use 1 (infinite baffle) or 2 (free standing)")
    if sim_type == 1 and enclosure:
        raise ath_refusal("ABEC.SimType = 1 (infinite baffle) cannot be combined with Mesh.Enclosure")

    # Import-only surfaces measured against ATH V2026-09a output.
    roundover = blocks.get("Mesh.Roundover")
    if "Roundover" in mesh_items and _maybe_number(mesh_items["Roundover"]) != 0:
        raise ath_refusal("Mesh.Roundover scalar form is unsupported: ATH requires a Radius/Segments block")
    if any(key.startswith("Roundover.") for key in mesh_items):
        raise ath_refusal("Mesh.Roundover members must be in a Mesh.Roundover block")
    if roundover is not None:
        unknown = sorted(key for key in roundover if key not in {"Radius", "Segments"} and not _ath_item_disabled(key))
        if unknown:
            raise ath_refusal("unsupported item(s) in ATH config: Mesh.Roundover member(s): " + ", ".join("Mesh.Roundover." + key for key in unknown))
        try:
            radius = float(roundover.get("Radius", "nan"))
            segments = float(roundover.get("Segments", "5"))
        except ValueError as exc:
            raise ath_refusal("Mesh.Roundover.Radius/Segments must be finite numbers") from exc
        if not np.isfinite(radius) or radius <= 0:
            raise ath_refusal("Mesh.Roundover.Radius must be finite and > 0")
        if not np.isfinite(segments) or segments < 1 or segments != int(segments):
            raise ath_refusal("Mesh.Roundover.Segments must be a finite integer >= 1")
        mesh["athRoundover"] = {"radius": radius, "segments": int(segments)}
    active = roundover is not None or mesh.get("athRearShape") == 3
    if active:
        feature = "Mesh.Roundover" if roundover is not None else "Mesh.RearShape = 3"
        if not imported_geometry:
            raise ath_refusal(feature + " requires ATH import geometry interpretation")
        if enclosure or "Mesh.Enclosure" in blocks:
            raise ath_refusal(feature + " with Mesh.Enclosure is unsupported: the ATH free-standing lip/rear cannot attach to an enclosure")
        if sim_type == 1:
            raise ath_refusal(feature + " with ABEC.SimType = 1 / infinite baffle is unsupported: this path requires free-standing topology")
        circ_profile = flat.get("ABEC.SimProfile", flat.get("Simulation.SimProfile"))
        if "CircSym" in flat or (circ_profile is not None and _maybe_number(circ_profile) == 0):
            raise ath_refusal(feature + " with CircSym / ABEC.SimProfile = 0 is unsupported: circumferential topology has not been measured")
        if roundover is not None and formula != "OSSE":
            raise ath_refusal("Mesh.Roundover with R-OSSE is unsupported: ATH folds the lip back")
    if not imported_geometry and mesh.get("athRearShape") == 1:
        # Historically accepted native saved CFGs can spell the inactive default.
        mesh.pop("athRearShape")
    for key, default in (("athRearFrontOffset", 40), ("athRearStep", 25)):
        if key in mesh or mesh.get("athRearShape") == 3:
            value = mesh.get(key, default)
            try:
                value = float(value)
            except (ValueError, TypeError) as exc:
                raise ath_refusal("Mesh.RearShape." + ("Step" if key.endswith("Step") else "FrontOffset") + " must be finite") from exc
            if not np.isfinite(value) or (key.endswith("Step") and value <= 0):
                raise ath_refusal("Mesh.RearShape." + ("Step" if key.endswith("Step") else "FrontOffset") + " must be finite" + (" and > 0" if key.endswith("Step") else ""))
            mesh[key] = value
    if mesh.get("athRearShape") != 3 and any(key in mesh for key in ("athRearFrontOffset", "athRearStep")):
        raise ath_refusal("Mesh.RearShape.FrontOffset/Step require Mesh.RearShape = 3")
    if mesh.get("athRearShape") == 3:
        try:
            wall = float(mesh["wallThickness"])
        except (ValueError, TypeError) as exc:
            raise ath_refusal("Mesh.WallThickness for Mesh.RearShape = 3 must be finite") from exc
        if not np.isfinite(wall):
            raise ath_refusal("Mesh.WallThickness for Mesh.RearShape = 3 must be finite")
        mesh["wallThickness"] = min(1000, max(.1, wall))
        if mesh["wallThickness"] != wall:
            logger.warning("[hornlab-mesher] Mesh.RearShape = 3 clamps Mesh.WallThickness to %g mm", mesh["wallThickness"])

    # Last, so that an item with a refusal of its own above keeps that message.
    trunc = None
    if v3_geometry and formula == 'R-OSSE' and profile_block is not None and 'trunc' in blocks[profile_block]:
        trunc = _maybe_number(blocks[profile_block]['trunc'])
        known_profile.add('trunc')
    _reject_unrecognised_ath_items(
        flat,
        blocks,
        nested,
        known_flat=known_flat,
        profile_block=profile_block,
        known_profile=known_profile,
    )

    _report_ignored_ath_items(flat, blocks, nested,
                              profile_block=None if saved_profile_layers else profile_block, circular_arc=circular_arc)

    config: dict[str, Any] = {"formula": formula, "profile": canonical_stretch_params(profile), "mesh": mesh, "simType": sim_type}
    if imported_geometry:
        config[TEXT_IMPORT_VERSION_KEY] = saved_geometry_version or TEXT_IMPORT_VERSION
        if config[TEXT_IMPORT_VERSION_KEY] != TEXT_IMPORT_V1:
            config[ATH_AXIAL_RULE_KEY] = axial_rule
            logger.info("[hornlab-mesher] ATH axial sampling rule %s selected from %s",
                        axial_rule, ath_version or "unstamped text (current default)")
        else:
            logger.info("[hornlab-mesher] saved v1 geometry retains its historical sampling")
    # Global Scale multiplies every linear geometry dimension after profile
    # evaluation (resolutions and mesh sizes stay in raw millimetres).
    scale = _maybe_number(flat.get("Scale"))
    if scale is not None:
        config["scale"] = scale
    if axial_scale is not None:
        config["athAxialScale"] = axial_scale
    if trunc is not None:
        config['athRosseTruncMm'] = trunc
        if sim_type == 2 and mesh.get('wallThickness') == 0:
            config['mode'] = 'bare'
    if morph:
        config["morph"] = morph
    if gcurve:
        config["gcurve"] = gcurve
    if enclosure:
        if text_import_at_least(config.get(TEXT_IMPORT_VERSION_KEY), TEXT_IMPORT_V4):
            # ATH's box has sharp edges unless EdgeRadius is given.
            enclosure.setdefault("edge_mm", 0.0)
        if imported_geometry and saved_geometry_version is None and "Dim" not in enc_items:
            # ATH's margin where a file gives none; saved designs keep 25 mm.
            for name in ("space_l_mm", "space_t_mm", "space_r_mm", "space_b_mm"):
                enclosure.setdefault(name, 10.0)
        config["enclosure"] = enclosure
    file_quadrants = config["mesh"].get("quadrants")
    lf_rows, lf_notes, quadrant_override = ath_enclosure_sources(
        enc_items, quadrants=config["mesh"].get("quadrants"))
    if quadrant_override is not None:
        config["mesh"]["quadrants"] = quadrant_override
    for key, value, note in lf_notes:
        logger.warning("%s: %s", key, note.replace("Imported as prescribed, 0 dB; ", ""))
    fresh_import = imported_geometry and saved_geometry_version is None
    # ATH V2026-09a builds a box for every Mesh.Enclosure block of a
    # free-standing horn, also for one that gives neither a size nor a margin.
    default_box = (fresh_import and sim_type == 2 and "Mesh.Enclosure" in blocks
                   and "depth_mm" not in enclosure
                   and throat_controls is None)  # a curved adapter takes no box
    sized_box = lf_rows or "Dim" in enc_items or "Spacing" in enc_items
    if sized_box or default_box:
        from copy import deepcopy
        from .config_builder import resolve_geometry
        from .builders.enclosure import first_profile_end_z
        from .enclosure_woofers import mouth_y_edges, resolve_woofer_placements
        probe = deepcopy(config)
        probe["mesh"]["quadrants"] = 1234
        if "depth_mm" not in enclosure:
            # Any depth finds the mouth edge. A new import is resolved in its
            # box, because a free-standing horn can be refused for a wall the
            # box does not use. Saved imports are resolved without the box.
            if fresh_import:
                probe["enclosure"] = {**enclosure, "depth_mm": 1000.0}
            else:
                probe.pop("enclosure", None)
        try:
            geometry = resolve_geometry(probe).geometry
            # Measured ATH default: the back of the box is 100 mm behind z = 0,
            # which is not the first row of an R-OSSE with a slot. Saved imports
            # keep the depth they were built with, from the first row.
            first = 0.0 if fresh_import else geometry.inner_points[:, 0, 2].min()
            built = geometry
            if fresh_import and str(config["mesh"].get("quadrants", 1234)) != "1234":
                # The front is at the mouth of the part that is built, which
                # on an uneven horn is not the farthest point of the whole.
                built = resolve_geometry({**probe, "mesh": {**probe["mesh"], "quadrants": config["mesh"]["quadrants"]}}).geometry
            depth = float((first_profile_end_z(built.inner_points) if fresh_import else built.inner_points[:, -1, 2].max()) - first + 100)
            if not sized_box and not 0 < depth < float("inf"):
                raise ValueError(f"the default enclosure depth is {depth:g} mm")
        except (ValueError, ArithmeticError) as exc:
            if sized_box:
                raise
            # The horn itself is reported, or built without a box, as before.
            logger.warning("[hornlab-mesher] no enclosure: its depth is left out and could not be measured (%s)", exc)
        else:
            enclosure.setdefault("depth_mm", depth)
            for name in ("space_l_mm", "space_t_mm", "space_r_mm", "space_b_mm"):
                enclosure.setdefault(name, 10.0)
            enclosure.setdefault("edge_mm", 0.0)
            config["enclosure"] = enclosure
        if lf_rows:
            enclosure["ath_lf_envelope"] = True
            bottom, top = mouth_y_edges(geometry.inner_points)
            for row in lf_rows:
                row["radiator_id"] = "ath-lf-" + row["ath"]["key"]
                row["drive"] = {"kind": "prescribed" if row["ath"].get("weight", 0) != 0 else "rigid"}
            enclosure["woofers"] = resolve_woofer_placements(lf_rows, mouth_bottom_mm=bottom, mouth_top_mm=top)
    if fresh_import and enclosure:
        _match_ath_enclosure(config, whole_mm="Dim" not in enc_items, quadrants=file_quadrants)
    if source:
        config["source"] = source
    if active or trunc is not None:
        from .config_builder import build_geometry_params
        build_geometry_params(config)
    if imported_geometry and saved_geometry_version is None and ("morphTarget" in morph or gcurve):
        from .config_builder import build_geometry_params
        from .profile_sampling import check_ath_corner_radius, validate_ath_import

        corner_left_out = "Morph.CornerRadius" not in flat
        try:
            params = build_geometry_params(config)[0]
        except (ArithmeticError, ValueError):
            check_ath_corner_radius(morph, left_out=corner_left_out)  # the build reports the rest, as before
        else:
            validate_ath_import(params, corner_left_out=corner_left_out, known=held)
    if throat_controls is not None:
        from .adapter_controls import ath_import_config
        return ath_import_config(config, throat_controls, ath_version=ath_version)
    return config


parse_legacy_config = parse_text_config
parse_ath_config = parse_text_config
