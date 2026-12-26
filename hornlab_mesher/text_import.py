"""Versioned geometry interpretation retained by imported text configurations."""

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

TEXT_IMPORT_VERSION_KEY = "_textImportVersion"
TEXT_IMPORT_V1 = "ath-2026-08c-v1"
TEXT_IMPORT_V2 = "ath-2026-09a-v2"
TEXT_IMPORT_V3 = "ath-2026-09a-v3"
TEXT_IMPORT_V4 = "ath-2026-09a-v4"
TEXT_IMPORT_V5 = "ath-2026-09a-v5"
#: Oldest first; the last one is what a new import gets.
TEXT_IMPORT_VERSIONS = (TEXT_IMPORT_V1, TEXT_IMPORT_V2, TEXT_IMPORT_V3, TEXT_IMPORT_V4, TEXT_IMPORT_V5)
TEXT_IMPORT_VERSION = TEXT_IMPORT_VERSIONS[-1]
NATIVE_GEOMETRY_VERSION = "native-v1"
GEOMETRY_STAMP_LABEL = "Waveguide Generator geometry-interpretation:"
ATH_AXIAL_RULE_KEY = "_athAxialSamplingRule"
ATH_AXIAL_LEGACY = "ath-v2025-06"
ATH_AXIAL_CURRENT = "ath-v2025-12+"
# ATH V2026-09a samples a rectangle-morph corner arc with five intervals when
# Mesh.CornerSegments is absent, as it does for an explicit 6 (GridExport probes).
ATH_DEFAULT_CORNER_SEGMENTS = 6


def ath_osse_block_noops(
    flat: Mapping[str, str], blocks: Mapping[str, Mapping[str, str]], *, ath_version: str | None,
) -> list[tuple[str, str, str]]:
    """Measured V2026-09a selectors that a populated OSSE block overrides.

    Call only for fresh ATH input. Saved interpretations must retain their
    fields and refusals. This list is also WG's import report authority.
    """
    if (ath_version not in (None, "v2026-09a") or not any(
            not key.startswith("_") and key not in {"Throat.Profile", "CircArc.Radius", "CircArc.TermAngle"}
            for key in blocks.get("OSSE", {}))
            or any(name in blocks for name in ("R-OSSE", "ROSSE"))
            or "Throat.Ext.Ctrl" in flat):
        return []
    notes = []
    for prefix, items in (("", flat), ("OSSE.", blocks["OSSE"])):
        for key, value in items.items():
            if key == "Throat.Profile":
                try:
                    if Decimal(value) != 3:
                        continue
                except InvalidOperation:
                    continue
            elif key not in {"CircArc.Radius", "CircArc.TermAngle"}:
                continue
            notes.append((prefix + key, value,
                          ("ATH V2026-09a uses the OSSE block and ignores this circular-arc setting. "
                           "The imported profile is ordinary OSSE; use ATH for an active circular arc.")))
    return notes


def ath_throat_extension_segments(values: Mapping[str, Any]) -> int:
    """Authored extension intervals, independent of acoustic subdivision."""
    raw = values.get("athThroatExtSegments", 10)
    try:
        count = Decimal(str(raw))
        if not count.is_finite() or count != count.to_integral_value() or not 1 <= count <= 4096:
            raise ValueError("outside the supported interval")
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("Mesh.ThroatExtSegments must be an integer from 1 to 4096") from exc
    return int(count)


def ath_axial_sampling_rule(content: str, *, flat_form: bool = False) -> tuple[str, str | None]:
    """Interpret ATH's version echo in the leading comment header only.

    Month/suffix variants through June 2025 use the historical rule. Builds
    between June and December 2025 are unverified and use the current rule.
    ``flat_form`` is a fresh import without a profile block: only the older
    builds read that form, so it follows them when it names no version.
    """
    echo = re.compile(r"^[ \t]*;[ \t]*Ath version (V([0-9]{4})-(0[1-9]|1[0-2])[a-z]?)[ \t]*$", re.IGNORECASE)
    versions: dict[str, tuple[int, int]] = {}
    for line in content.removeprefix("\ufeff").splitlines():
        if line.strip() and not line.lstrip().startswith(";"):
            break
        match = echo.fullmatch(line)
        if match:
            versions[match.group(1).lower()] = (int(match.group(2)), int(match.group(3)))
    if len(versions) > 1:
        raise ValueError("conflicting ATH version echoes")
    version = next(iter(versions), None)
    legacy = flat_form if version is None else versions[version] <= (2025, 6)
    return (ATH_AXIAL_LEGACY if legacy else ATH_AXIAL_CURRENT), version


def uses_current_ath_axial_sampling(values: Mapping[str, Any]) -> bool:
    """Only imported geometry can select either ATH axial interpretation.

    V5 applies the current rules to files of either age: ATH V2025-06 and
    V2026-09a differ only in the OSSE row positions, which
    ``uses_legacy_ath_rules`` selects.
    """
    return (uses_v2_text_import_geometry(values)
            and (uses_v5_text_import_geometry(values)
                 or values.get(ATH_AXIAL_RULE_KEY, ATH_AXIAL_CURRENT) == ATH_AXIAL_CURRENT))


def uses_legacy_ath_rules(values: Mapping[str, Any]) -> bool:
    """A V5 import that follows ATH V2025-06 and earlier (OSSE rows, negative radii)."""
    return uses_v5_text_import_geometry(values) and values.get(ATH_AXIAL_RULE_KEY) == ATH_AXIAL_LEGACY


def text_import_at_least(version: Any, first: str) -> bool:
    """Whether an import version is ``first`` or a later one; no version is neither."""
    return version in TEXT_IMPORT_VERSIONS[TEXT_IMPORT_VERSIONS.index(first):]


def uses_v2_text_import_geometry(values: Mapping[str, Any]) -> bool:
    """V2 geometry rules inherited by later versions, independent of the sampling echo."""
    return (uses_text_import_geometry(values)
            and text_import_at_least(values.get(TEXT_IMPORT_VERSION_KEY), TEXT_IMPORT_V2))


def uses_v3_text_import_geometry(values: Mapping[str, Any]) -> bool:
    """V3 and later select corrections that move previously saved V2 designs."""
    return (uses_text_import_geometry(values)
            and text_import_at_least(values.get(TEXT_IMPORT_VERSION_KEY), TEXT_IMPORT_V3))


def uses_v4_text_import_geometry(values: Mapping[str, Any]) -> bool:
    """V4 and later select corrections that move previously saved V3 designs."""
    return (uses_text_import_geometry(values)
            and text_import_at_least(values.get(TEXT_IMPORT_VERSION_KEY), TEXT_IMPORT_V4))


def uses_v5_text_import_geometry(values: Mapping[str, Any]) -> bool:
    """V5 and later select corrections that move previously saved V4 designs."""
    return (uses_text_import_geometry(values)
            and text_import_at_least(values.get(TEXT_IMPORT_VERSION_KEY), TEXT_IMPORT_V5))


def text_geometry_version(content: str) -> str | None:
    """Read the saved CFG contract before the lexer discards comments.

    Keep stamp and historical MWG detection aligned with the application's
    ``server/design/textcfg.py`` reader. An explicit stamp owns interpretation.
    """
    stamp = re.compile(r"^;\s*Waveguide Generator geometry-interpretation:\s*(\S+)\s*$", re.IGNORECASE)
    versions: set[str] = set()
    depth = 0
    function_depth = 0
    function_opened = False
    collecting_function = False
    for raw_line in content.splitlines():
        if collecting_function:
            function_opened |= "{" in raw_line
            function_depth += raw_line.count("{") - raw_line.count("}")
            if function_opened and function_depth <= 0:
                collecting_function = False
            continue
        line, separator, comment = raw_line.partition(";")
        # WG collects comments before handling block open/close tokens. An
        # opener's inline comment is top-level; a closer's remains in-block.
        if depth == 0 and separator:
            match = stamp.match(";" + comment.strip())
            if match is not None:
                versions.add(match.group(1))
        line = line.strip()
        if "=" in line:
            value = line.split("=", 1)[1].strip()
            if value.startswith("function anonymous("):
                # Match WG's legacy Function#toString collector. The direct
                # CFG grammar still refuses unsupported function payloads;
                # their body comments cannot select a geometry contract.
                collecting_function = True
                function_opened = "{" in value
                function_depth = value.count("{") - value.count("}")
            elif value == "{":
                depth += 1
        elif line == "}":
            depth = max(0, depth - 1)
    if len(versions) > 1:
        raise ValueError("conflicting geometry interpretation stamps")
    version = next(iter(versions), None)
    if version not in (None, NATIVE_GEOMETRY_VERSION, *TEXT_IMPORT_VERSIONS):
        raise ValueError(f"unsupported geometry interpretation {version!r}")
    return version


def text_uses_import_geometry(content: str) -> bool:
    """Select explicit saved interpretation or the historical dialect rule."""
    version = text_geometry_version(content)
    if version is not None:
        return version in TEXT_IMPORT_VERSIONS
    return re.search(r";\s*(?:Parameter|MWG) config", content, re.IGNORECASE) is None


def uses_text_import_geometry(values: Mapping[str, Any]) -> bool:
    """Recognize the bounded import contract; never guess a future version."""
    version = values.get(TEXT_IMPORT_VERSION_KEY)
    if version is None:
        return False
    if version not in TEXT_IMPORT_VERSIONS:
        raise ValueError(f"unsupported text import geometry version {version!r}")
    rule = values.get(ATH_AXIAL_RULE_KEY)
    if rule not in (None, ATH_AXIAL_LEGACY, ATH_AXIAL_CURRENT):
        raise ValueError(f"unsupported ATH axial sampling rule {rule!r}")
    return True
