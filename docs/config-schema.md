# Config Schema

Native circular terminating arcs use `OSSE-ARC` and the required root
`terminating_arc` object. See [the terminating arc contract](native-terminating-arc.md)
for the explicit attachment, tangent and curvature match, supported domain,
complete bounds and terminal fidelity. `OSSE-NATIVE` composes two or more
native features that have no legacy marker; arc plus `axial_scale`, an
authored adapter plus arc with or without `axial_scale`, a mouth
roundover plus `axial_scale`, and an authored adapter plus mouth roundover
with or without `axial_scale` are implemented. See [native OSSE composition](native-osse-composition.md).

Native circular lips use the fail-closed `OSSE-ROUNDOVER` formula marker and
`mesh.mouth_roundover_radius_mm` (zero or absent is off for ordinary formulas).
See [the native roundover contract](native-mouth-roundover.md) for its bounded
profile domain, required wall and source settings, full envelope metadata and
unsupported combinations. The marker requires a positive active radius.

This package accepts TOML, JSON, and imported ATH-style text configs. TOML and
JSON use the same section names. Text configs are parsed by
`hornlab_mesher.config_parser` into the same internal shape, then normalized by
`hornlab_mesher.config_builder.build_geometry_params`.

Fresh text imports retain `_textImportVersion = "ath-2026-09a-v2"` at the config
root and in resolved profile parameters. Preserve this field when copying,
serializing or reopening imported configurations. It selects the bounded
geometry interpretation described in [text import geometry](text-import-geometry.md);
saved v1 configurations retain their preceding geometry contract, and an unknown
version is refused. Dictionary consumers also retain `_athAxialSamplingRule` and
NAC presence as documented there. Native authored configurations omit the field.

## File Types

- `.toml` and `.tml`: parsed as TOML.
- `.json`: parsed as JSON.
- `.cfg` and `.txt`: parsed as imported ATH/WG-style text.

Unsupported extensions fail before any geometry is built.

## Parameter expressions

Numeric profile expressions accept `p` (azimuth in radians), `pi`, `e`, and
the scalar ATH C99 functions: `abs acos acosh asin asinh atan atan2 atanh
cbrt ceil copysign cos cosh deg erf erfc exp exp2 expm1 fdim floor fma max
min fmod gamma hypot ldexp lgamma log log10 log1p log2 logb nearbyint
nextafter pow rad remainder round scalbn sf sin sinh sqrt tan tanh trunc
trwd trwu`.
`deg` converts radians to degrees; `rad` converts degrees to radians.
`log` is natural logarithm. `round` rounds ties away from zero;
`nearbyint` uses ties to even (the default C rounding mode).
`sf(m,n1,n2,n3,a,b,p)` evaluates
`(|cos(m*p/4)/a|^n2 + |sin(m*p/4)/b|^n3)^(-1/n1)`.
`trwu(x0,x1,n,x)` is 0 below `x0`, 1 from `x1` on and
`sin(pi/2*(x-x0)/(x1-x0))^n` between; `trwd` is 1, 0 and the same with `cos`.
ATH V2026-09a exports verify both, the `sf` argument order, non-unit axes and odd
symmetries, plus natural `log` and `round(2.5) = 3`.
`frexp` and `modf` are refused by name because they return two values.
Only direct whitelisted function calls are allowed; attributes, builtins and
keyword arguments remain unavailable. `^` denotes exponentiation.

## Top-Level Keys

| Key | Aliases | Default | Notes |
| --- | --- | --- | --- |
| `formula` | `profile.formula`, `profile.type` | `OSSE` | Accepted values are `OSSE`, `OSSE-ADAPTER`, `OSSE-ROUNDOVER`, `OSSE-AXIAL`, `OSSE-ADAPTER-CONTROLS`, `OSSE-ADAPTER-AXIAL`, `OSSE-ARC`, `OSSE-NATIVE`, `SOURCE-DISK`, `R-OSSE`, `ROSSE`, `ICW`, `FREEFORM`, and experimental `LOOKUP`. `ROSSE` normalizes to `R-OSSE`. `OSSE-ADAPTER` requires an active authored `throat_adapter`. |
| `mode` | `mesh.mode` | `freestanding` | Accepted values are `freestanding`, `free-standing`, `free`, `bare`, `inner`, `open`, `infinite-baffle`, `ib`, `baffle`, `enclosure`, and `enclosed`. |
| `simType` | imported `ABEC.SimType` | none | When `mode` is omitted: `1` selects `infinite-baffle`, `2` selects `freestanding`. Text imports default it to `1` (`2` when an enclosure is present), matching ATH. |
| `scale` | imported `Scale` | `1.0` | Multiplies every linear geometry dimension after profile evaluation; resolutions stay in raw millimetres. |
| `throat_adapter` | `profile.throat_adapter` | absent | Native authored circular adapter; see [Throat Adapter](#throat-adapter). Supply it in only one location. |
| `axial_scale` | none | required for `OSSE-AXIAL` and `OSSE-ADAPTER-AXIAL`; optional feature of `OSSE-NATIVE` | Absolute Z factor, replacing the Z component of root `scale`; `scale` retains X/Y scaling. Refused with ordinary formulas. See [absolute axial scale](absolute-axial-scale.md) for scope, domain and fidelity. |
| `terminating_arc` | none | required for `OSSE-ARC`; optional feature of `OSSE-NATIVE` | Exact curvature-matched circular suffix after an explicit retained-body fraction; see [terminating arc](native-terminating-arc.md). |
| `output.path` | top-level `path`, `output_path`, CLI `-o` | none | Required by the CLI unless `-o/--output` is passed. |

If enclosure depth is positive, mode becomes `enclosure` even when `mode` is
omitted. `enclosure` mode requires `enclosure.depth_mm > 0`, and explicit
`freestanding` mode requires positive wall thickness (use `bare` for an
inner-only open horn). `infinite-baffle`
mode builds the coupled interior-BEM/Rayleigh-aperture surface: inner wall plus
source cap plus a planar mouth aperture cap tagged `mouth_aperture`. The mouth
rim lies exactly on z=0, the cavity lies in z <= 0, and all triangles use one
consistent interior-domain winding: source normals point +z while the aperture
normals point -z into the cavity. It has no `I1-2` mouth interface, outer wall,
baffle skin,
wall thickening, rear cap, enclosure box, or geometry in front of the baffle
plane. The aperture cap reuses the wall rim curves and defaults to mouth density
via `aperture_res_scale = 1.0`; larger values coarsen its interior.

## Sections

Accepted TOML/JSON sections:

- `profile` or `parameters`
- `throat_adapter` (also accepted inside `profile`)
- `mesh`
- `enclosure`
- `cross_section` or `crossSection`
- `morph` or `MORPH`
- `gcurve`, `GCurve`, or `GCURVE`
- `source` or `Source`
- `output`

Keys may live in their natural section or, for many legacy aliases, at the top
level. Section values win only by lookup order in `config_builder.py`; avoid
duplicate aliases with conflicting values.

## Profile Keys

Shared OSSE/R-OSSE keys:

| Canonical TOML/JSON key | Aliases | Default |
| --- | --- | --- |
| `r0_mm` | `r0` | `12.7` |
| `a_deg` | `a` | `60.0` |
| `a0_deg` | `a0` | `15.5` (`0` for text imports, the ATH default) |
| `k` | imported `OS.k`, `Term.k` | `1.0` |
| `q` | none | `0.995` for OSSE, `1.0` for R-OSSE |
| `s1` | imported block `s1` | `0.0` (mm/degree, finite, 0 through 10) |
| `s2` | imported block `s2` | `0.0` (1/mm, finite, 0 through 10) |
| `throat_ext_length_mm` | `throatExtLength` | `0.0` |
| `throat_ext_angle_deg` | `throatExtAngle` | `0.0` |
| `slot_length_mm` | `slotLength` | `0.0` |
| `driver_throat_diameter_mm` | `driverThroatDiameter`, `driverThroatDiameterMm` | none |
| `driver_throat_diameter_in` | `driverThroatDiameterIn` | none |
| `waveguide_throat_diameter_mm` | `waveguideThroatDiameter`, `waveguideThroatDiameterMm` | none |
| `waveguide_throat_diameter_in` | `waveguideThroatDiameterIn` | none |

`s1` and `s2` stretch the main axial coordinate by
`s1 * degrees(atan(s2 * x))`, leaving its radius unchanged. Either zero disables
stretch exactly; inactive normalization omits both keys and retains the legacy
geometry serialization, equality, hashes and cache identity. Active pairs
include both keys. Both must be plain finite numbers in the inclusive range
`[0, 10]`. Negative values are refused: ATH V2025-12 accepts them, but for all but very small magnitudes (s1*s2 below about -pi/180) they fold the profile back through the throat. Native JSON strings, expression strings and per-azimuth forms are
refused with `ConfigError` saying “per-azimuth throat stretch is not supported
yet”, including expressions that evaluate to zero and a pair with a zero
companion. ATH text numeric tokens are accepted as numbers. The bound limits
added displacement to 900 mm and keeps the map finite for finite coordinates.
They belong inside `R-OSSE`/`OSSE` ATH blocks and are refused on other profile
families (an ICW seed may contain numeric coefficients). Total-length helpers
and `L` remain unstretched sampling parameters; physical dimensions come from
the point grid.

One composition refusal rule applies to native JSON/dict configs and ATH text:
active OSSE slots, rotation with a prefix, R-OSSE rotation or explicit `Length`,
and guiding curves with a prefix or rotation are unsupported. With active
stretch, Slot.Length, Rot, throat extension length/angle and every guiding-curve
input must be plain finite numbers. Expressions, including zero identities,
raise `ConfigError`: “throat stretch does not support per-azimuth <name> yet”.
Composition activity uses exact numeric comparisons with zero. In-block and
top-level OSSE rotation obey the same rule. Discontinuous joins, floating-point
loss of axial ordering and nonadjacent meridian intersections or contacts,
including source/driver and mouth endpoints, also raise `ConfigError` before a
consumer runs. Resolve, both preview levels, solve mesh and STEP share that
error contract. With active stretch, solve and STEP use matching quadrant
patches and axial knot weighting; stretch-off retains the previous fitting path.

See [the geometry contract](geometry-contract.md#r-osse-s--os-se-s-throat-stretching)
for the measured ATH evidence and finite meridian-validation tolerance. With
stretch inactive, v2 imported OSSE honors only top-level `Rot`; an in-block
`Rot` is ignored with a named warning, as measured on ATH V2025-12 and
V2026-09a. Numeric and expression-valued top-level rotations remain supported. The existing inactive OSSE-block slot discrepancy against
ATH V2025-12 is recorded in the geometry contract. Supplied s1/s2 entries,
including null, are scanned at top level and in every native mapping section
before precedence; FREEFORM and ICW refuse every such entry. An ICW seed may
contain numeric OSSE/R-OSSE stretch coefficients.

Driver adapter keys are convenience inputs for OSSE/R-OSSE. When both driver
and waveguide throat diameters are provided, `r0` anchors the main waveguide
throat radius and the extension tapers backward to the driver throat. The
extension is derived from either `throatExtAngle` or `throatExtLength`. If both
extension length and angle are provided, they must reach the requested
waveguide throat diameter.

In text imports, `Throat.Diameter` supplies half its value as the throat radius
when `r0` is omitted. It must be a positive finite numeric value in millimetres
whose halved value remains positive. Blank, malformed, expression-valued and
nonpositive diameters raise `ConfigError` instead of using the default radius,
including when `r0` is supplied. An explicit `r0` keeps precedence over a valid
`Throat.Diameter`.

OSSE-only keys:

| Canonical TOML/JSON key | Aliases | Default |
| --- | --- | --- |
| `L_mm` | `L` | `120.0` (mandatory for text imports) |
| `n` | none | `4.0` |
| `s` | none | `0.0` (`0.7` for text imports, the ATH default) |
| `rot_deg` | `rot` | `0.0` |
| `h` | imported `OS.h` | `0.0` |

`h` adds a half-sine bulge `h * sin(pi * t)` in millimetres over the whole
axial length, extension and slot included; it vanishes at the throat and the
mouth. `OS.h` is not an ATH key (ath.exe ignores it); the text importer honours
it because Waveguide Generator writes it. With an active guiding curve the
coverage angle is solved so that the bulged wall meets the curve.

OSSE refuses `L <= 0`, `n <= 0` or `q <= 0` while the termination term is on (`s != 0`), and, in total length mode,
`Slot.Length >= Length`; each of these used to switch part of the profile off
silently.

R-OSSE-only keys:

| Canonical TOML/JSON key | Aliases | Default |
| --- | --- | --- |
| `R_mm` | `R` | `150.0` |
| `tmax` | none | `1.0` |
| `m` | none | formula default when omitted |
| `r` | none | formula default when omitted |
| `b` | none | formula default when omitted |

`tmax` truncates the main R-OSSE curve at `t = tmax`, and must be positive.
A throat extension or slot is prepended to the truncated curve without changing
it: the main curve and its mouth are the same with and without the prefix, as in
ATH.

ICW keys:

| Canonical TOML/JSON key | Aliases | Default |
| --- | --- | --- |
| `r0_mm` | `r0` | `12.7` |
| `a0_deg` | `a0` | `15.5` |
| `termination` | none | `flat_baffle` |
| `L_mm` | `L` | `120.0` for `flat_baffle`; omitted for rollback unless configured |
| `R_mm` | `R` | `150.0` for `flat_baffle`; omitted for rollback unless configured |
| `r_aperture` | none | none |
| `x_aperture` | none | none |
| `depth` | none | none |
| `x_setback` | none | none |
| `coverage_angle` | `coverage_angle_deg` | none |
| `hold_start` | none | none |
| `hold_end` | none | none |
| `kappa0` | none | none |
| `n_coeff` | none | ICW kernel default |
| `theta1` | `theta1_deg` | none |
| `kappa_abs_max` | none | none |
| `dkappa_ds_abs_max` | none | none |
| `theta_max_deg` | none | none |
| `pin_mouth_radius` | none | false |
| `icw_seed` | none | none |
| `icw_coeffs` | none | none |
| `icw_S` | none | none |

ICW is not available through ATH text import. Configure it through TOML, JSON,
or direct dict input. ICW always samples uniformly in normalized arc length and
rejects `sampling_mode = "zmap"` / `z_map_points`.

### FREEFORM

Select this family with `formula = "FREEFORM"`. FREEFORM is available through
TOML, JSON, and direct dict input, not ATH-style text import. Its H and V
meridians and cross-section schedule live inside `[profile]`:

```toml
formula = "FREEFORM"

[profile]
profileH = { points = [[0.0, 12.7], [60.0, 80.0], [120.0, 160.0]], throatAngleDeg = 15.5, mouthAngleDeg = 70.0 }
profileV = { points = [[0.0, 12.7], [60.0, 60.0], [120.0, 110.0]], throatAngleDeg = 15.5, mouthAngleDeg = 60.0 }
crossSections = [
  { t = 0.0, shape = "circle" },
  { t = 0.4, shape = "rounded_rectangle", cornerRadiusMm = 5.9 },
  { t = 1.0, shape = "rounded_rectangle", cornerRadiusMm = 5.9 },
]
```

`profileH` and `profileV` are both required. Each profile accepts these keys:

| Key | Default | Validation and meaning |
| --- | --- | --- |
| `points` | required | List of 2-64 anchors. A row is `[z, r]` or `[z, r, angleDeg]`, or an object as below; `z` and `r` are millimetres. Values must be finite, radii must be positive, and z values must be strictly increasing. A four-element row (the removed per-anchor `strength`) is refused. |
| `throatAngleDeg` | top-level/profile `a0_deg` or `a0`, otherwise `15.5` | Endpoint tangent angle in degrees from the +z axis, in `[-90, 90]`. |
| `mouthAngleDeg` | direction of the last anchor chord | Endpoint tangent angle in degrees from the +z axis, in `[-90, 90]`. |

Any other profile key is refused as unknown; that includes the removed
`throatTangentScale` and `mouthTangentScale`. Tangent speeds are solved
automatically.

An anchor-row `angleDeg` overrides the corresponding automatically derived
tangent. Interior anchor angles must be strictly inside `(-90, 90)`; endpoint
angles may equal either limit. An endpoint row with an explicit angle overrides
its block-level angle.

Object rows may be mixed with positional rows:

```json
{"z": 40, "r": 30, "join": "corner", "angleDeg": 20,
 "angleOutDeg": 50, "handleIn": [-8, -3], "handleOut": [10, 12]}
```

Only `z`, `r`, `join`, `angleDeg`, `angleOutDeg`, `handleIn`, and `handleOut`
are accepted; unknown keys are refused by name. `z` and `r` are required.
JSON null means absent for `angleDeg`, `angleOutDeg`, `handleIn` and `handleOut`.
`join` is `smooth` (default) or `corner`. Handles are finite `[dz, dr]` vectors
in millimetres relative to the anchor. `handleIn` is forbidden on the first
anchor, `handleOut` on the last. Two explicit smooth handles must be nonzero,
collinear and opposite within `1e-9` radians. `angleOutDeg` is legal only at an
interior corner, in `(-90, 90)` degrees.

Explicit handles win on their own side. An endpoint's own `angleDeg` wins over
its join; otherwise a corner follows the chord and ignores the block endpoint
angle. At an interior corner `angleDeg` sets incoming and outgoing, with
`angleOutDeg` overriding outgoing; a side without an angle uses its own chord
at one-third length. Smooth automatic tangents retain the PCHIP model; with one explicit handle,
the other side follows that handle's tangent line to retain a smooth join.
Explicit handles are never shrunk and require only monotone z and positive r.
Radius overshoot is a shrink target for automatic handles. A mixed span with
only overshoot remaining at the automatic handle's minimum is accepted with
a report and curve-query warning. Both-automatic spans retain all guards.
Invalid spans name their plane, index and z range. Adjacent chord-default
corners produce exact straight spans.

Default smooth objects retain the legacy evaluation path. Non-default joins,
outgoing angles or handles enable local cubic Béziers. Corner profiles can be
queried with `freeform_profile_curves` and edited with
`freeform_insert_anchor(profile, z=..., default_throat_angle_deg=...)`. The required
default throat angle must equal the build/query `a0` (15.5 if omitted).
Grid, mesh and STEP builds support corner joins through split OCC patches in
all FREEFORM wall modes. Endpoint corners need no interior split. Interior
corner positions (the union of H and V) must be at least 1 mm apart; this
fixed geometric floor is independent of mesh density. Unsafe
freestanding mitres and a built OCC slope error above 0.5 degrees at the
refinement cap refuse with the corner z named. Corner walls always use
approximating split patches, so a profile with any corner refuses
`mesh.surface_fit = "interpolate"`, `mesh.topology = "legacy"` and
`mesh.preserve_grid = true` instead of ignoring them; the defaults and an
explicit `surface_fit = "approximate"` are accepted. Freestanding corner builds
refine the thin mouth-rim and rear-return strips and the tight outer rings, so
a steep corner horn may need a larger `max_triangles`. Smooth profiles with
handles retain the existing wall path. See the FREEFORM joins subsection
in [geometry-contract.md](geometry-contract.md) for the curve-query and exact
insertion APIs.

The two planes must have the same first and last z values (within `1e-9` mm)
and equal first radii (within `1e-6` mm). The first anchor is the throat; use
`z = 0` mm for the throat coordinate. The last anchor is the planar mouth, and
the H and V mouth radii may differ.

Every spline segment is rejected when its radius leaves the range of its two
anchor radii (beyond a small tolerance); positive-radius and forward-z guards
also apply. The removed `overshootPolicy` key is refused, whether it is given in
`[profile]` or at the top level. The one FREEFORM profile-level policy key is:

| Key | Default | Accepted values | Meaning |
| --- | --- | --- | --- |
| `inflectionPolicy` | `warn` | `warn`, `reject` | Reports significant reverse-curvature spans, or rejects the first such span. The removed value `allow` is not accepted. |

`crossSections` is a list of 2-32 axial shape stations. If omitted, it defaults
to a circle at `t = 0` and an ellipse at `t = 1`. Station `t` is normalized
axial position in `[0, 1]`; values must be strictly increasing, the first must
be `0`, and the last must be `1`. The first shape must be `circle` or
`ellipse`; `circle` is accepted at any station.

| `shape` value | Per-shape keys | Validation and meaning |
| --- | --- | --- |
| `circle` | none | Another spelling of the exponent-2 outline (`ellipse`); it is circular only where the local H/V radii are equal. |
| `ellipse` | none | Exponent-2 outline using the local H/V radii as semi-axes. |
| `superellipse` | `exponent` (default `2.0`) | Exponent must be in `[2, 16]`. |
| `rounded_rectangle` | required `cornerRadiusMm` | Absolute corner radius in millimetres. `cornerRatio` was removed and is rejected. |

For a rounded-rectangle station, `cornerRadiusMm` must be positive and must be
between 2% and 100% of `min(r_H, r_V)` at that station. Validation also covers
the station's adjacent blend spans: its smootherstep contribution multiplied
by the requested corner radius may not exceed the local minimum semi-axis. A
hold has full contribution throughout its span, so its radius must remain valid
over that entire span. The rejection identifies the binding `t`/z location and
the maximum feasible station radius.

Adjacent stations with the same complete descriptor hold that outline between
their two positions; for example, two `rounded_rectangle` stations with the
same `cornerRadiusMm` hold one absolute corner radius. Their `t` values are
still different because duplicate station positions are invalid. Different
descriptors blend with C2 smootherstep,
`6u^5 - 15u^4 + 10u^3`, over their station span.

FREEFORM uses the shared mesh sampling keys, with these additional rules:

- `angular_segments` (default `64`) sets the base azimuth budget;
  `corner_segments` (default `0`) adds rounded-corner sampling pressure.
- `length_segments` (default `32`) sets the base axial sampling. Every H/V
  anchor z and cross-section station is merged into the axial grid exactly.
- `sampling_mode` may be uniform (`uniform`, `linear`, `canonical`, or
  `default`) or a custom z-map (`zmap`, `z-map`, `custom`, `custom-zmap`, or
  `custom-z-map`). `z_map_points` selects the custom map. ATH parity sampling
  and ATH sampling modes are rejected for FREEFORM.
- Acoustic fitting refines those geometry samples against chord and sagitta
  limits derived from `throat_res_mm` and `mouth_res_mm`; it does not rewrite
  the requested mesh element sizes.

Ingest rejects non-convex station blends; a rectangle morph target may pass
through non-convex outlines, as it does for OSSE (see the geometry contract).
Freestanding builds with positive `wall_thickness_mm` also run a full-surface
principal-curvature guard and then check the generated outer offset for normal
flips and self-intersections. A
positive rounded-cap `source.source_radius_mm` must be at least the FREEFORM
throat radius. Active morph targets use the shared morph evaluator on the
`crossSections` outline. Guiding curves are rejected; FREEFORM likewise
rejects non-default legacy cross-section exponent/aspect, rotation, `h`,
throat extensions, and slot length.

Formula-specific keys are rejected when used with the other formula. For
example, `R_mm`, `m`, `r`, `b`, and `tmax` are invalid with `OSSE`, while
OSSE-only `n`, `s`, and `rot_deg` are invalid with `R-OSSE`. ICW rejects the
OSSE/R-OSSE shape keys at top level; put a seed formula inside `icw_seed` when
you want ICW to fit an existing OSSE/R-OSSE meridian.

Numeric profile keys may be numbers or expression strings. Expression strings
are evaluated later by the profile layer where supported.

## Throat Adapter

Native JSON and TOML accept `throat_adapter` at the top level or inside
`profile`, but refuse duplicate locations. Active mode requires
`formula = "OSSE-ADAPTER"`, `mode = "bare"`, and an explicit flat source
(`source.source_shape = 0`). Under `OSSE-NATIVE` the adapter must be at the
root; with a mouth roundover it takes the lip's freestanding wall (see
[mouth roundover](native-mouth-roundover.md#roundover-with-a-throat-adapter)). The initial construction supports circular
scalar OSSE profile 1 with zero termination strength.

| Key | Required value or meaning |
| --- | --- |
| `mode` | `authored` activates the adapter; `off` retains ordinary `OSSE` geometry. |
| `contract_revision` | Integer `1`; defaults to `1` when omitted. |
| `driver_exit_diameter_mm` | Positive driver opening diameter. |
| `exit_half_angle_deg` | Driver tangent angle from the forward axis. |
| `length_mm` | Positive axial distance from the driver plane to the body join. |
| `join_t` | Original-body join station, `0 <= join_t < 1`, leaving a resolvable retained body. |
| `driver_handle_mm` | Positive driver tangent handle length. |
| `body_handle_mm` | Positive body tangent handle length. |

All six controls are required finite numbers in authored mode. Unknown
fields, modes and contract revisions refuse. Ordinary `OSSE` with an active
payload, or `OSSE-ADAPTER` without an active payload, also refuses. To disable
the adapter, select ordinary `OSSE` and omit the object or use `mode = "off"`.
Inactive controls do not affect geometry or construction identity.

Unsupported compositions and controls that cannot satisfy the numeric or
geometric validity bounds refuse before construction. See the
[native adapter contract and example](native-throat-adapter.md) for exact
scope, numeric bounds, tangent handles, shared preview/mesh/STEP construction,
and export limitations.

## Cross Section

Use `[cross_section]` or `[crossSection]`.

| Key | Aliases | Default | Notes |
| --- | --- | --- | --- |
| `exponent` | `profile.exponent`, top-level `cross_section_exponent` | `2.0` | Superellipse exponent. |
| `aspect_ratio` | `aspectRatio` | `1.0` | Width-to-height scaling. |

The section scales only the wall's growth past the throat: at each azimuth the
radius is `r_t + (r - r_t) * scale`, where `r_t` is the throat radius (the end
of any throat extension and slot). The throat stays the circle the profile
defines, so a compression driver still fits it; the extension and slot stay
round too.

## Mesh Keys

| Canonical TOML/JSON key | Aliases | Default | Notes |
| --- | --- | --- | --- |
| `angular_segments` | `angularSegments` | `64` | Geometry sampling for the fitted acoustic surface; it does not directly set BEM element count. |
| `corner_segments` | `cornerSegments` | `0` | Grows the angular point budget for rounded-rectangle morphs; the corner arc itself always carries four profiles per quadrant. Current ATH imports instead keep the budget and give the arc `max(3, CornerSegments - 1)` intervals (default 6 when absent). |
| `length_segments` | `lengthSegments` | `32` | Geometry sampling for the fitted acoustic surface; it does not directly set BEM element count. |
| `sampling_mode` | `samplingMode` | `uniform` or `zmap` | Defaults to `zmap` when `z_map_points` is set. Text imports default to `ath-default-zmap`. |
| `vertical_offset_mm` | `verticalOffset` | `0.0` | Rigid +y translation applied after `scale`. |
| `ath_parity_sampling` | `athParitySampling` | `false` | Forces `ath-default-zmap`. |
| `z_map_points` | `zMapPoints`, `zmapPoints`, `ZMapPoints` | none | Full sample map or x,y control pairs in `[0, 1]`. Control pairs may include `(0,0)` and `(1,1)` explicitly; omitted endpoints are added. Endpoint coordinates must agree, x must strictly increase and y must not decrease. Both explicit endpoint pairs select controls even when the value count equals n+1; use `zMapKind = "samples"` to explicitly select a full sample map with repeated endpoint samples. |
| `wall_thickness_mm` | `wall_thickness`, `wallThickness` | `6.0` freestanding (`5.0` for text imports), `0.0` otherwise | Forced to `0.0` for `bare`, `enclosure`, and `infinite-baffle`. |
| `quadrants` | none | `1234` | `1`, `12`, `14`, and `1234` are supported by the sampler. |
| `throat_res_mm` | `throat_res`, `throatResolution` | `4.0` (`5.0` for text imports) | Mesh density, not grid shape. |
| `mouth_res_mm` | `mouth_res`, `mouthResolution` | `26.0` (`8.0` for text imports) | Mesh density, not grid shape. |
| `rear_res_mm` | `rear_res`, `rearResolution` | `15.0` | Mesh density, not grid shape. |
| `aperture_res_scale` | `apertureResolutionScale`, `aperture_cap_coarsening`, `apertureCapCoarsening` | `1.0` | Infinite-baffle aperture-cap interior size multiplier relative to `mouth_res_mm`; the welded rim keeps mouth density. |
| `subdomain_slices` | `subdomainSlices` | empty | Comma/list of requested point-grid ring indices for interfaces. If the acoustic fit changes the axial grid density, indices are relocated to preserve their normalized axial positions. Imported ATH `Mesh.SubdomainSlices` are shifted by one (ATH slice `k` is grid ring `k + 1`; the last slice is the mouth). |
| `interface_offset_mm` | `interfaceOffset` | `0.0` | Comma/list of finite non-negative interface protrusion depths. With slices, zero builds a planar partition on the requested ring. A positive single offset without slices places the interface at the mouth ring; zero without slices leaves interfaces disabled. Imported ATH configs that set slices but omit the offset use ATH's 5 mm default. |
| `interface_res_mm` | `interface_res`, `interfaceResolution` | falls back to `mouth_res_mm` | Mesh density for interface surfaces; ATH treats `Mesh.InterfaceResolution` as obsolete. |
| `topology` | `topology_mode`, `topologyMode` | `acoustic` | `acoustic` separates geometry samples from BEM topology. `legacy` retains ATH/parity patch and grid semantics. |
| `surface_fit` | `surfaceFit` | `auto` | B-spline fitting mode for the acoustic wall patches. `auto` is `interpolate` everywhere it is meshable and `approximate` on FREEFORM. `approximate` hands the sampled grid to OCC as control points; `interpolate` solves for poles whose surface passes through the grid. An explicit `interpolate` is refused on FREEFORM profiles. See below. |
| `preserve_grid` | `preserveGrid` | `false` | Legacy faceted point-grid topology. Requires `topology = "legacy"`; rejected in ordinary acoustic mode. |
| `scale_to_metres` | `scaleToMetres` | `true` | Final `.msh` units are metres when true. |
| `max_triangles` | `maxTriangles` | `18000` | Full-domain-equivalent triangle ceiling. Estimated gross overruns fail before meshing and realized overruns fail before return. Sizes are never rewritten. |
| `allow_large_mesh` | `allowLargeMesh` | `false` | Explicitly bypasses both triangle-limit checks without changing any mm target. The CLI equivalent is `--allow-large-mesh`. |

`BuildResult` reports `quadrants`, the matching `native_symmetry_plane` solver
flag for reduced grids (`1` -> `yz+xz`, `12` -> `xz`, `14` -> `yz`; full
grids -> `None`), and a `mesh_report` with realized per-group edge statistics.
The mesher does not derive or report frequency validity. Infinite-baffle
supports `1`, `12`, `14`, and `1234`; its reduced-domain
open edges are expected to lie only on the matching native cut plane(s), so
`native_check_open_edges` remains true.
Removed frequency/EPW and curvature-sizing keys raise `ConfigError` with a
migration hint; they are never silently ignored.

Sampling modes accepted by the profile layer:

- `uniform`, `linear`, `canonical`, `default`
- `ath`, `ath-parity`, `ath-zmap`, `ath-default`, `ath-default-zmap`,
  `default-zmap`

### `mesh.surface_fit`

Three values are accepted; anything else raises `ConfigError`.

- `auto` (default) resolves to `interpolate` on every profile that can be meshed
  with it, and to `approximate` on FREEFORM. Naming either mode explicitly pins
  it.
- `approximate` hands the sampled profile grid to `occ.addBSplineSurface` as
  control points. OCC treats them as poles, not as points the surface passes
  through, so the meshed wall hangs systematically *inside* the sampled one. The
  bias does not shrink with mesh refinement.
- `interpolate` instead solves for the poles whose surface passes through the
  sampled grid. The solve is separable and exact to machine precision, adds no
  control points, and therefore leaves the triangle count essentially unchanged.

Complete scalar rectangular morphs additionally refine the mouth fit stations.
The CAD/STEP mouth and solve-mesh nodes are held to **0.6 mm sharp / 0.15 mm
rounded** against the effective analytic outline using dense sampled curve
checks. Solve-mesh edges between nodes still chord corners at coarse resolution
(for example **4.3–6.2 mm** to the fine preview mouth at default resolution on
sharp/R10 OSSE). User resolution governs those linear edges; the mouth bound
does not cover emitted edges, whole walls or outer shells. Circular targets,
FREEFORM, expressive/incomplete morphs and approximate fits are exempt. If
refinement exceeds 1024 profiles, coarsen throat/mouth resolution by increasing
the mm values or round the corners.

`auto` became the default on the evidence below. Measured against a dense
analytic surface over twelve ATH reference configs, `interpolate` moves the
median `rms x triangles` -- the equal-cost accuracy comparison, since deviation
scales as one over triangle count -- from 0.93x of ATH's to 1.24x, improving
eleven of the twelve. Triangle count moves by at most 4%. Two configs regress and
are recorded rather than hidden: `Tritonia-V`'s maximum deviation rises from
0.806 mm to 1.057 mm, and `test4_morph_only_noshrink` loses 9% of per-triangle
efficiency at a `Morph.FixedPart` junction while its maximum improves 1.252 mm to
0.784 mm.

Measured on `examples/osse-freestanding.toml`, inner acoustic wall against a
4000-segment analytic meridian:

| `surface_fit` | triangles | rms | p95 | p99 |
| --- | --- | --- | --- | --- |
| `approximate` | 2800 | 0.280 mm | 0.378 mm | 0.432 mm |
| `interpolate` | 2872 | 0.161 mm | 0.200 mm | 0.261 mm |

Two limits apply. (A third, that every symmetry-reduced domain tore open at
the source, was a defect rather than a limit and is fixed -- see
`docs/builder-invariants.md`.)

- `interpolate` is refused on FREEFORM profiles. Their deliberate creases make
  the interpolating patch fit unmeshable — Gmsh grinds past ten minutes inside
  `mesh.generate` rather than failing — so the geometry constructor raises
  instead of hanging.
- Only the acoustic wall changes fit. The outer shell always keeps
  `approximate`, because `outer_topology` splices the rear rim on as a
  deliberate sharp corner that a cubic interpolant overshoots.

The default stays `approximate` because `interpolate` moves the nodes of every
acoustic mesh.

## Experimental LOOKUP Profiles

`formula = "LOOKUP"` accepts `lookupProfile` or `lookup_profile` in TOML/JSON
as an ordered list of `[z_mm, r_mm]` samples. This is a compatibility input for
archived/generated configs, not a stable public mesh-builder API.
- `zmap`, `z-map`, `custom`, `custom-zmap`, `custom-z-map`

## Enclosure Keys

Use `[enclosure]`. A positive `depth_mm` enables enclosure topology.

| Canonical TOML/JSON key | Aliases | Default |
| --- | --- | --- |
| `depth_mm` | `depth`, `encDepth` | `0.0` |
| `space_l_mm` | `space_l`, `left_margin_mm` | `25.0` |
| `space_t_mm` | `space_t`, `top_margin_mm` | `25.0` |
| `space_r_mm` | `space_r`, `right_margin_mm` | `25.0` |
| `space_b_mm` | `space_b`, `bottom_margin_mm` | `25.0` |
| `edge_mm` | `edge`, `encEdge` | `18.0` |
| `edge_type` | `edgeType`, `encEdgeType` | `1` |
| `plan_type` | `planType`, `encPlanType` | `1` |
| `plan_n` | `planN`, `encPlanN` | `2.0` |
| `depth_margin_mm` | `depth_margin`, `encDepthMargin` | `1.0` |
| `front_mesh_size_mm` | `frontMeshSize`, `enc_front_resolution`, `encFrontResolution` | none |
| `back_mesh_size_mm` | `backMeshSize`, `enc_back_resolution`, `encBackResolution` | none |

Native `space_l_mm` and `space_r_mm` are the viewer's left (-x) and right (+x)
margins. V2 imported ATH `Spacing` is +x,+y,-x,-y and maps to right, top, left,
bottom; saved v1/native text keeps its authored left, top, right, bottom order.

`plan_type`: `1` rounded rectangle, `2` ellipse, `3` superellipse.
`edge_type`: `1` rounded fillet, `2` chamfer.

Enclosure front/back mesh sizes may be scalar values or comma-separated
quadrant lists in the order q1 (+x, +y), q2 (-x, +y), q3 (-x, -y), q4 (+x, -y).
A list shorter than four repeats its last value, as ATH does: `8,12` is
`8,12,12,12`. An entry that is present but not a positive number falls back to
`mouth_res_mm`, and a list that cannot be read at all uses `mouth_res_mm` for
all four.

## Morph Keys

Use `[morph]` or `[MORPH]`.

| Canonical TOML/JSON key | Aliases | Default |
| --- | --- | --- |
| `morph_target` | `morphTarget` | `0` |
| `morph_width_mm` | `morphWidth` | `0` |
| `morph_height_mm` | `morphHeight` | `0` |
| `morph_corner_mm` | `morphCorner` | `0` |
| `morph_rate` | `morphRate` | `3.0` |
| `morph_fixed` | `morphFixed` | `0` |
| `morph_allow_shrinkage` | `morphAllowShrinkage` | `0` |

`morph_width_mm` and `morph_height_mm` are full widths (the target
half-dimensions are half of them). ATH text imports spell the two dimensions
`Morph.TargetWidth` and `Morph.TargetHeight`. A negative `morph_rate` is
refused; rates from 0 to 1 are accepted. A throat extension and a slot are never
morphed. ATH text imports follow ath.exe instead for two morph details: an
absent `Morph.FixedPart` means 0.2 (ATH's effective default), and the slot is
morphed like the rest of the horn. See `docs/geometry-contract.md` for
target-shape semantics.

## Guiding Curve Keys

Use `[gcurve]`, `[GCurve]`, or `[GCURVE]`.

Guiding curves are supported for OSSE only. R-OSSE configs with an active
guiding curve are rejected instead of silently ignoring the keys.

| Canonical TOML/JSON key | Aliases | Default |
| --- | --- | --- |
| `gcurve_type` | `gcurveType` | `0` |
| `gcurve_width_mm` | `gcurveWidth` | `0` |
| `gcurve_aspect_ratio` | `gcurveAspectRatio` | `1` |
| `gcurve_dist` | `gcurveDist` | `0` |
| `gcurve_rot_deg` | `gcurveRot` | `0` |
| `gcurve_sf` | `gcurveSf`, `gcurveSF` | empty string |
| `gcurve_se_n` | `gcurveSeN` | `3` |
| `gcurve_sf_a` | `gcurveSfA` | `1` |
| `gcurve_sf_b` | `gcurveSfB` | `1` |
| `gcurve_sf_m1` | `gcurveSfM1` | `4` |
| `gcurve_sf_m2` | `gcurveSfM2` | none |
| `gcurve_sf_n1` | `gcurveSfN1` | `2` |
| `gcurve_sf_n2` | `gcurveSfN2` | `2` |
| `gcurve_sf_n3` | `gcurveSfN3` | `2` |

## Source Keys

Use `[source]` or `[Source]`.

| Canonical TOML/JSON key | Aliases | Default | Notes |
| --- | --- | --- | --- |
| `source_shape` | `sourceShape` | `1` | `0` builds a flat disc/sector source; `1` builds a rounded cap source. |
| `source_radius_mm` | `sourceRadius` | `-1` | Positive values override the automatic cap radius. |
| `source_curv` | `sourceCurv` | `0` | `-1` flips rounded source cap curvature direction. |

`sourceVelocityProfile` is imported from text configs but is not currently used
by the mesh builder.

`sourceVelocity` (ATH `Source.Velocity`) selects the velocity direction of the
driving elements rather than any geometry: `1` is normal to the element surface
and `2` is axial (pistonic motion along z). The cap or disc is meshed
identically either way. Both values are accepted and recorded on the parsed
config for consumers that model velocity direction; `1` is ATH's default.
The exported `.msh` cannot carry the distinction: a solver must also read the
parsed source direction to apply axial motion.

## ATH Text Import Boundary

Fresh external imports select `ath-2026-09a-v5`. Explicit saved v2 to v4 stamps
and persisted v2 to v4 dictionaries keep their version without migration. V3 inherits
the v2 defaults below, and enables the ATH transform/sampling corrections
in [ATH import controls](ath-import-controls.md). V4 inherits v3 and adds ATH's
rectangle morph on an R-OSSE whose depth varies slightly around the mouth, its
automatic source cap and its sharp enclosure edge. V5 inherits v4 and either
builds ATH's wall or refuses the file by the name of a setting; see
[what v5 changes](text-import-geometry.md#v5-match-ath-or-refuse).
Switching an existing design to a newer stamp is an explicit geometry change;
loading it never switches the stamp.

V2 ATH V2026-09a import defaults differ from native authoring: OSSE `a=45`,
`a0=0`, `s=0.5`; R-OSSE `R=200`, `a=40`, `a0=0`, `r=0.25`, `m=0.9`,
`b=0.4`, `q=3.5`. OSSE-block `r0` must be a literal signed decimal number,
optionally with an exponent. Non-literal values are refused by name because
ATH reads only their leading number (v5 imports use that number, with a
warning). R-OSSE expressions and saved v1/native text
retain normal expression evaluation. V2 R-OSSE imports with an active morph
follow the measured ATH V2026-09a construction. Saved v1 imports retain their earlier defaults,
OSSE-block rotation precedence, left/top/right/bottom Spacing order, whole
extension rotation, and R-OSSE morph construction; materially warped rears
retain the previous refusal. See [the versioned contract](text-import-geometry.md)
for the v1 baseline and complete v2 rules.

Text import supports OSSE and R-OSSE blocks plus selected flat ATH keys, and
refuses every item it does not read (see "Items the importer refuses" below).
ICW is not part of the ATH text format and is rejected there. The
parser strips semicolon comments and accepts block syntax such as:

```text
OSSE = {
  Length = 120
  Coverage.Angle = 60
}
```

Imported text mappings include:

- Topology: `ABEC.SimType` (1 = infinite baffle, the ATH default when the key
  is omitted; 2 = free standing; an enclosure implies 2; explicit 1 plus an
  enclosure is rejected).
- Geometry transforms: flat `Scale` (multiplies all linear geometry after
  profile evaluation), constant positive `Scale.Z` (overrides `Scale` on z
  for v3 imports), and `Mesh.VerticalOffset` (+y translation after scale).
- Profile: `Coverage.Angle`, `Throat.Angle`, `Throat.Diameter`,
  `Length`, `Term.n`, `Term.s`, `Term.q`, `Term.k`, `OS.k`,
  `Throat.Ext.Length`, `Throat.Ext.Angle`, `Slot.Length`, `Rot`, `OS.h`
  (a Waveguide Generator extension; ATH ignores it), and R-OSSE
  `R`, `m`, `b`, `r`, `tmax`. `Length` is mandatory for OSSE imports.
- Mesh: `Mesh.AngularSegments`, `Mesh.CornerSegments`,
  `Mesh.LengthSegments`, `Mesh.WallThickness`, `Mesh.VerticalOffset`,
  `Mesh.Quadrants`, `Mesh.ThroatResolution`, `Mesh.MouthResolution`,
  `Mesh.RearResolution`, `Mesh.SubdomainSlices` (shifted by one onto grid
  rings), `Mesh.InterfaceOffset`, `Mesh.InterfaceResolution`,
  `Mesh.SamplingMode`, `Mesh.ZMapPoints`, and v3 `Mesh.ThroatExtSegments`
  (1–4096 extension intervals, default 10; the old `ThroatSegments` spelling
  is refused). See [ATH import controls](ath-import-controls.md).
- `NAC`: a finite integer. Its presence suppresses the angular corner-budget
  addition. Its value controls ATH's ring-spline splitting only and is ignored
  with a warning naming `NAC`; 0, 4, 10 and 25 give identical mesher grids.
- Morph: `Morph.*`, `MORPH.*`, `[Morph]`, and `[MORPH]` for
  `Morph.TargetShape`, `Morph.TargetWidth`, `Morph.TargetHeight`,
  `Morph.CornerRadius`, `Morph.Rate`, `Morph.FixedPart`, and
  `Morph.AllowShrinkage` (which accepts ATH boolean literals). New imports
  refuse `Morph.TargetShape = 3`: ATH builds no morph for it.
- Guiding curve: `GCurve.*`, `GCURVE.*`, `[GCurve]`, and `[GCURVE]`.
- V5 imports read the morph and the guiding curve only from `Morph.<name>` and
  `GCurve.<name>`, as ATH does. The block and upper-case spellings above are
  ignored there with a warning; saved designs still use them.

Names outside those two namespaces' ATH vocabularies — `Morph.Width`,
`Morph.Height`, `GCurve.Distance` — are ignored with a warning naming the value
that went unused and the canonical key, because ATH ignores them too and
meshes the config anyway. Rename them (`Morph.Width` -> `Morph.TargetWidth`,
`Morph.Height` -> `Morph.TargetHeight`, `GCurve.Distance` -> `GCurve.Dist`) to
get the geometry they were written for; leaving them alone keeps ATH's
geometry. Unrecognised `Mesh.*` keys are refused instead, since a mesh key that
silently falls back to a default changes the mesh with nothing to show for it.
- Enclosure: `Mesh.Enclosure.Depth`, `EdgeRadius`, `EdgeType`,
  `FrontResolution`, `BackResolution`, and `Spacing` as four comma-separated
  margins in +x,+y,-x,-y order under v2; saved v1/native CFGs keep
  left/top/right/bottom order. Without `EdgeRadius` v4 and v5 imports get ATH's sharp
  edge; saved designs keep theirs. A new import without `Depth` gets ATH's box,
  from the mouth edge to 100 mm behind z = 0. It needs no other member in the
  `Mesh.Enclosure` block, but `ABEC.SimType = 2` when the block is empty. A
  horn whose mouth cannot be measured then gets no box, with a warning.
  Without `Spacing` a new import gets ATH's 10 mm margins; saved designs with a
  `Depth` keep 25 mm.
- Source: `Source.Shape` (translated from the ATH enum, where 1 = cap and
  2 = flat disc, to the internal 1 = cap / 0 = flat disc convention),
  `Source.Radius`, `Source.Curv`, `Source.Velocity` (direction enum: 1 is normal
  to the element surface, 2 is axial motion), and `Source.VelocityProfile`.
  Multi-source models are refused: `Source.Contours`, `LFSource*`, and the
  indexed `Source.Velocity.<n>` form.

Text imports inject ATH's own defaults for omitted keys instead of the native
TOML/JSON defaults: `Throat.Angle` 0, `Term.s` 0.5 (measured; the 4.8.2 guide's 0.7
is not what ATH builds), `Mesh.WallThickness` 5,
`Mesh.ThroatResolution` 4, `Mesh.MouthResolution` 8, `Mesh.RearResolution`
15, and `Morph.CornerRadius` 35 when a morph target is set. The default
sampling mode is `ath-default-zmap` (for OSSE a cubic bezier with control
points `(0.5, 0.1)` and `(0.5, 0.95)` fitted against ATH reference grids).

Deliberate deviation: `Mesh.Quadrants` keeps the full-circle default (`1234`)
instead of ATH's quarter default (`1`). Quarter meshes are fully supported
and `hornlab-metal-bem` solves them via its explicit
`native_symmetry_plane="yz+xz"` solve flag, but the `.msh` format carries no
symmetry marker and the solver loaders do not auto-detect reduced meshes — a
quarter mesh solved without the flag produces silently wrong free-space
results. Until the mesh format and solver loaders share an explicit symmetry
contract, full meshes stay the safe import default. Set `Mesh.Quadrants = 1`
explicitly for quarter grids and pass the matching symmetry flag to the
solver.

### Items the importer ignores

These configure ATH's output files, its reports and the solver project it
writes. None of them changes the horn or its source. Every deliberately
ignored key or block produces a warning that names it and explains why its
value is unused. When a whole block is skipped, one warning names the parent
and states that its whole subtree is ignored. This list lives in
`config_parser.py` as `_IGNORED_ATH_PREFIXES`, `_IGNORED_ATH_KEYS` and
`_IGNORED_ATH_BLOCKS`.

| Item | What it is in ATH |
| --- | --- |
| `ABEC.*` other than `ABEC.SimType`, including `ABEC.Polars:<tag>` and the field blocks | Solver project: frequencies, observation maps and fields, driving values, `ABEC.SimProfile` |
| `Simulation.*` | Solver-run settings, including `Simulation.F1`, `Simulation.F2` and `Simulation.NumFrequencies`; reported as ignored |
| `CircArc.TermAngle` | Dormant for OS-SE profile `1`, and reported as ignored. Fresh V2026-09a/unstamped imports with a populated `OSSE` block also ignore `Throat.Profile = 3`, `CircArc.Radius` and `CircArc.TermAngle`, matching ATH's ordinary OSSE output. Active flat circular arcs remain refused; see [circular-arc import](ath-circular-arc-import.md) |
| `Output.*` | Output locations and file switches; the CLI owns output paths |
| `Report = {}` | Report layout |
| `GridExport:<tag> = {}`, `FRDExport = {}`, `RespExport = {}` | Coordinate and response export |
| `LE`, `LE.*` | Lumped-element driver model coupled in the solver project |
| `Gmsh.*` | Settings for ATH's external Gmsh run; this mesher owns its own meshing |
| `Mesh.Algorithm`, `Mesh.Binary`, `Mesh.MshFileVersion`, `Mesh.Wireframe` | ATH mesh-output switches (file format and mesher run); ignored with a warning in flat or `Mesh`-block form, as `Gmsh.*` is |
| `OutputRootDir`, `MeshCmd`, `GnuplotPath` | Items of ATH's global `ath.cfg` |
| Any item or block whose name starts with `_` | The ATH convention for parking an item: `_OSSE = {`, `_Source.Contours = {` |

Disabled members inside supported blocks are also ignored and reported,
including `Mesh = { _ThroatSegments = 4 }` (with members on separate lines).
Flattened members such as `Source._Shape` follow the same rule.
Wholly ignored output/report/export subtrees do not validate member names as
profile coefficients.
All descendants of a parked block are ignored, including nested blocks whose
own names have no underscore; the warning names their parked ancestor.

`ABEC.SimProfile` selects ATH's circular-symmetry project. Ignoring it means the
importer builds the three-dimensional horn the rest of the file describes.

A top-level `Length` beside an `OSSE` block is accepted, unused and reported, because
that is what ATH does: the block's `L` sets the length, and ATH V2026-08c
exports a byte-identical grid with and without the key
(`tests/fixtures/ath_import/ath-v2026-08c`).

### Items the importer refuses

Everything else that is not listed under "Imported text mappings" is refused
with a `ConfigError` that names it. That covers unknown top-level keys, unknown
blocks, a block nested inside a supported block, and unknown keys inside an
`OSSE`, `R-OSSE`, `Source` or `Mesh.Enclosure` block. The importer looks up
the items it supports by name, so before this rule an unrecognised item was
dropped without a message and the horn built from the rest of the file was
simpler than the one configured: `Scale.Z`, `arcterm`
inside `R-OSSE`, a `Plan` inside `Mesh.Enclosure` and a mistyped
`Coverage.Angel` all imported cleanly.

Refused by that rule, among others: `Scale.Z`, `Throat.Ext.Ctrl`,
`Throat.Ext.Included`, `HornGeometry` other than 2,
`Profile`, `BEE = {}`, `Source.Array`,
`FusionRotaryProfile = {}`, named enclosure plans, `Plan` inside
`Mesh.Enclosure`, and inside a profile block `arcterm` and any key
of the other formula. `Dim` inside `Mesh.Enclosure` is imported as the
enclosure dimensions. V3 `Scale.Z` accepts positive finite constants and
constant expressions, and overrides global `Scale` on the axial coordinate.
A unit axial scale is reported as ignored only when global `Scale` is also
one. Expressions referring to azimuth `p` remain refused, including those
equal to one at `p = 0`; they must not silently become a constant scale.
Saved v1/native text retains its earlier refusal. Saved v2 retains its unit
scale no-op, including beside a nonunit global scale, and refuses active axial
scaling. A fresh ATH OSSE file
whose `Length` is a constant zero describes a source-only model; the importer
refuses it by name. Saved WG text keeps its earlier parse. V2 OSSE and V3 OSSE/R-OSSE honour top-level `Rot` beside a profile block;
ATH ignores in-block `Rot`, including an explicit zero, and the importer
reports `OSSE.Rot` as unused. This rule is measured on V2025-12 and V2026-09a;
saved v1/native text retains its authoring precedence. `Rot` inside an
`R-OSSE` block, and `arcterm` or `trunc` at top level beside `R-OSSE`, are
reported as ignored: ATH V2026-09a ignores them there and exports a
byte-identical grid. Under v3, finite top-level R-OSSE rotation, including azimuth
expressions, rotates the body around the nominal throat join and leaves the
extension straight. Other unverified top-level profile keys (`Throat.Diameter`,
`Coverage.Angle`, `Length` beside `R-OSSE`) remain refused. Fresh ATH imports merge
repeated declarations of the same profile block member by member: the last
assignment to a member wins, omitted members survive, and an empty declaration
does not reset them. This follows the retained ATH repeated/merged OSSE witness.
Different profile block names remain refused, including mixed `R-OSSE`/`ROSSE`.
Saved/native text retains its earlier repeated-profile refusal; WG's saved
text reader retains its earlier last-block reading. In-block `Throat.Profile = 1` is accepted
in both profile families.

Enclosure members written inside `Mesh`, such as `Enclosure.Depth` or
`Enclosure.Plan`, and scalar `Mesh.Enclosure` / `Enclosure` markers are
refused with advice to use supported top-level `Mesh.Enclosure.*` keys or
the separate `Mesh.Enclosure = { ... }` block. Names inside `Mesh` do not
create an enclosure. These refusals follow throat-stretch composition
validation so C4 errors retain their specific messages.

If no profile is recognised, the error first names the supplied candidate
blocks and keys, with reasons or spelling/case suggestions, then explains
the missing profile. For example, `osse` suggests `OSSE`, and `Lenght` suggests `Length`.
A horn of `Horn.Adapter` and `Horn.Part` blocks has its own reader; see
[ATH horns of parts](ath-horn-parts.md).

Refused with their own messages: active flat circular arcs and unqualified
`Throat.Profile` values (the measured OSSE-block no-op above is accepted),
`Rollback.*` (current ATH builds refuse it too), `Mesh.RearShape` other than 1 or 3,
`Mesh.ThroatSegments`, any other unrecognised
`Mesh.*` key, `Source.Contours`, `LFSource*`, invalid `Source.Velocity` values, and a
`Mesh.Enclosure` `Spacing` with fewer than four values.

The structure of the file is checked as well: a `}` that closes no block, a
block that is never closed, and a top-level line that is neither `key = value`
nor `name = {` are errors. Bare malformed lines in supported enabled
key/value blocks are errors that name their line and block. Ignored subtrees
may contain script lines; unsupported script blocks retain their named refusal.
Blocks nest; members written after a nested block still belong to the outer block.
Interface slice tokens must be finite integers before the index shift; integer
decimal and exponent spellings are accepted, and an explicit empty list stays empty.

The one namespace pair that warns instead of refusing is `Morph.*` and
`GCurve.*`, described above.

The text parser is an import adapter only. It does not build geometry, infer
unsupported ATH objects, or preserve unknown sections for later use. New ATH
behaviour is added only after it has been confirmed against ATH output; until
then the item is refused.

For imported geometry without `NAC`, `Mesh.AngularSegments` rounds up to a
multiple of eight and `Mesh.CornerSegments` does not add to it (`100` becomes
`104`; `64` stays `64`). `Mesh.CornerSegments` sets the rounded-rectangle
corner arc to `max(3, CornerSegments - 1)` intervals, five when absent. Native
geometry keeps its existing budget rule. V2026-09a OSSE imports also use the measured default
axial map described in [text import geometry](text-import-geometry.md).

## Standalone source body

`formula = "SOURCE-DISK"` selects a dedicated closed exterior circular source body. It requires root `source_body` controls `radius_mm`, `outer_radius_mm` and `depth_mm`, with optional `mode = "standalone-source"`. Its mesh uses uniform `size_mm`, final `vertical_offset_mm`, full coverage, unit and triangle-budget controls. Horn coefficients and unsupported supplied controls are refused. See [standalone-source-body.md](standalone-source-body.md) for the bounded domain, CLI/Python examples, preview, tags and STEP transport contract.

## Exact native adapter controls

`formula = "OSSE-ADAPTER-CONTROLS"` requires an exact root `throat_adapter`
object with `mode = "controls"`, integer `contract_revision = 1`, numeric
`join_t = 0`, and three literal `control_points_mm` pairs. It preserves each
independent cubic point and the complete circular OSSE body, including a
deliberate tangent corner. See [native-adapter-controls.md](native-adapter-controls.md)
for the strict supported fields, immutable authority, branch preview bounds,
actual facet certificates, shared topology and zero-volume STEP contract.

## Authored adapter with absolute axial scaling

`OSSE-ADAPTER-AXIAL` requires an active root `throat_adapter` and root
`axial_scale`. It applies the absolute Z factor to the complete authored
adapter/body construction, with root `scale` retaining X/Y scaling and
finished-mm vertical placement. See the [bounded native composition contract](native-adapter-axial-scale.md)
for its strict canonical inputs, physical domain, preview certificates and export support.

### ATH import lip and rear controls

| ATH text control | Import interpretation |
| --- | --- |
| `Mesh.Roundover = { Radius = R; Segments = N }` | OSSE-only lip appended after morph/stretch; members on separate lines. Radius is finite and positive, Segments is an integer >= 1, default 5. Stored as import-only `mesh.athRoundover` (`radius`, `segments`). |
| `Mesh.Roundover = 0` | No-op; other scalar values are refused. |
| `Mesh.RearShape = 1` | Existing full rear without a lip; with a lip, selected meridional-normal offsets, -5 mm throat shift, 5 mm z step. |
| `Mesh.RearShape = 3` | Opus rear: -10 mm throat shift, offset selected rings, unoffset front ring, non-planar fan. Wall thickness clamped to 0.1–1000 mm. Stored as `mesh.athRearShape`. |
| `Mesh.RearShape.FrontOffset` | Finite millimetres, default 40; negative values place the front ahead of the mouth and require no lip. Requires RearShape 3. Stored as `mesh.athRearFrontOffset`. |
| `Mesh.RearShape.Step` | Finite positive millimetres, default 25; requires RearShape 3. Stored as `mesh.athRearStep`. |

Active lip/Opus data require a retained v2 or v3 import marker. They do not
map onto native `mesh.mouth_roundover_radius_mm`. Unknown Roundover members,
R-OSSE lip, enclosure/infinite-baffle/CircSym compositions, and free-standing
subdomain interfaces and `Mesh.SurfaceFit = approximate` are named refusals. RearShape 2/5, RearCubic, OpusRear,
MouthArc and RoundedEdge remain refused. Preview and viewport support active
ATH lip and Opus rear controls from the mesh's authored surfaces.
Negative FrontOffset with a lip stays refused: the measured ATH rear crosses
the lip. Remove the lip or use a nonnegative FrontOffset.
STEP transport remains a named refusal. Active lips and Opus rears support
global `Scale`, constant positive `Scale.Z` (v3 only), throat extension,
top-level `Rot`, `Mesh.VerticalOffset` and `Source.Shape = 2` using the measured
ATH construction order. See [lip construction](mouth-roundover-contract.md#ath-import-lip)
and [rear construction](ath-rear-import-contract.md#opus-rear-and-rearshape-1-with-an-ath-lip).
