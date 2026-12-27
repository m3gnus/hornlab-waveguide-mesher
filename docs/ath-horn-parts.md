# ATH horns of parts

`HornGeometry = 2` describes a horn with a rectangular cross-section: a
`Horn.Adapter` block takes the round throat to the first rectangle, and each
`Horn.Part:<tag>` block gives the half width (`H`) and the half height (`V`)
their own OS-SE profile. A fresh ATH import builds it as the native formula
`ATH-HORN-PARTS` (`hornlab_mesher/ath_horn_parts.py`). Saved designs keep the
resolved values under `horn_parts`, with a `contract_revision`.

The rules follow the walls that ATH V2026-09a exports, to 0.000001 mm.

## Lengths and order

- A part's `L` up to and including 1 is a share of `Length`; above 1 it is mm.
- The adapter's `L` below 1 is a share of `Length`; 1 is 1 mm. It is added to
  the parts. Left out, it is 0.25.
- Parts follow the text of their tags: 1, 10, 2.

## Profile of one plane

With `x` from the start of the part, `l` its length and `R` where the part
before it ended:

    B(x) = sqrt((k r0)^2 + 2 k r0 x tan(a0) + (x tan(a))^2) - k r0     (k = 0: x tan(a))
    r(x) = R + B(x) + (s l / q) (1 - (1 - (q x / l)^n)^(1/n))

Defaults: `a` 45, `a0` 0, `k` 0, `s` 0, `n` 4, `q` 0.996, `r0` 12.7. A part
starts where the one before it ended; its angle is its own.

## Rows and columns

- `Segments` rows for each block, placed by its `ZMap`, a cubic curve that ATH
  walks in steps of 0.001. Defaults: `0.5,0.3,0.5,0.95` for a part,
  `0.5,0.3,0.5,0.3` for the adapter.
- `Mesh.AngularSegments` is rounded up to a multiple of 8. Points are evenly
  spaced along each side of the rectangle. `Horn.Adapter.NC` is the number of
  segments from the x axis to the corner; by default it follows the angle of
  the corner of the adapter.
- A side between two rows of a part is one flat face. The rings of the adapter
  are curves through their points.

## Adapter

Every column runs in the plane through the axis and its point on the first
rectangle, from the throat with `Throat.Angle` to that point, with `k`
(default 1). `MatchSlopes = 1` lets ATH search for the `k` that also ends at
the start angle of the first part. It starts from the result of the column
before it, and keeps only the end point when no usable `k` exists.

`L = 0` with `Segments = 1` is a flat board around the throat.

The source is a flat disc at the throat, whatever `Throat.Angle` and
`Source.Shape` say.

## Not used, and refused

Settings that ATH reads without any effect on such a horn (`Scale`, `Morph.*`,
`Coverage.*`, an `OSSE` block and others) are reported as not used.

Refused by name:

- `D` in a part, a rolled-back mouth. ATH places it with an offset that is not
  in the file.
- `E` in a profile, woofer entries.
- `Mesh.Enclosure` and an outer wall with `ABEC.SimType = 2`.
- Subdomain slices, interfaces, source contours and a throat extension.
- `q` of 1 or more with `s`, where the rounding inside ATH moves the mouth.
- Expressions, and any setting that has not been compared with ATH.
