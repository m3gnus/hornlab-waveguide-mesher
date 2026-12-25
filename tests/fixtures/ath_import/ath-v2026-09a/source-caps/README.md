# Automatic source caps of ordinary horns, ATH build V2026-09a

Each `.cfg` leaves `Source.Radius` out. `source-caps.json` holds what ATH made
of it: `angle_deg` and `radius_mm` as ATH reports them, and pole, centre and rim
z from its generated geometry script, rounded there to .001 mm.

ATH takes the average angle of the first wall chord over all profiles, so the
cap follows `Mesh.LengthSegments` and is not the authored throat angle. A
narrowing throat gives a negative angle and an inward cap, unless
`Source.Curv = 1` turns it outward.

With a throat extension ATH's pole is displaced by the extension length and
does not lie on its sphere, as in `../controls`. Only the radius counts there.

`saved-caps.json` is not from ATH. It holds the cap angle and direction that
the same texts had when read as `ath-2026-09a-v3`, `-v2`, `ath-2026-08c-v1` or
native text, frozen before new imports got ATH's rule. Never regenerate it to
make a test pass: a difference is a saved design that now has another cap.
