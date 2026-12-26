# Walls ATH builds for texts that used to open differently

Made-up horns. Each `.csv` is the wall ATH exported for the `.cfg` beside it
(`GridExport`, profiles only, `x;y;z` in mm, one blank-line-separated block per
profile). Texts with a V2025-06 echo, and the `older_flat` cases, which have no
profile block, were run in ATH V2025-06, the others in V2026-09a.

| Case | What it pins |
| --- | --- |
| `steep_rosse` | The mouth-side radius of a steep R-OSSE is not stopped at zero. |
| `older_flat`, `older_block` | OSSE rows of V2025-06, with and without a profile block. |
| `older_flat_extension_rows` | V2025-06 reads `Mesh.ThroatExtSegments`, and not `s1` and `s2` without a profile block. |
| `rotated_osse_rectangle`, `varying_rotation_enlarged_mouth` | The morph comes before `Rot`; a varying `Rot` is read at the profile's final azimuth. |
| `varying_length_extension` | The extension ends on one row although the length varies. ATH rounds the length, so this one agrees to 0.0005 mm. |
| `slot_fixed_part_rosse` | `FixedPart` is measured on the bare body's depth, without the slot and whatever the rows are. |
| `extension_morph_start` | No morph on the first body row behind an extension. |
| `lopsided_osse_enlarged_mouth`, `lopsided_rosse_enlarged_mouth` | An enlarged OSSE mouth mirrors its first quadrant; R-OSSE keeps all its walls. |
| `lopsided_osse_sized_all_around` | A half or a quarter of a lopsided horn is cut from the whole one, enlarged mouth included. |
| `lopsided_osse_kept_mouth` | A mouth too small only on the negative x side is not enlarged. |
| `wall_across_axis`, `older_wall_across_axis` | Radii pushed across the axis: positive in V2026-09a, negative in V2025-06. |
| `short_side` | A side too short for an interval of its own gets none. |
| `mouth_enlarged_once` | ATH enlarges a mouth once, also when a wall is still outside the enlarged rectangle. |
| `large_corner_enlarged_once` | The same with a corner that takes most of the mouth. |
| `corner_takes_the_width`, `corner_takes_the_height`, `corner_takes_a_side_of_an_enlarged_mouth` | A corner of exactly half of one side leaves that side no interval; the other side gets the rest. |
| `uneven_cone_a_hair_outside_its_target` | ATH enlarges a mouth for an excess of 1e-10 mm, and then mirrors its first quadrant. |
| `guide_near_zero_coverage`, `guide_near_ninety_degrees` | ATH finds any coverage angle from 0 to 90 degrees for a guiding curve. |
| `points_for_the_corner_only`, `one_point_for_a_side` | The corner takes its points first; the sides get what is left, down to nothing. |
| `leading_numbers_and_limits` | Settings read as one leading number, and their limits. |
| `superformula_list`, `superformula_members` | `GCurve.SF`, and 1 for a coefficient that is left out. |
| `circular_arc`, `circular_arc_radius` | `Throat.Profile = 3`: one circle from the throat to the mouth, by its end angle or its radius. |
| `circular_arc_with_settings_it_ignores` | The curve settings and `Slot.Length` do nothing there; the extension works as usual. |
| `settings_beside_a_profile_block` | A profile block owns the horn; what stands beside it is not read, even when it is no formula. |
| `older_flat_misspelt_os_k` | ATH knows `OS.k` and not `Os.k`. |
| `names_ath_passes_over` | Settings and a `Morph` block that ATH does not read. |
