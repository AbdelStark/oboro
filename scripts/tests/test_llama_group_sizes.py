"""Check the per-role frame boundary and the authenticated Q44 size envelope."""

import runpy
import unittest
from pathlib import Path

SIZING = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "llama31_group_sizes.py")
)


class GroupSizeTests(unittest.TestCase):
    def test_width_plane_uses_absolute_positions_and_role_slots(self):
        widths = bytearray([1]) * (1023 * 225)
        for position, width in ((31, 7), (32, 6), (991, 5), (992, 4), (1022, 3)):
            widths[position * 225 + 224] = width
        sums = SIZING["digit_sums"](widths)
        self.assertEqual([sums[i][224] for i in (0, 1, 30, 31)], [38, 37, 36, 36])
        self.assertEqual([group[0] for group in sums], [32] * 31 + [31])
        with self.assertRaisesRegex(ValueError, "row-major"):
            SIZING["digit_sums"](widths[:-225])

    def test_limit_applies_to_every_tile_sharing_one_projection_input(self):
        tiles = [(0, 0, 8192, 7, 10020529), (0, 8192, 5376, 7, 10020529)]
        raw_max = SIZING["group"](tiles, 32, [38 * 32])
        self.assertEqual(raw_max["max_prefix_bytes"], 46_661_712)
        limits = SIZING["admitted_digit_sums"](tiles, 32)
        self.assertEqual(
            SIZING["group"](tiles, 32, limits)["all_draw_bounds_over_cap"], 0
        )
        limits[0] += 1
        self.assertEqual(
            SIZING["group"](tiles, 32, limits)["all_draw_bounds_over_cap"], 1
        )

    def test_fixed_geometry_and_integer_occupancy_bounds(self):
        lower, likely, upper = SIZING["recursive_extent"](8192, 4096, 7)
        self.assertEqual((lower, upper), (18_801, 10_020_529))
        self.assertLess(lower, likely)
        self.assertLess(likely, upper)

    def test_retained_proofs_share_only_the_registry(self):
        requests = [
            {
                "known_public_components_floor_bytes": 110,
                "known_component_floor_bytes_if_uniform_leaf_thresholds_hold": 160,
                "known_public_components_upper_bytes": 200,
                "all_draw_receipt_upper_bytes": 150,
                "largest_all_draw_frame": {"max_all_draw_frame_bytes": 50},
                "total_all_draw_bounds_over_cap": 0,
            }
        ] * 5
        result = SIZING["retained_session"](requests, 10)
        self.assertEqual(result["known_floor_bytes"], 510)
        self.assertEqual(result["known_all_draw_upper_bytes"], 960)
        self.assertEqual(result["nonshareable_all_draw_receipt_upper_bytes"], 750)
        with self.assertRaisesRegex(ValueError, "five-request"):
            SIZING["retained_session"](requests[:-1], 10)
