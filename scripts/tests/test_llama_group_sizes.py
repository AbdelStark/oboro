"""Check the per-role frame boundary and the authenticated Q44 size envelope."""

import runpy
import unittest
from pathlib import Path

SIZING = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "llama31_group_sizes.py")
)


class GroupSizeTests(unittest.TestCase):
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
