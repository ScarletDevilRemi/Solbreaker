import json
import math
import unittest

from solbreaker.bot_elo import GameResult, elo_expected, performance_rating, rate_ladder, update_elo


def games(first, second, scores):
    return [GameResult(str(i), first, second, score) for i, score in enumerate(scores)]


class EloTests(unittest.TestCase):
    def test_chess_scale_and_online_update(self):
        self.assertEqual(elo_expected(100, 100), 0.5)
        self.assertAlmostEqual(elo_expected(500, 100), 10 / 11)
        self.assertAlmostEqual(elo_expected(-300, 100), 1 / 11)
        self.assertEqual(elo_expected(1e300, -1e300), 1)
        self.assertEqual(update_elo(100, 100, 1), 116)
        self.assertEqual(update_elo(100, 100, 0), 84)
        self.assertEqual(update_elo(100, 100, 0.5), 100)
        self.assertAlmostEqual(update_elo(250, -45, 0.5, k=20) + update_elo(-45, 250, 0.5, k=20), 205)
        self.assertEqual(performance_rating(0.5), 100)
        self.assertIsNone(performance_rating(0))
        self.assertIsNone(performance_rating(1))
        self.assertAlmostEqual(performance_rating(0.75, opponent_rating=200), 200 + 400 * math.log10(3))
        for invalid in (True, float("nan"), -2, 0.1, 2):
            with self.assertRaises(ValueError):
                update_elo(100, 100, invalid)
        with self.assertRaises(ValueError):
            update_elo(100, 100, 0.5, k=-1)

    def test_direct_performance_draws_and_anchoring(self):
        results = games("new", "stock", [1, 1, 0.5, 0.5])
        report = rate_ladder(results)
        new = report["ratings"]["new"]
        self.assertEqual((new["wins"], new["draws"], new["losses"], new["games"]), (2, 2, 0, 4))
        self.assertAlmostEqual(new["rating"], 100 + 400 * math.log10(3))
        self.assertAlmostEqual(new["vs_anchor"]["rating"], new["rating"])
        self.assertEqual(new["lower"], new["vs_anchor"]["lower"])
        self.assertEqual(new["upper"], new["vs_anchor"]["upper"])
        self.assertLess(new["lower"], new["rating"])
        self.assertGreater(new["upper"], new["rating"])
        self.assertEqual(report["ratings"]["stock"]["lower"], 100)
        self.assertAlmostEqual(rate_ladder(results, anchor_rating=0)["ratings"]["new"]["rating"],
                               new["rating"] - 100)

    def test_finishes_with_one_sided_boundary_and_no_nonfinite_json(self):
        for outcome in (0, 1):
            report = rate_ladder(games("new", "stock", [outcome] * 8))
            row = report["ratings"]["new"]
            self.assertIsNone(row["rating"])
            self.assertEqual(row["status"], "above_anchor" if outcome else "below_anchor")
            self.assertIsNone(row["upper" if outcome else "lower"])
            # Distribution-free bound at eight unanimous independent openings.
            expected_edge = (0.025 ** (1 / 8))
            edge = row["lower" if outcome else "upper"]
            self.assertAlmostEqual(elo_expected(edge, 100), expected_edge if outcome else 1 - expected_edge)
            json.dumps(report, allow_nan=False)

    def test_empty_and_disconnected_models_have_no_anchor_contrast(self):
        empty = rate_ladder([])
        self.assertEqual(empty["openings"], 0)
        self.assertEqual(empty["ratings"]["stock"]["rating"], 100)
        rows = rate_ladder(games("a", "b", [1, 0]))["ratings"]
        for name in ("a", "b"):
            self.assertEqual(rows[name]["status"], "disconnected")
            self.assertIsNone(rows[name]["rating"])
            self.assertIsNone(rows[name]["lower"])
            self.assertIsNone(rows[name]["upper"])

    def test_joint_opponent_adjustment_uses_indirect_results_and_preserves_estimated_core(self):
        schedule = games("a", "stock", [1, 1, 1, 0]) + games("b", "a", [1, 1, 1, 0])
        rows = rate_ladder(schedule)["ratings"]
        self.assertAlmostEqual(rows["a"]["rating"], 100 + 400 * math.log10(3))
        self.assertAlmostEqual(rows["b"]["rating"], 100 + 800 * math.log10(3))
        self.assertIsNone(rows["b"]["vs_anchor"])
        self.assertLess(rows["b"]["lower"], rows["b"]["rating"])
        self.assertGreater(rows["b"]["upper"], rows["b"]["rating"])
        extreme = rate_ladder(schedule + games("top", "b", [1, 1]))["ratings"]
        self.assertAlmostEqual(extreme["b"]["rating"], rows["b"]["rating"])
        self.assertIsNone(extreme["top"]["rating"])
        self.assertIsNotNone(extreme["top"]["lower"])
        self.assertIsNone(extreme["top"]["upper"])
        # A genuine third matchup changes both fitted contrasts.
        with_upset = rate_ladder(schedule + games("stock", "b", [1]))["ratings"]
        self.assertLess(with_upset["b"]["rating"], rows["b"]["rating"])
        self.assertLess(with_upset["a"]["rating"], rows["a"]["rating"])

    def test_side_swaps_and_openings_drive_point_and_uncertainty(self):
        results = [GameResult("shared", "a", "stock", 1), GameResult("shared", "stock", "a", 0)]
        results += [GameResult("fresh", "a", "stock", 0)]
        first = rate_ladder(results)["ratings"]["a"]
        self.assertEqual(first["rating"], 100)
        self.assertEqual(first["games"], 3)
        self.assertEqual(first["openings"], 2)
        # Run another 200 identical reciprocal games on the first opening.
        repeated = rate_ladder(results + results[:2] * 100)["ratings"]["a"]
        for key in ("rating", "lower", "upper", "openings"):
            self.assertEqual(repeated[key], first[key])
        new_openings = rate_ladder(games("a", "stock", [1, 0] * 50))["ratings"]["a"]
        self.assertGreater(new_openings["lower"], first["lower"])
        self.assertLess(new_openings["upper"], first["upper"])
        mirrored = [GameResult(g.opening, g.second, g.first, 1 - g.score) for g in reversed(results)]
        self.assertEqual(rate_ladder(mirrored), rate_ladder(results))

    def test_cycle_has_finite_point_fit_but_can_reject_one_common_scale(self):
        # No single pair below has an interior performance rating. Mutual
        # reachability through the cycle still identifies all three joint ratings.
        schedule = games("a", "stock", [1]) + games("b", "a", [1]) + games("stock", "b", [1])
        small = rate_ladder(schedule)
        for name in ("a", "b"):
            self.assertAlmostEqual(small["ratings"][name]["rating"], 100)
            self.assertLess(small["ratings"][name]["lower"], 100)
            self.assertGreater(small["ratings"][name]["upper"], 100)
        strong = [GameResult(str(i), g.first, g.second, g.score) for g in schedule for i in range(100)]
        large = rate_ladder(strong)
        self.assertEqual(large["interval_status"], "inconsistent_matchups")
        self.assertIsNone(large["ratings"]["a"]["lower"])
        self.assertIsNone(large["ratings"]["a"]["upper"])
        json.dumps(large, allow_nan=False)

    def test_draw_only_uncertainty_and_input_validation(self):
        row = rate_ladder(games("a", "stock", [0.5] * 10))["ratings"]["a"]
        self.assertEqual(row["rating"], 100)
        self.assertLess(row["lower"], 100)
        self.assertGreater(row["upper"], 100)
        for args in (("x", "a", "a", 1), ("", "a", "b", 1), ("x", "a", "b", 0.6)):
            with self.assertRaises(ValueError):
                GameResult(*args)
        for confidence in (0, 1, -1, float("nan")):
            with self.assertRaises(ValueError):
                rate_ladder([], confidence=confidence)
