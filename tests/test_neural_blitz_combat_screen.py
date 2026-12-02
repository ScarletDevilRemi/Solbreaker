import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from solbreaker import neural_blitz_combat_screen as screen
from tests.test_neural_blitz_combat_eval import receipt


class PairedCombatScreenTests(unittest.TestCase):
    def test_shadow_reuses_receipts_and_preserves_original_report(self):
        cases = screen.evaluation.plan(["fort", "canyon"], 9131)
        pin = "2" * 64
        with TemporaryDirectory() as directory:
            out = Path(directory)
            for arm, digit in (("before", "3"), ("after", "4"), ("shadow", "5")):
                screen.bind(out / f"{arm}.json", dict(protocol_sha256=pin, sha256=digit * 64))
                for i, case in enumerate(cases):
                    side = case["candidate_side"]
                    winner = {"before": 0, "after": side, "shadow": 3 - side}[arm]
                    row = receipt(arm, case, winner, "elimination" if winner else "timeout",
                                  model=digit * 64, pin=pin)
                    screen.bind(out / f"{arm}-{i:03}.json", row)
            first = screen.compare(out, cases, pin)
            original = (out / "results.json").read_bytes()
            second = screen.compare(out, cases, pin, "shadow")
            self.assertEqual(first["arms"]["before"], second["arms"]["before"])
            self.assertEqual(first["arms"]["after"]["wins"], len(cases))
            self.assertEqual(second["arms"]["shadow"]["losses"], len(cases))
            self.assertEqual(set(second["elo_vs_stock"]), {"before", "shadow"})
            self.assertEqual(second["protocol_sha256"], first["protocol_sha256"])
            self.assertEqual((out / "results.json").read_bytes(), original)
            shadow = (out / "results-shadow.json").read_bytes()
            self.assertEqual(json.loads(shadow)["paired"]["before"]["outcome_transitions"],
                             {"D_to_L": len(cases)})

            # Even an internally valid shadow scorecard must match its counterpart's kit.
            changed = receipt("shadow", cases[0], 0, "timeout", fingerprint="d" * 64,
                              model="5" * 64, pin=pin)
            (out / "shadow-000.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "different vehicles"):
                screen.compare(out, cases, pin, "shadow")
            self.assertEqual((out / "results-shadow.json").read_bytes(), shadow)


if __name__ == "__main__":
    unittest.main()
