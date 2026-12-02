import unittest
from types import SimpleNamespace

from solbreaker.bot_scope_policy import ScopePolicy


class ScopePolicyTest(unittest.TestCase):
    def setUp(self):
        self.arena = SimpleNamespace(step_count=4, next_shot=12, disabled_training_bots=set(), STEP=1/60)
        director = SimpleNamespace(arena=self.arena, DECISION_TICKS=4, direct_control_entities=set())
        self.gun = SimpleNamespace(point=None, local=False, aim_progress=.5)
        self.tank = SimpleNamespace(entity_id=3, account_id=None, alive=True, team=1, shell_id=18,
                                    generation=0, shots=0, gun=self.gun)
        self.ai = SimpleNamespace(visible={14})
        self.target = SimpleNamespace(entity_id=14)
        self.frame = SimpleNamespace(aim_point=(3, 2, 1), center_green=True, green_fraction=.8,
                                     ring_radius=.5, green_cells=7, known_cells=11,
                                     panel=('??CXX',), reference_kind='lower_scoring_surface')
        self.policy = ScopePolicy(director, 1, 'aim_then_wait', {3}, lambda *a, **k: self.frame)

    def choose(self):
        self.gun.point = self.policy.choose_point(self.tank, self.ai, self.target.entity_id,
                                                  (1, 1, 1), 0.)

    def fire(self, tank, now):
        self.arena.next_shot += 1
        tank.shots += 1

    def submit(self):
        self.policy.submit(self.tank, self.ai, self.target, .25, self.fire)

    def test_exact_threshold_wait_and_same_native_impact_receipt(self):
        self.choose()
        self.assertEqual(self.gun.point, (3, 2, 1))
        self.submit()
        self.assertEqual(self.tank.shots, 0)
        self.arena.step_count += 1
        self.frame.green_fraction = .81
        self.submit()
        self.assertEqual(self.policy.shots[13]['prior_waits'], 1)
        self.assertEqual(self.policy.shots[13]['reason'], 'circle_above_eighty_percent')
        result = SimpleNamespace(hit=object(), outcome='game-result')
        def impact(shot, actor):
            return SimpleNamespace(kind='impact', actor=actor, target=14,
                                   data=dict(shot=shot, result=result, point=(1,3,2), applied_damage=95))
        self.policy.observe_events([impact(12,3),impact(13,4)])
        self.assertIsNone(self.policy.shots[13]['impact'])
        self.policy.observe_events([impact(13,3),impact(13,3)])
        self.assertEqual(self.policy.shots[13]['impact']['applied_damage'], 95)
        self.assertEqual(self.policy.counts['damaging_impacts'], 1)

    def test_finished_aim_timer_also_requires_green_center(self):
        self.choose()
        self.gun.aim_progress = 1.
        self.frame.center_green = False
        self.submit()
        self.assertEqual(self.tank.shots, 0)
        self.frame.center_green = True
        self.submit()
        self.assertEqual(self.policy.shots[13]['reason'], 'game_aim_timer_finished')

    def test_unknown_and_stale_inputs_fall_back_without_supervision(self):
        self.choose()
        self.frame.center_green = None
        self.submit()
        self.frame.center_green = True
        self.arena.step_count += 35
        self.submit()
        self.assertEqual(self.tank.shots, 2)
        self.assertEqual(self.policy.shots, {})
        self.assertEqual(self.policy.counts['fallback_accepted_shots'], 2)

    def test_aim_only_takes_incumbent_opportunity_and_preserves_opponent(self):
        self.policy.mode = 'aim_only'
        self.choose()
        self.frame.center_green = False
        self.submit()
        self.assertEqual(self.policy.shots[13]['reason'], 'incumbent_timing')
        self.assertTrue(self.policy.controls(self.tank))
        self.tank.team = 2
        self.assertFalse(self.policy.controls(self.tank))
        self.tank.team = 1
        self.tank.account_id = 3
        self.assertFalse(self.policy.controls(self.tank))

    def test_loss_of_visibility_after_wait_counts_once(self):
        self.choose()
        self.submit()
        self.ai.visible.clear()
        self.choose()
        self.choose()
        self.assertEqual(self.policy.counts['visibility_lost_while_waiting'], 1)
        self.assertEqual(self.gun.point, (1,1,1))

    def test_ordinary_rejection_does_not_become_a_shot_or_clear_wait(self):
        self.choose()
        self.submit()
        self.frame.green_fraction = 1.
        self.policy.submit(self.tank,self.ai,self.target,.25,lambda tank, now: None)
        self.assertEqual(self.policy.shots, {})
        self.submit()
        self.assertEqual(self.policy.shots[13]['prior_waits'], 1)

    def test_shell_change_and_reacquisition_force_new_observation(self):
        self.choose()
        self.frame.aim_point = (2, 3, 4)
        self.choose()
        self.assertEqual(self.gun.point, (3, 2, 1))
        self.tank.shell_id += 1
        self.choose()
        self.assertEqual(self.gun.point, (2, 3, 4))
        self.ai.visible.clear()
        self.choose()
        self.ai.visible.add(14)
        self.frame.aim_point = None
        self.choose()
        self.assertEqual(self.gun.point, (1, 1, 1))
        self.submit()
        self.assertEqual(self.policy.shots, {})
