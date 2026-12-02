"""Scripted shell choice and adrenaline use for bots under an optional match strategy.

Shell preference is a running count of the shooter's own damaging and
non-damaging hits in the current battle (hit feedback the player sees);
no trained model or recorded data is involved.
"""
from dataclasses import dataclass, field


@dataclass
class ShellFeedback:
    # Per opponent and shell. Count damaging hits and non-damaging contacts.
    contacts: dict = field(default_factory=dict)
    target: int | None = None
    visible_since: float = 0.

    def record(self, target, shell, damage):
        counts = self.contacts.setdefault((target, shell), [0, 0])
        counts[0 if damage else 1] += 1

    def choose(self, tank, target):
        shells = tank.definition.weapon.shells
        ordinary = shells[0]
        best = None
        best_value = -1.
        for shell in shells:
            if tank.ammo_by_shell.get(shell.compact_id, 0) <= 0:
                continue
            # Start from the garage's displayed shell ratings. A contact with zero
            # HP damage shifts subsequent choices against this particular opponent.
            prior = min(.92, .76 * shell.penetration[0] / max(1., ordinary.penetration[0]))
            successes, failures = self.contacts.get((target.entity_id, shell.compact_id), (0, 0))
            probability = (2. * prior + successes) / (2. + successes + failures)
            damage = min(shell.damage, target.health)
            value = probability * damage
            if shell.kind == 'HIGH_EXPLOSIVE':
                # Blitz can award partial splash HP. This makes the in-game HE
                # choice competitive against a nearly eliminated enemy.
                value += (1. - probability) * min(.12 * shell.damage, target.health) * .6
            if value > best_value:
                best, best_value = shell, value
        return best


def apply_combat_supplies(director, tank, ai, now, stats):
    """Use only owned supplies, a spotted HUD target and the ordinary arena actions."""
    feedback = getattr(ai, 'shell_feedback', None)
    if feedback is None:
        feedback = ai.shell_feedback = ShellFeedback()
    target_id = ai.target_id if ai.target_id in ai.visible else None
    if feedback.target != target_id:
        feedback.target = target_id
        feedback.visible_since = now
    arena = director.arena
    if target_id is None:
        return
    target = arena.vehicles.get(target_id)
    if target is None or not target.alive:
        return
    if not tank.burst_pending:
        shell = feedback.choose(tank, target)
        if shell is not None and shell.compact_id != tank.shell_id:
            if arena.select_vehicle_shell(tank, 0, shell.compact_id):
                stats['shell_switches'] += 1
                stats['selected_' + shell.kind] += 1
    if (tank.ammo <= 0 or now - feedback.visible_since < 1.5
            or tank.last_shot_at is None or now - tank.last_shot_at > 6.):
        return
    for state in tank.consumables:
        if (state and state.spec.tag == 'berserk' and now >= max(state.active_until, state.ready_at)
                and arena._activate_consumable(tank, state, now)):
            stats['adrenaline_uses'] += 1
            return
