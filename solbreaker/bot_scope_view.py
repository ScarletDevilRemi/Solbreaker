"""A discrete scope for local Blitz rooms, labelled by prior game feedback.

These labels summarize ordinary completed shots in separate game sessions.
They describe virtual component groups, not the retail client's armor palette.
The observation never resolves a hypothetical shot or consumes the room RNG.
"""
from dataclasses import dataclass
import math

import numpy as np

from .neural_tank_board_teacher import clear_patch


_SHELLS = frozenset(('ARMOR_PIERCING', 'ARMOR_PIERCING_CR', 'HOLLOW_CHARGE'))


def _component(hit):
    if hit is None:
        return None
    family = hit.part.partition('_')[0]
    return family if family in ('hull', 'turret', 'gun', 'chassis') else None


def surface_key(shell, definition, first_hit):
    """Group by the installed shell item and rendered part family across vehicles."""
    part = _component(first_hit)
    if shell.kind not in _SHELLS or part is None:
        return None
    return f'item:{shell.compact_id}:{part}'


def group_key(shell, first_hit):
    part = _component(first_hit)
    if shell.kind not in _SHELLS or part is None:
        return None
    return f'group:{shell.kind}:{part}'


def _grade(successes, trials):
    if trials < 12:
        return None
    # The two-sided 95% Wilson interval excludes one half exactly when the
    # corresponding score test excludes it.
    margin = 1.959963984540054 * math.sqrt(trials) / 2
    difference = successes - trials / 2
    if abs(difference) <= margin:
        return None
    return difference > 0


class ScopeEvidence:
    """Frozen empirical grades. No API accepts a shot or a reward during play."""

    def __init__(self, grades):
        self._grades = grades

    @classmethod
    def from_counts(cls, counts):
        grades = {}
        for key, (successes, trials) in counts.items():
            if (not isinstance(key, str) or type(successes) is not int
                    or type(trials) is not int or not 0 <= successes <= trials):
                raise ValueError('Invalid Blitz component feedback counts')
            grade = _grade(successes, trials)
            if grade is not None:
                grades[key] = grade
        return cls(grades)

    def grade(self, shell, hit):
        if hit.external or _component(hit) not in ('hull', 'turret'):
            return None
        return self._grades.get(surface_key(shell, None, hit),
                                self._grades.get(group_key(shell, hit)))


@dataclass(frozen=True)
class ScopeView:
    aim_point: tuple | None
    center_green: bool | None
    green_fraction: float | None
    ring_radius: float
    green_cells: int
    known_cells: int
    total_cells: int
    panel: tuple[str, ...]
    reference_green: bool | None = None
    reference_kind: str | None = None
    foreground_cells: int = 0


# A source-scale 5x7 panel around the personally seen arena marker. The
# separately sampled 5x5 disk has 13 included cell centres, each with equal
# weight. It is a discrete game HUD measurement, not a retail pixel count.
_RING_OFFSETS = tuple((column/2, row/2) for row in range(-2, 3)
                      for column in range(-2, 3) if column**2 + row**2 <= 4)
_PANEL_STEP = .65
_SHORT_RANGE = 200.


def scope_view(arena, bot, ai, target_id, now, *, gate_only=False, reference_point=None):
    """Sample only the selected opponent in a local, personally observed encounter.

    Scope acquisition builds a panel of game component grades and selects its
    largest clear rectangle. At a fire decision a fresh disk uses the actual
    local gun direction and the room's HUD dispersion. Unknown disk cells are
    counted in its denominator. A reacquisition never aims using private HP,
    a prediction of the projectile, or another bot's viewpoint.
    """
    evidence = getattr(arena, 'bot_scope_evidence', None)
    if not isinstance(evidence, ScopeEvidence) or target_id not in ai.visible or arena.world is None:
        return None
    target = arena.vehicles.get(target_id)
    if target is None or target.team == bot.team or not target.alive or target_id not in ai.known:
        return None
    shell = arena.shell_for(bot)
    if shell is None or shell.kind not in _SHELLS:
        return None
    exposed = ai.visible_points.get(target_id)
    if exposed is None:
        x, y, z = ai.known[target_id][0]
        exposed = (x, y + ai.AIM_HEIGHT, z)
    origin, direction = arena.shot_ray(bot)
    origin = np.asarray(origin)
    direction = np.asarray(direction)
    anchor = np.asarray(exposed)
    distance = float(np.linalg.norm(anchor-origin))
    if not 0.1 < distance <= min(_SHORT_RANGE, shell.max_distance):
        return None
    # Wide personal contact markers can occur almost anywhere on screen. The
    # local scope is eligible only when the owner's gun faces the marker.
    if float(direction @ (anchor-origin)) < distance*.98:
        return None
    right = np.cross([0., 1., 0.], direction)
    length = float(np.linalg.norm(right))
    if length < 1e-6:
        return None
    right /= length
    up = np.cross(direction, right)
    world = arena.world
    if target_id not in world.bodies:
        return None
    target_body = world.bodies[target_id]
    excluded = {eid for eid, v in arena.vehicles.items() if v.team != bot.team
                and eid not in ai.visible and (v.alive or eid not in ai.seen_obstacles)}
    states = {eid: v.movable_armor_state for eid, v in arena.vehicles.items()
              if eid not in excluded and v.movable_armor_state is not None}
    # A marker can be behind the front of the displayed model. Continue the
    # ordinary game-world pick just past that model, bounded by the shell.
    model_radius = world.assets_for(target_id).armor.radius
    pick_limit = min(shell.max_distance, distance + model_radius*2.)
    pick_args = dict(ignore_entity=bot.entity_id, ignore_entities=excluded,
                     movable_armor_states=states or None)
    foreground = 0

    def sample(heading):
        nonlocal foreground
        heading = heading / np.linalg.norm(heading)
        body, point, hits = world.shot_path(origin, heading, pick_limit, **pick_args)
        if body != target_body or not hits:
            if body != target_body and body is not None and body >= 0 and math.dist(origin, point) < distance-model_radius:
                foreground += 1
            return False, None
        return evidence.grade(shell, hits[0]), point

    radius = arena.shot_dispersion(bot, now)
    if not math.isfinite(radius) or radius < 0:
        return None
    if gate_only:
        disk = [sample(direction + radius*(dx*right + dy*up))[0] for dx, dy in _RING_OFFSETS]
        green = sum(value is True for value in disk)
        return ScopeView(None, disk[len(disk)//2], green/len(disk), radius, green,
                         sum(value is not None for value in disk), len(disk), (), foreground_cells=foreground)

    cells = [[sample(anchor-origin + _PANEL_STEP*((col-3)*right + (2-row)*up))
              for col in range(7)] for row in range(5)]
    glyphs = {True: 'C', False: 'X', None: '?'}
    panel = tuple(''.join('.' if seen is None else glyphs[value]
                         for value, seen in row) for row in cells)
    patch = clear_patch(panel)
    point = None
    if patch is not None:
        row, col = patch.center
        point = tuple(float(v) for v in cells[row][col][1])
    green = sum(row.count('C') for row in panel)
    known = sum(len(row)-row.count('?') for row in panel)
    panel_foreground = foreground
    reference = None
    reference_kind = None
    if point is not None and reference_point is not None:
        offset = np.asarray(reference_point) - origin
        if float(offset @ offset) > 1.e-8:
            reference, seen = sample(offset)
            reference_kind = ('outside_target' if seen is None else
                              {None:'ungraded_surface', False:'lower_scoring_surface',
                               True:'favorable_surface'}[reference])
    return ScopeView(point, None, None, radius, green, known, 35, panel, reference, reference_kind,
                     panel_foreground)
