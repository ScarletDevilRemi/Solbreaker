"""Optional scripted Encounter strategy using the objective HUD and friendly minimap.

Ported from the ``win-seeking-pilot`` variant of the earlier bot-training branch.
Only that variant is kept here; it runs purely on scripted rules (no learned
model is loaded). Nothing in this module runs unless a team is selected with
``BotDirector.set_match_strategy({team: 'win-seeking-pilot'})``.

What the variant does for its team:

* ``WinSeeking`` reviews the public HUD (capture counters, scoreboard, clock)
  once per second and picks a mode: ``opening``, ``press`` (go for the flag),
  ``finish`` (no flag win possible in time: fight) or ``deny`` (behind and few
  left: defend the circle against an enemy capture).
* Before ``press``, the team holds stock orders until it has led on the
  scoreboard for 20 s or the clock is late, then commits a small capture squad.
* Bots that cannot reach the circle on the ordinary driving graph at spawn get
  full-footprint corridor routes (two volunteers per team) to the circle.
* Team focus picks the lower-HP visible enemy with fresh friendly reports;
  the pilot tightens aim/shot-check cadence to the hard preset on a steady
  contact. Bots also use owned repair/heal/restore kits, adrenaline and shell
  switching based on their own hit feedback in this battle.
"""
from collections import Counter
from dataclasses import dataclass, field
import math

from .bot_orders import Order


@dataclass
class _Assignment:
    slot: int
    position: tuple
    moved_at: float
    alternate: bool = False


@dataclass
class _Side:
    next_review: float = 0.
    roles: dict = field(default_factory=dict)
    rested_until: dict = field(default_factory=dict)
    occupying: int = 0
    score_at: float | None = None
    last_friendly_score: int = 0
    leading_since: float | None = None
    commit_objective: bool = False


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


class MatchStrategy:
    """Keep a small objective squad while other bots use their existing orders."""
    WIN_SEEKING = 'win-seeking-pilot'
    # Variant groups kept from the source so the director hooks read the same.
    ACCESS_VARIANTS = (WIN_SEEKING,)
    CORRIDOR_VARIANTS = ACCESS_VARIANTS
    PILOT_VARIANTS = ACCESS_VARIANTS
    FOCUS_VARIANTS = PILOT_VARIANTS
    VARIANTS = (WIN_SEEKING,)
    # Lateral and depth offsets in units of the capture radius, ordered from
    # the team's own left to right as seen looking back toward its spawn.
    LANES = ((-.76,.15),(-.53,-.44),(-.28,.55),(0.,-.10),(.28,.55),(.53,-.44),(.76,.15))
    REVIEW_SECONDS = 4.
    STALL_SECONDS = 24.
    HANDOFF_COOLDOWN = 40.
    LATE_SECONDS = 120.
    LEAD_SECONDS = 20.

    def __init__(self, director, sides):
        if any(type(team) is not int or team not in (1, 2) or name not in self.VARIANTS
               for team, name in sides.items()):
            raise ValueError('Unknown Encounter strategy or team')
        from .bot_capture_corridor import CaptureCorridors
        from .bot_win_seeking import WinSeeking
        self.director = director
        self.variants = dict(sides)
        self.sides = {team: _Side() for team in sides}
        self.stats = {team: Counter() for team in sides}
        self.next_item = {}
        # Separate assignment boards for reachable ordinary cappers and
        # corridor volunteers, whose lane numbers range to six.
        self.volunteer_boards = {team: _Side() for team in sides}
        self.win_seeking = {team: WinSeeking() for team in sides}
        self.unreachable_at_spawn = set()
        self.corridors = CaptureCorridors()

    def prepare_navigation(self, nav):
        """Loading-time work: spawn reachability and corridor routes (a generator)."""
        teams = set(self.variants)
        arena = self.director.arena
        if arena.battle_mode != 'encounter' or arena.base_capture is None:
            return
        from .bot_objective_access import reachable_starts
        starts = {eid: arena.vehicles[eid].pose.position for eid in arena.training_bots
                  if arena.vehicles[eid].team in teams}
        connected = yield from reachable_starts(nav, arena.base_capture.point, starts)
        self.unreachable_at_spawn = starts.keys() - connected
        for eid in starts:
            key = 'ordinary_circle_reachable' if eid in connected else 'ordinary_circle_disconnected'
            self.stats[arena.vehicles[eid].team][key] += 1
        yield from self.corridors.prepare(self.director, nav, teams, self.stats, exclude=connected)

    def _friends(self, team):
        arena = self.director.arena
        disabled = getattr(arena,'disabled_training_bots',())
        return {bot.entity_id:bot for bot in arena.vehicles.values()
                if bot.team==team and bot.entity_id in arena.training_bots and bot.entity_id not in disabled
                and bot.alive and (bot.account_id is None or arena.players[bot.account_id].attached)}

    def _review(self, team, capture, now):
        arena = self.director.arena
        board = self.sides[team]
        counts = self.stats[team]
        point = capture.point
        friends = {eid: bot for eid, bot in self._friends(team).items() if eid not in self.unreachable_at_spawn}
        old = board.roles
        board.rested_until = {e:at for e,at in board.rested_until.items() if e in friends and at > now}
        progress, contested = capture.view()
        remaining = arena.battle_seconds - (now - arena.started)
        pressing = self.win_seeking[team].mode == 'press'
        capacity = 3 if pressing or contested or any(progress) or remaining <= 180. else 2
        capacity = min(capacity,len(friends))
        for eid, role in old.items():
            if eid not in friends:
                continue
            pos = friends[eid].pose.position
            if point.contains(pos) or _distance(role.position,pos) >= 5.:
                role.position, role.moved_at = pos, now
            elif now-role.moved_at >= self.STALL_SECONDS and len(friends) > capacity:
                board.rested_until[eid] = now+self.HANDOFF_COOLDOWN
                counts['stall_handoffs'] += 1
        # Preserve active lanes, prioritizing allies already contributing points.
        # A resting former runner remains eligible if no replacement is available.
        def priority(eid):
            pos = friends[eid].pose.position
            return (not point.contains(pos), eid in board.rested_until, eid not in old,
                    _distance(pos,point.position), eid)
        selected = sorted(friends,key=priority)[:capacity]
        board.roles = {eid:old[eid] for eid in selected if eid in old}
        occupied = {role.slot for role in board.roles.values()}
        free = iter(i for i in range(3) if i not in occupied)
        for eid in selected:
            if eid not in board.roles:
                board.roles[eid] = _Assignment(next(free),friends[eid].pose.position,now)
                counts['assignments'] += 1
        board.next_review = now+self.REVIEW_SECONDS

    def _pressure_order(self, bot, now, stock, seen):
        """Lane order for a corridor volunteer (spawned off the ordinary graph)."""
        team = bot.team
        board = self.volunteer_boards[team]
        point = self.director.arena.base_capture.point
        home = self.director.orders.home_centers[team]
        facing = math.atan2(home[0]-point.position[0],home[2]-point.position[2])
        sx,sz = math.sin(facing),math.cos(facing)
        if now >= board.next_review:
            friends = self._friends(team)
            board.occupying = sum(point.contains(v.pose.position) for v in friends.values())
            board.roles = {eid:role for eid,role in board.roles.items() if eid in friends}
            used = {role.slot for role in board.roles.values()}
            free = {i for i in range(len(self.LANES)) if i not in used}
            def lateral(eid):
                x,_,z = friends[eid].pose.position
                return (x*sz-z*sx,eid)
            newcomers = sorted(friends.keys()-board.roles.keys(),key=lateral)
            for eid,slot in zip(newcomers,sorted(free)):
                board.roles[eid] = _Assignment(slot,friends[eid].pose.position,now)
                self.stats[team]['assignments'] += 1
            for eid,role in board.roles.items():
                position = friends[eid].pose.position
                if point.contains(position) or _distance(role.position,position) >= 5.:
                    role.position,role.moved_at = position,now
                elif now-role.moved_at >= self.STALL_SECONDS+role.slot:
                    # Retry another in-circle point in the same lateral lane.
                    role.alternate = not role.alternate
                    role.moved_at = now
                    self.stats[team]['alternate_approaches'] += 1
            board.next_review = now+self.REVIEW_SECONDS
        role = board.roles.get(bot.entity_id)
        if role is None:
            return stock
        _,contested = self.director.arena.base_capture.view()
        inside = point.contains(bot.pose.position)
        if seen and (inside and contested or not inside and board.occupying>=3 and not contested):
            return stock
        if not inside and board.occupying>=3 and not contested and role.slot in (0,3,6):
            return stock
        across,depth = self.LANES[role.slot]
        if role.alternate:
            depth = -.35 if depth >= 0. else .35
        goal = (point.position[0]+point.radius*(sx*depth+sz*across), point.position[1],
                point.position[2]+point.radius*(sz*depth-sx*across))
        self.stats[team]['capture_orders'] += 1
        if seen:
            self.stats[team]['capture_with_contact'] += 1
        return Order('capture',goal,2.)

    def _recovery_item(self, bot, now):
        from .consumables import HEAL, READY, REPAIR, RESTORE

        slots = [s for s in bot.consumables if s is not None and s.spec.action in (HEAL, REPAIR, RESTORE)
                 and s.state_at(now).state == READY]
        if not slots:
            return
        arena = self.director.arena
        critical, destroyed = arena.module_state(bot)
        injured = {p.spec.extra_health_index for p in arena.injured_crew(bot)}
        damaged = bool(destroyed or set(critical)-injured)
        burning = 4 in arena.state_modifiers(bot)
        if not (damaged or injured or burning):
            return
        # One composite readiness button handles simultaneous effects. Prefer
        # the dedicated button for a single condition to preserve the composite.
        actions = [RESTORE] if burning or damaged and injured else []
        if damaged:
            actions.append(REPAIR)
        if injured:
            actions.append(HEAL)
        actions.append(RESTORE)
        for action in actions:
            slot = next((s for s in slots if s.spec.action == action),None)
            if slot is not None and arena._activate_consumable(bot,slot,now):
                self.stats[bot.team][f'used_{action}'] += 1
                return

    def _scoreboard_objective(self, team, board, now):
        if board.commit_objective or board.score_at == now:
            return board.commit_objective
        board.score_at = now
        arena = self.director.arena
        remaining = arena.battle_seconds - (now - arena.started)
        if remaining <= min(self.LATE_SECONDS, arena.battle_seconds / 3):
            cause = 'scoreboard_clock_commit'
        else:
            # The game broadcasts the scorer's credited kill total to both
            # teams on each elimination. This is the same total shown on the HUD.
            scores = [0, 0]
            for vehicle in arena.vehicles.values():
                scores[vehicle.team - 1] += vehicle.kills
            friendly, opposing = scores[team - 1], scores[2 - team]
            previous_friendly = board.last_friendly_score
            board.last_friendly_score = friendly
            if friendly <= opposing:
                board.leading_since = None
                return False
            # If both teams scored between observations, an intermediate tie
            # was possible when the old friendly score is no longer ahead.
            if board.leading_since is None or previous_friendly <= opposing:
                board.leading_since = now
            if now - board.leading_since < self.LEAD_SECONDS:
                return False
            cause = 'scoreboard_lead_commit'
        board.commit_objective = True
        self.stats[team][cause] += 1
        return True

    def order(self, bot, ai, now, stock, seen):
        """Return the order to follow instead of ``stock`` (which may be returned as is)."""
        board = self.sides.get(bot.team)
        arena = self.director.arena
        if (board is None or arena.battle_mode != 'encounter' or arena.base_capture is None
                or not arena.started or arena.finished_at or not bot.alive):
            return stock
        if now >= self.next_item.get(bot.entity_id,0.):
            from .bot_elo_supplies import apply_combat_supplies
            self.next_item[bot.entity_id] = now+1.
            self._recovery_item(bot,now)
            apply_combat_supplies(self.director,bot,ai,now,self.stats[bot.team])
        mode = self.win_seeking[bot.team].review(arena, bot.team, now, self.stats[bot.team])
        if mode in ('finish', 'deny'):
            capture = arena.base_capture
            progress, contested = capture.view()
            enemy = progress[2-bot.team]
            remaining = arena.battle_seconds - (now - arena.started)
            if (mode == 'deny' and enemy > 0 and not contested
                    and enemy + 1. + remaining * capture.point.max_points_per_second >= capture.TARGET):
                self.stats[bot.team]['win_seeking_denial_orders'] += 1
                return Order('defend', capture.point.position, .5*capture.point.radius)
            # Visible engagements and public defence remain available when
            # no possible rate of flag scoring can produce a win in time.
            return stock if stock is None or stock.kind != 'capture' else None
        pressing = mode == 'press'
        if bot.entity_id in self.corridors.volunteers:
            return self._pressure_order(bot, now, stock, seen)
        if bot.entity_id in self.unreachable_at_spawn:
            return stock
        if not pressing and not self._scoreboard_objective(bot.team, board, now):
            return stock
        capture = arena.base_capture
        if now >= board.next_review:
            self._review(bot.team,capture,now)
        role = board.roles.get(bot.entity_id)
        if role is None:
            # Release a previous stock capture assignment on a handoff.
            return None if stock is not None and stock.kind == 'capture' else stock
        point = capture.point
        inside = point.contains(bot.pose.position)
        scores, contested = capture.view()
        friendly, opponent = scores[bot.team-1], scores[2-bot.team]
        near = _distance(bot.pose.position,point.position) <= 2.5*point.radius
        if pressing:
            if inside and contested and seen:
                return stock
            if inside:
                self.stats[bot.team]['win_seeking_hold_orders'] += 1
                return Order('capture', tuple(bot.pose.position), 2.)
            self.stats[bot.team]['win_seeking_approach_orders'] += 1
        # Visible contacts outside the circle normally retain ordinary combat.
        # Protect positive uncontested progress or interrupt an imminent capture.
        if seen and not pressing and not (inside and friendly and not contested or not inside and near and opponent >= 65):
            return stock
        home = self.director.orders.home_centers[bot.team]
        facing = math.atan2(home[0]-point.position[0],home[2]-point.position[2])
        angle = facing + (0., 1.85, -1.85)[role.slot]
        goal = (point.position[0] + point.radius*.5*math.sin(angle), point.position[1],
                point.position[2] + point.radius*.5*math.cos(angle))
        self.stats[bot.team]['capture_orders'] += 1
        if seen:
            self.stats[bot.team]['capture_with_contact'] += 1
        return Order('capture',goal,2.)
