"""Optional Encounter capture coordination using the objective HUD and friendly minimap."""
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
    VARIANT = 'capture-support'
    PRESSURE = 'capture-pressure'
    FOCUS = 'capture-pressure-focus'
    ROUTE = 'capture-pressure-route'
    CORRIDOR = 'capture-corridor'
    CORRIDOR_PILOT = 'corridor-pilot'
    OBJECTIVE_PILOT = 'objective-pilot'
    WIN_SEEKING = 'win-seeking-pilot'
    ACCESS_VARIANTS = (OBJECTIVE_PILOT, WIN_SEEKING)
    CORRIDOR_VARIANTS = (CORRIDOR, CORRIDOR_PILOT, *ACCESS_VARIANTS)
    SUPPORT_FOCUS = 'capture-support-focus'
    SUPPORT_PILOT = 'capture-support-pilot'
    COMBAT_PILOT = 'combat-pilot'
    SUPPLIES_ONLY = 'supplies-only'
    SCOREBOARD_PILOT = 'scoreboard-pilot'
    PILOT_VARIANTS = (SUPPORT_PILOT, COMBAT_PILOT, SCOREBOARD_PILOT, CORRIDOR_PILOT, *ACCESS_VARIANTS)
    FOCUS_VARIANTS = (FOCUS, SUPPORT_FOCUS, *PILOT_VARIANTS)
    VARIANTS = (VARIANT, PRESSURE, ROUTE, CORRIDOR, SUPPLIES_ONLY, *FOCUS_VARIANTS)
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
        self.director = director
        self.variants = dict(sides)
        self.sides = {team: _Side() for team in sides}
        self.stats = {team: Counter() for team in sides}
        self.next_item = {}
        self.corridors = None
        # Mixed teams keep distinct assignment boards for reachable ordinary
        # cappers and fine-route volunteers, whose lane numbers range to six.
        self.volunteer_boards = {team: _Side() for team, name in sides.items() if name in self.ACCESS_VARIANTS}
        from .bot_win_seeking import WinSeeking
        self.win_seeking = {team: WinSeeking() for team, name in sides.items() if name == self.WIN_SEEKING}
        self.unreachable_at_spawn = set()
        if any(name in self.CORRIDOR_VARIANTS for name in sides.values()):
            from .bot_capture_corridor import CaptureCorridors
            self.corridors = CaptureCorridors()
        if self.ROUTE in sides.values():
            from .bot_objective_route import ObjectiveRoutes
            self.routes = ObjectiveRoutes()

    def prepare_navigation(self, nav):
        teams = {team for team, name in self.variants.items() if name in self.CORRIDOR_VARIANTS}
        arena = self.director.arena
        if arena.battle_mode != 'encounter' or arena.base_capture is None:
            return
        if not self.volunteer_boards:
            yield from self.corridors.prepare(self.director, nav, teams, self.stats)
            return
        from .bot_objective_access import reachable_starts
        starts = {eid: arena.vehicles[eid].pose.position for eid in arena.training_bots
                  if arena.vehicles[eid].team in self.volunteer_boards}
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
        friends = self._friends(team)
        if team in self.volunteer_boards:
            friends = {eid: bot for eid, bot in friends.items() if eid not in self.unreachable_at_spawn}
        old = board.roles
        board.rested_until = {e:at for e,at in board.rested_until.items() if e in friends and at > now}
        progress, contested = capture.view()
        remaining = arena.battle_seconds - (now - arena.started)
        pressing = team in self.win_seeking and self.win_seeking[team].mode == 'press'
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
        team = bot.team
        board = self.volunteer_boards.get(team, self.sides[team])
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
                elif self.variants[team] != self.ROUTE and now-role.moved_at >= self.STALL_SECONDS+role.slot:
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
        variant = self.variants[bot.team]
        pressing = False
        if variant == self.WIN_SEEKING:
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
        if variant in self.CORRIDOR_VARIANTS:
            if bot.entity_id in self.corridors.volunteers:
                return self._pressure_order(bot, now, stock, seen)
            if variant not in self.ACCESS_VARIANTS or bot.entity_id in self.unreachable_at_spawn:
                return stock
        if variant in (self.COMBAT_PILOT, self.SUPPLIES_ONLY):
            return stock
        if (not pressing and variant in (self.SCOREBOARD_PILOT, *self.ACCESS_VARIANTS)
                and not self._scoreboard_objective(bot.team, board, now)):
            return stock
        if self.variants[bot.team] == self.ROUTE:
            desired = self._pressure_order(bot,now,stock,seen)
            return self.routes.order(self.director,bot,ai,now,desired,stock,self.stats[bot.team])
        if self.variants[bot.team] in (self.PRESSURE,self.FOCUS):
            return self._pressure_order(bot,now,stock,seen)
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
