"""Use a local replay-trained motion forecast on the game bot's verified travel route."""
from collections import Counter, deque
import math

from .learned_bot import ALLY_RANGE, HISTORY, HORIZON, SUPPORT_RANGE, MovementContext


class BotMovement:
    def __init__(self, policy, teams=(1, 2), *, entities=None):
        self.policy = policy
        self.gate = None
        self.teams = frozenset(teams)
        if not self.teams or not self.teams <= {1, 2}:
            raise ValueError('Select one or both game teams for the movement policy')
        self.entities = frozenset(entities) if entities is not None else None
        self.histories = {}
        self.predictions = {}
        self.stats = Counter()

    def sample(self, arena, disabled):
        # At tick one, the previous physics frame is the initial spawn. Sample
        # that frame, then each exact second independent of staggered decisions.
        if (arena.step_count - 1) % round(1 / arena.STEP):
            return
        terrain = arena.terrain
        center = ((terrain.MIN + terrain.MAX_X) / 2, (terrain.MIN_Z + terrain.MAX_Z) / 2)
        for eid in arena.training_bots:
            vehicle = arena.vehicles[eid]
            if vehicle.team not in self.teams or self.entities is not None and eid not in self.entities:
                continue
            if eid in disabled or not vehicle.alive:
                self.histories.pop(eid, None)
                self.predictions.pop(eid, None)
                continue
            x, _, z = vehicle.pose.position
            history = self.histories.setdefault(eid, deque(maxlen=HISTORY))
            # Do not join self-history across a respawn or a changed chassis.
            generation = (vehicle.death_at, id(vehicle.definition))
            if history and history[-1][0] != generation:
                history.clear()
                self.predictions.pop(eid, None)
            history.append((generation, (x, z)))
            if len(history) < history.maxlen:
                continue
            nearby = []
            for ally in arena.vehicles.values():
                if (ally.team == vehicle.team and ally.alive and ally is not vehicle
                        and (ally.account_id is None or arena.players[ally.account_id].attached)):
                    ax, _, az = ally.pose.position
                    distance2 = (ax - x)**2 + (az - z)**2
                    if distance2 <= ALLY_RANGE**2:
                        nearby.append((distance2, ally.entity_id, (ax, az)))
            support = [p for distance2, _, p in nearby if distance2 <= SUPPORT_RANGE**2]
            if len(support) > 6:
                # The human examples have seven seats per team. Use the nearest
                # six teammates in the optional large-team format.
                support = [p for _, _, p in sorted(nearby)[:6]]
            centroid = (tuple(sum(axis) / len(support) for axis in zip(*support)) if support else None)
            context = MovementContext(heights=terrain.height, center=center,
                                      ally=min(nearby)[2] if nearby else None,
                                      support=centroid, support_count=len(support))
            if self.gate is not None:
                if not self.gate.proposal(arena, eid, (x, z), context.support_count):
                    self.stats['gate_stock'] += 1
                    self.predictions.pop(eid, None)
                    continue
                self.stats['gate_proposal'] += 1
            self.predictions[eid] = self.policy.predict([p for _, p in history], context=context)
            self.stats['predictions'] += 1
            self.stats['forecast_' + self.predictions[eid].action] += 1

    def travel(self, vehicle, waypoint, nav, search):
        """Return a route-safe steering point and whether to release forward throttle."""
        forecast = self.predictions.get(vehicle.entity_id)
        if (forecast is None or not forecast.has_heading
                or self.histories[vehicle.entity_id][-1][0] != (vehicle.death_at, id(vehicle.definition))):
            return waypoint, False
        self.stats['travel_decisions'] += 1
        if forecast.action in ('hold', 'brake', 'coast') or forecast.move_probability < .5:
            # A stationary bot must always be able to set off. Let the game's
            # own drivetrain slow a moving vehicle to its forecast travel speed.
            cruise_margin = 1. if forecast.action == 'coast' else 0.
            coast = vehicle.speed > max(1., math.hypot(forecast.dx, forecast.dz) / HORIZON + cruise_margin)
            if coast:
                self.stats['coast_requests'] += 1
                return waypoint, True
        if forecast.move_probability < .5 or search is None:
            return waypoint, False
        x, y, z = vehicle.pose.position
        gx, gy, gz = waypoint
        sx, sz = gx - x, gz - z
        length = math.hypot(sx, sz)
        if length < 2. or sx * forecast.dx + sz * forecast.dz <= 0.:
            return waypoint, False
        # Blend only the component across the current route. Both short segments
        # must pass the same blocked cells and chassis climb checks as navigation.
        nx, nz = sz / length, -sx / length
        limit = min(nav.cell, length * .25)
        offset = max(-limit, min(limit, (forecast.dx * nx + forecast.dz * nz) * .25))
        if abs(offset) < .1:
            return waypoint, False
        candidate = (gx + nx * offset, gy, gz + nz * offset)
        restrictions = dict(blocked=search.blocked, climb_edges=search.climb_edges)
        if (nav.clear((x, y, z), candidate, **restrictions)
                and nav.clear(candidate, waypoint, **restrictions)):
            self.stats['steering_adjustments'] += 1
            return candidate, False
        return waypoint, False
