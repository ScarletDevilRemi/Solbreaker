"""Reuse fully exhausted directed navigation regions within one arena."""

from collections import deque
from dataclasses import dataclass


@dataclass(slots=True)
class _Region:
    actor: int
    generation: int
    climb_edges: object
    climb_costs: object
    terrain_cells: object
    bits: bytearray
    remaining: dict

    def contains(self, node):
        return bool(self.bits[node >> 3] & (1 << (node & 7))) or node in self.remaining


class UnreachableRegions:
    """Four compact region maps, with at most one partially converted search."""

    MAX_REGIONS = 4
    MAX_NODES = 4096

    def __init__(self):
        self.regions = deque(maxlen=self.MAX_REGIONS)
        self.pending = None

    def clear(self):
        self.regions.clear()
        self.pending = None

    @staticmethod
    def _eligible(grid, actor, search):
        # Destruction can advance the generation of a search without revisiting
        # its already expanded nodes. Its original generation must still match.
        return (search.origin_generation == search.generation == grid.generation
                and search.origin_terrain is grid.actor_terrain_cells.get(actor)
                and search.climb_edges is grid.actor_climb_edges.get(actor)
                and search.climb_costs is grid.actor_climb_costs.get(actor)
                and not search.blocked and not search.tracing and not search.path
                and search.route is None and search.previous_route is None and search.reuse is None)

    def _excludes(self, actor, search):
        for region in self.regions:
            if (region.actor == actor and region.generation == search.generation
                    and region.climb_edges is search.climb_edges
                    and region.climb_costs is search.climb_costs
                    and region.terrain_cells is search.origin_terrain
                    and region.contains(search.start) and not region.contains(search.goal)):
                return True
        return False

    def rejects(self, grid, actor, search):
        return self._eligible(grid, actor, search) and self._excludes(actor, search)

    def remember(self, grid, actor, search):
        size = len(search.costs)
        # With strictly fewer pops and discovered nodes than the search cap,
        # no neighbor could have been pruned. On actual frontier exhaustion all
        # discovered nodes have had their outgoing edges processed.
        if (self.pending is not None or search.frontier or not 0 < size <= self.MAX_NODES
                or size >= grid.MAX_SEARCH_NODES or search.expanded >= grid.MAX_SEARCH_NODES
                or search.expanded < size or not self._eligible(grid, actor, search)
                or search.start not in search.costs or search.goal in search.costs
                or self._excludes(actor, search)):
            return

        region = _Region(actor, grid.generation, search.climb_edges, search.climb_costs,
                         search.origin_terrain, bytearray((grid.nx * grid.nz + 7) // 8), search.costs)
        # Transfer ownership before ordinary failure cleanup. During compaction,
        # membership is the union of the remaining keys and the completed bits.
        search.costs = {}
        self.regions.append(region)
        self.pending = region

    def compact(self, budget, *, busy):
        region = self.pending
        # Each converted key costs one ordinary work unit. Give small busy
        # budgets entirely to queued searches and use idle capacity for cleanup.
        limit = min(4, budget // 8) if busy else min(32, budget)
        count = int(min(limit, len(region.remaining)))
        for _ in range(count):
            node, _ = region.remaining.popitem()
            region.bits[node >> 3] |= 1 << (node & 7)
        if not region.remaining:
            region.remaining.clear()
            self.pending = None
        return count
