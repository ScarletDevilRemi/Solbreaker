"""Short-lived personal sight reports shared by the optional team focus checkpoints."""


class TeamFocus:
    # The director refreshes each actor's personal sight every four physics
    # ticks. Short-lived contact reports also expire if the actor stops updating.
    REPORT_SECONDS = 0.25

    def __init__(self, *, pilot=False):
        self.reports = {}
        self.pilot = pilot

    def choose(self, arena, bot, ai, candidates, chosen, now, counts):
        """Choose between personal HUD contacts using HP and fresh friendly reports."""
        visible = {eid for eid, _ in candidates if eid in ai.visible}
        if chosen not in visible:
            self.reports.pop(bot.entity_id, None)
            return chosen
        self.reports[bot.entity_id] = (now, visible)
        if len(visible) < 2:
            return chosen

        counts['focus_multi_contact_decisions'] += 1
        support = dict.fromkeys(visible, 1)
        for reporter, (stamp, sightings) in self.reports.items():
            if reporter != bot.entity_id and 0 <= now - stamp <= self.REPORT_SECONDS:
                for eid in visible.intersection(sightings):
                    support[eid] += 1

        # Choose the smaller red HP bar per friendly observer. Existing capture
        # priorities have already narrowed the candidate set. Preserve the
        # current choice unless an alternative lowers that score by at least 20%.
        costs = {eid: arena.vehicles[eid].health / support[eid] for eid in visible}
        best = min(visible, key=lambda eid: (costs[eid], eid != chosen, eid))
        if best != chosen and costs[best] <= 0.8 * costs[chosen]:
            counts['focus_override_decisions'] += 1
            if support[best] > 1:
                counts['focus_shared_override_decisions'] += 1
            return best
        return chosen
