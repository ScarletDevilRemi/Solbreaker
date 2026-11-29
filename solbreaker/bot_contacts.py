"""Per-observer public game effects used by the optional opponent-choice policy."""
from .bot_target_policy import POSITION_AGE, SIGNAL_AGE


class ContactChoices:
    def __init__(self, policy, teams=(1, 2)):
        self.policy = policy
        self.teams = frozenset(teams)
        self.recent = {}
        self.stats = {'choices': 0, 'changes': 0}

    def observe(self, arena, opponent, now):
        """A bot can use an effect only if it currently perceives that vehicle."""
        if not opponent.alive:
            return
        for entity, ai in arena.training_bots.items():
            observer = arena.vehicles[entity]
            sighting = ai.known.get(opponent.entity_id)
            if (observer.team in self.teams and observer.alive and opponent.team != observer.team
                    and opponent.entity_id in ai.visible and sighting is not None
                    and 0 <= now - sighting[1] <= POSITION_AGE):
                self.recent.setdefault(entity, {})[opponent.entity_id] = now

    def clear_unseen(self, entity, visible):
        cues = self.recent.get(entity)
        if cues:
            for lost in cues.keys() - visible:
                del cues[lost]

    def select(self, arena, bot, ai, candidates, stock, now):
        cues = self.recent.get(bot.entity_id)
        if stock is None or not cues or not bot.alive or bot.team not in self.teams:
            return stock
        eligible = {entity: (point[0], point[2]) for entity, point in candidates
                    if entity in ai.visible and entity in ai.known and entity in cues
                    and arena.vehicles[entity].alive
                    and 0 <= now - cues[entity] <= SIGNAL_AGE
                    and 0 <= now - ai.known[entity][1] <= POSITION_AGE}
        if stock not in eligible or not 2 <= len(eligible) <= 7:
            return stock
        allies = [(v.pose.position[0], v.pose.position[2]) for v in arena.vehicles.values()
                  if v.team == bot.team and v.entity_id != bot.entity_id and v.alive]
        if len(allies) > 6:
            return stock
        x, _, z = bot.pose.position
        chosen = self.policy.choose((x, z), eligible, allies=allies, experimental=True)
        if chosen not in eligible:
            return stock
        self.stats['choices'] += 1
        self.stats['changes'] += int(chosen != stock)
        return chosen
