"""Count human replay evidence for the native controller's eight roster choices.

Only aggregate counts leave this audit. No combat action is inferred from a
replicated opponent, missed shot, impact recipient, or idle replay interval.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct

from .bot_demonstrations import PACKAGED_VERSION, VERSION, _Match, iter_records, read_capture
from .bot_stream_reference import _VisibleDamage
from .neural_tank_replays import _manifest, _read_identities, _token
from .replay_inspector import ReplayError


class _ChoiceCoverage(_Match):
    def __init__(self, meta):
        super().__init__(meta, version=meta['version'])
        self.replicated_at_tracer = {}
        self.feedback = Counter()

    def method(self, entity, index, data, now):
        if self.in_battle and entity == self.avatar:
            if index == 29 and len(data) == 37:
                source, projectile = struct.unpack_from('<II', data)
                if source == self.owner and projectile not in self.replicated_at_tracer:
                    self.replicated_at_tracer[projectile] = sum(self.teams[e] != self.team for e in self.active)
            elif index == 38 and len(data) >= 10:
                # HUD feedback names a recipient after impact. The ranker's
                # decision is sampled before the owner submits the command.
                self.feedback['private_feedback_records'] += 1
                recipient, = struct.unpack_from('<I', data)
                if self.teams.get(recipient) == 3 - self.team:
                    self.feedback['private_feedback_with_known_opponent_id'] += 1
        super().method(entity, index, data, now)


def _coverage(meta, data):
    match = _ChoiceCoverage(meta)
    damage = _VisibleDamage()
    for kind, when, body in iter_records(data, version=meta['version']):
        match.record(kind, when, body)
        damage.record(kind, when, body, match)
    match.validate_complete()
    confirmed = match.confirmed_projectiles()
    counts = Counter(match.feedback)
    counts.update(complete_encounters=1, owner_tracers=len(match.tracers), confirmed_projectiles=len(confirmed),
                  corroborated_positive_damage_events=damage.events)
    histogram = Counter(match.replicated_at_tracer[projectile] for projectile in confirmed)
    return counts, histogram


def audit_replays(paths, *, reference=None):
    """Scan bounded members. Reject duplicate arenas, including different POVs."""
    stats = Counter(verified_roster_choice_labels=0)
    sizes, modes, excluded = Counter(), Counter(), Counter()
    arenas, streams, complete = set(), set(), set()
    new_exclusions = Counter()
    if reference is not None:
        manifest, summary = _manifest(Path(reference))
        identities = _read_identities(Path(reference), manifest, summary)
        prior_streams = {row['stream_sha256'] for row in manifest['sources'] if row.get('stream_sha256')}
        prior_arenas = {arena for _, arena in identities['identities'].values()}
    for path in paths:
        meta, data = read_capture(path)
        arena = int(meta['arenaUniqueId'])
        if arena in arenas:
            raise ReplayError('Repeated arena in replay choice audit')
        arenas.add(arena)
        stream = sha256(data).hexdigest()
        streams.add(stream)
        version, mode = meta.get('version'), meta.get('arenaBonusType')
        modes[f'{version} / {mode}'] += 1
        if version not in (PACKAGED_VERSION, VERSION) or mode != 1:
            reason = 'Unsupported metadata version or arena bonus type'
        else:
            try:
                counts, histogram = _coverage(meta, data)
            except ReplayError as exc:
                reason = str(exc)
            else:
                complete.add(arena)
                stats.update(counts)
                sizes.update(histogram)
                continue
        excluded[reason] += 1
        if reference is not None and stream not in prior_streams:
            new_exclusions[reason] += 1
    if not arenas:
        raise ValueError('No replay archives found')
    result = dict(format='solbreaker-replay-choice-coverage-v1', distinct_arenas=len(arenas),
                  builds_and_modes=dict(sorted(modes.items())), excluded=dict(sorted(excluded.items())),
                  counts=dict(sorted(stats.items())),
                  replicated_live_opponents_at_confirmed_projectile={n: sizes[n] for n in range(8)})
    if reference is not None:
        accepted = {_token(identities['key'], 'arena', arena) for arena in complete}
        result['reference_comparison'] = dict(previous_sources=len(manifest['sources']),
                                              previous_streams_found=len(prior_streams & streams),
                                              new_streams=len(streams - prior_streams),
                                              previous_accepted_arenas=len(prior_arenas),
                                              same_complete_arenas=len(accepted & prior_arenas),
                                              new_complete_arenas=len(accepted - prior_arenas),
                                              previous_complete_arenas_missing=len(prior_arenas - accepted),
                                              new_streams_excluded=dict(sorted(new_exclusions.items())))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inbox', type=Path)
    parser.add_argument('--reference', type=Path, help='Frozen motion dataset with its private identity sidecar')
    args = parser.parse_args(argv)
    print(json.dumps(audit_replays(sorted(args.inbox.rglob('*.wotbreplay')), reference=args.reference), indent=2))


if __name__ == '__main__':
    main()
