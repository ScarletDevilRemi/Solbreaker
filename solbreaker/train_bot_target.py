"""Estimate which previously signalled game vehicle a confirmed recorder shot contacted."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile

import numpy as np

from .bot_demonstrations import _Match, _vehicle, iter_records, read_capture
from .bot_target_policy import FEATURES, POSITION_AGE, SIGNAL_AGE, TargetPolicy, candidate_features
from .connection import atomic_write
from .replay_inspector import POSITION_STRUCT, ReplayError


LEAD = 1.
END_TOLERANCE = .10
CONTACT = struct.Struct('<IIBQBHB')


@dataclass
class Choice:
    features: np.ndarray
    contacted: int


def pair_contacts(shots, ends, contacts):
    """One end, one observed contact and one possible recorder projectile."""
    pairs = {}
    links = defaultdict(list)
    for shot, start in shots.items():
        events = ends.get(shot, ())
        if len(events) != 1 or not start <= events[0] <= start+8.:
            continue
        end = events[0]
        hits = [i for i, (t, _) in enumerate(contacts)
                if start-.02 <= t and abs(t-end) <= END_TOLERANCE]
        for hit in hits:
            links[hit].append(shot)
        if len(hits) == 1:
            pairs[shot] = hits[0]
    return {s: contacts[h][1] for s, h in pairs.items() if len(links[h]) == 1}


class Observations:
    """Causal sensor state. A leave, destruction or re-entry clears all old evidence."""
    def __init__(self, owner, team):
        self.owner, self.team = owner, team
        self.teams, self.positions = {}, {}
        self.active, self.dead = set(), set()
        self.cue, self.muzzle, self.tracer = {}, {}, {}

    def clear(self, entity):
        self.active.discard(entity)
        for table in (self.positions, self.cue, self.muzzle, self.tracer):
            table.pop(entity, None)

    def event(self, kind, t, body, avatar):
        if kind == 5:
            vehicle = _vehicle(body)
            if vehicle is not None:
                entity, _, team, alive = vehicle
                self.clear(entity)
                self.teams[entity] = team
                if alive and entity not in self.dead:
                    self.active.add(entity)
        elif kind == 4:
            self.clear(struct.unpack('<I', body)[0])
        elif kind == 10:
            entity, _, _, x, _, z, *_ = POSITION_STRUCT.unpack(body)
            if entity in self.active:
                self.positions[entity] = (t, (x, z))
        elif kind in (7, 8):
            entity, index, size = struct.unpack_from('<III', body)
            payload = body[12:]
            if kind == 7 and entity in self.teams:
                if (index == 1 and payload == b'\0') or (index == 3 and struct.unpack('<h', payload)[0] <= 0):
                    self.clear(entity)
                    self.dead.add(entity)
            elif kind == 8 and entity == avatar and index == 29 and size == 37:
                shooter, = struct.unpack_from('<I', payload)
                if shooter in self.active:
                    self.tracer[shooter] = t
                    if t-self.muzzle.get(shooter, -math.inf) <= .2:
                        self.cue[shooter] = t
            elif kind == 8 and entity in self.active:
                if index == 0 and size == 1:
                    self.muzzle[entity] = t
                    if t-self.tracer.get(entity, -math.inf) <= .2:
                        self.cue[entity] = t
                elif index == 8 and size == CONTACT.size:
                    self.cue[entity] = t

    def choice(self, t, contacted, counts):
        fresh = {k: p for k, (observed, p) in self.positions.items() if 0 <= t-observed <= POSITION_AGE}
        if self.owner not in fresh:
            counts['owner_pose_missing'] += 1
            return None
        enemies = {k: p for k, p in fresh.items() if self.teams[k] != self.team
                   and 0 <= t-self.cue.get(k, -math.inf) <= SIGNAL_AGE}
        if contacted not in enemies:
            counts['contacted_opponent_without_prior_signal'] += 1
            return None
        if len(enemies) < 2:
            counts['no_alternative_signalled_opponent'] += 1
            return None
        allies = [p for k, p in fresh.items() if k != self.owner and self.teams[k] == self.team]
        ids, x = candidate_features(fresh[self.owner], enemies, allies)
        return Choice(x, ids.index(contacted))


def replay_choices(path):
    meta, data = read_capture(path)
    owner_state = _Match(meta)
    ends, contacts = defaultdict(list), []
    for kind, now, body in iter_records(data):
        owner_state.record(kind, now, body)
        if not owner_state.in_battle or kind != 8:
            continue
        entity, index, size = struct.unpack_from('<III', body)
        payload = body[12:]
        if entity == owner_state.avatar and index == 20 and size == 16:
            shot, = struct.unpack_from('<I', payload)
            ends[shot].append(now)
        elif index == 8 and size == CONTACT.size and owner_state.teams.get(entity) in (1, 2):
            shooter = CONTACT.unpack(payload)[0]
            if shooter == owner_state.owner and owner_state.teams[entity] != owner_state.team:
                contacts.append((now, entity))
    digest = hashlib.sha256(data).hexdigest()
    proof = owner_state.result(digest)
    confirmed = set(proof['shots'])
    shots = {shot: t for shot, t in owner_state.tracers.items() if t in confirmed}
    pairs = pair_contacts(shots, ends, contacts)
    counts = Counter(recorder_shots=len(shots), contact_effects=len(contacts), matched=len(pairs))
    decisions = sorted((shots[s]-LEAD, target) for s, target in pairs.items()
                       if shots[s]-LEAD >= owner_state.start)
    state = Observations(owner_state.owner, owner_state.team)
    rows, pos = [], 0
    for kind, now, body in iter_records(data):
        while pos < len(decisions) and decisions[pos][0] < now:
            t, target = decisions[pos]
            observation = state.choice(t, target, counts)
            if observation is not None:
                rows.append(observation)
            pos += 1
        if pos == len(decisions):
            break
        state.event(kind, now, body, owner_state.avatar)
    counts['eligible_choices'] = len(rows)
    return digest, rows, counts


def fit_groups(groups, ridge):
    """Fit a regularized conditional logit. Each match gets the same total weight."""
    groups = [rows for rows in groups if rows]
    if not groups:
        raise ValueError('No corroborated opponent alternatives in the training split')
    w = np.zeros(len(FEATURES))
    for _ in range(24):
        hessian = np.eye(len(w)) * ridge
        gradient = w * ridge
        for rows in groups:
            weight = 1. / (len(groups) * len(rows))
            for row in rows:
                scores = row.features @ w
                p = np.exp(scores - scores.max())
                p /= p.sum()
                mean = p @ row.features
                centered = row.features - mean
                gradient += weight * (mean - row.features[row.contacted])
                hessian += weight * ((centered.T * p) @ centered)
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return w


def evaluate(groups, weights):
    groups = [rows for rows in groups if rows]
    per_match = []
    counts = Counter()
    for rows in groups:
        stats = []
        for row in rows:
            scores = row.features @ weights
            p = np.exp(scores - scores.max())
            p /= p.sum()
            best = np.isclose(scores, scores.max(), rtol=0., atol=1e-9)
            credit = float(best[row.contacted]) / int(best.sum())
            stats.append((credit, -math.log(max(1e-15, p[row.contacted])),
                          1./len(scores)))
            counts['choices'] += 1
            counts['unique_correct'] += int(best.sum() == 1 and best[row.contacted])
        per_match.append(np.mean(stats, axis=0))
    names = ('top1', 'log_loss', 'uniform_top1')
    return dict(matches=len(groups), **counts, **dict(zip(names,
                map(float, np.mean(per_match, axis=0)) if per_match else (None,)*3)))


def experiment(groups, split, counts):
    if (set(split) != {'train', 'tune', 'test'}
            or sum(map(len, split.values())) != len(groups)
            or set().union(*map(set, split.values())) != set(groups)):
        raise ValueError('Replay inputs must match the movement evaluation split exactly')
    partitions = {k: [groups[i] for i in ids] for k, ids in split.items()}
    if not any(partitions['train']):
        policy = TargetPolicy((0.,) * len(FEATURES), False)
        return policy, {'eligible': False, 'reason': 'No training choices', 'counts': counts}
    best = .25
    if any(partitions['tune']):
        candidates = [(evaluate(partitions['tune'], fit_groups(partitions['train'], r))['log_loss'], r)
                      for r in (.05, .25, 1.)]
        best = min(candidates)[1]
    fit = partitions['train'] + partitions['tune']
    w = fit_groups(fit, best)
    test = partitions['test']
    metrics = {'fitted': evaluate(test, w), 'nearest': evaluate(test, np.array([-1., 0., 0.])),
               'uniform': evaluate(test, np.zeros(len(w)))}
    support = metrics['fitted']
    # Four binary alternatives, for example, cannot establish that a new default
    # beats the existing policy. Keep the weights available for offline review.
    enough = (sum(map(len, fit)) >= 30 and support['matches'] >= 2 and
              support.get('choices', 0) >= 10)
    candidate = enough and support['top1'] > metrics['nearest']['top1']
    policy = TargetPolicy(tuple(map(float, w)), False)
    report = {'schema': 1, 'lead_s': LEAD, 'pose_fresh_s': POSITION_AGE,
              'observed_effect_max_age_s': SIGNAL_AGE, 'end_contact_tolerance_s': END_TOLERANCE,
              'counts': counts, 'split_choices': {k: sum(map(len, v)) for k, v in partitions.items()},
              'final_fit_choices': sum(map(len, fit)), 'ridge': best, 'eligible': policy.eligible,
              'reason': ('Requires independent simulation review' if candidate else
                         'Insufficient choice coverage' if not enough else 'Nearest baseline retained'),
              'test': metrics}
    return policy, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path, help='Private JSON list of explicit replay paths')
    parser.add_argument('--split-report', required=True, type=Path, help='Frozen movement training report')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        paths = json.loads(args.inputs.read_text())
        if not isinstance(paths, list) or not 5 <= len(paths) <= 1000 or not all(isinstance(p, str) and p for p in paths):
            raise ValueError('Expected five to 1,000 explicitly selected local files')
        outputs = {args.output.resolve(), args.report.resolve()}
        if len(outputs) != 2 or outputs.intersection(p.resolve() for p in [args.inputs, args.split_report, *map(Path, paths)]):
            raise ValueError('Model and report must be separate from all inputs')
        split = json.loads(args.split_report.read_text())['split']
        groups, total = {}, Counter()
        for number, path in enumerate(paths, 1):
            try:
                key, rows, counts = replay_choices(path)
            except (OSError, ReplayError, zipfile.BadZipFile) as error:
                raise ValueError(f'Unable to validate replay {number}') from error
            if key in groups:
                raise ValueError('Duplicate replay')
            groups[key] = rows
            total.update(counts)
        policy, report = experiment(groups, split, dict(total))
        documents = [(args.output, policy.to_dict()), (args.report, report)]
        for path, document in documents:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(path, json.dumps(document, separators=(',', ':'), allow_nan=False).encode())
    except (ValueError, TypeError, KeyError, OSError, np.linalg.LinAlgError) as error:
        parser.exit(2, f'Game contact-choice training failed: {error}\n')
    print(f'Saved local game contact-choice policy and report. Eligible: {policy.eligible}.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
