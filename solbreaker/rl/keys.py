"""Event-based driving: the policy presses and releases W, A, S, D like a player.

Each step, each key head chooses ``KEEP`` (0), ``PRESS`` (1) or ``RELEASE`` (2). The held keys
persist between steps and are sent every step as the control flags a client sends
(``battle.dispatch_input`` via ``send_control``). A held key can only be kept or released and
a free key only kept or pressed (the other option is masked), so "no change" is always available
and is the natural default: a tank drives on with W held, and stays still with nothing held, at
no decision cost. The actor observes its own held keys (``keys_held``, 4 floats in W, A, S, D
order), as a client knows its own keys.

Labels come from per-step held-key states (``DRIVE_FLAGS`` classes: the teacher's control flags,
or a replay's drive class inferred from hull motion): the event at step t is the change from the
keys held during step t-1 to those held during step t. ``smooth_bits`` removes one-step blips of
a single key (motion-derived replay states flicker at the class thresholds).
"""
from __future__ import annotations

import numpy as np

# Control flags (the client's movement bits) and the per-step drive classes, defined here and
# re-exported by ``rl.env``.
FORWARD, BACKWARD, LEFT, RIGHT = 1, 2, 4, 8
DRIVE_FLAGS = (0, FORWARD, BACKWARD, LEFT, RIGHT, FORWARD | LEFT, FORWARD | RIGHT,
               BACKWARD | LEFT, BACKWARD | RIGHT)

KEYS = ('w', 'a', 's', 'd')
KEY_BITS = (FORWARD, LEFT, BACKWARD, RIGHT)
KEY_HEADS = tuple(f'key_{k}' for k in KEYS)
KEEP, PRESS, RELEASE = 0, 1, 2
KEY_EVENTS = 3
STEP_SECONDS = .1
WIGGLE_SECONDS = 1.      # A <-> D switch within this time counts as a wiggle


def held_vector(flags):
    """Control flags -> (4,) float32 held W, A, S, D."""
    return np.array([float(bool(flags & bit)) for bit in KEY_BITS], np.float32)


def apply_events(flags, events):
    """Held flags + {head: event} -> new held flags (invalid events are no-ops)."""
    for head, bit in zip(KEY_HEADS, KEY_BITS):
        e = int(events.get(head, KEEP))
        if e == PRESS:
            flags |= bit
        elif e == RELEASE:
            flags &= ~bit
    return flags


def events_between(before, after):
    """Per-key events that turn held flags ``before`` into ``after``."""
    out = {}
    for head, bit in zip(KEY_HEADS, KEY_BITS):
        was, now = bool(before & bit), bool(after & bit)
        out[head] = KEEP if was == now else PRESS if now else RELEASE
    return out


def flags_of(drive):
    """Drive class indices (-1 = unknown) -> control flags (-1 kept)."""
    drive = np.asarray(drive)
    table = np.asarray(DRIVE_FLAGS + (0,), np.int16)
    return np.where(drive >= 0, table[np.clip(drive, 0, len(DRIVE_FLAGS) - 1)], -1).astype(np.int16)


def smooth_bits(flags, min_run=2):
    """Remove runs shorter than ``min_run`` steps of each key bit (on or off) that sit between
    two runs of the other state. Unknown steps (-1) split sequences and are kept."""
    flags = np.asarray(flags, np.int16).copy()
    known = flags >= 0
    for bit in KEY_BITS:
        on = (flags & bit) > 0
        n = len(flags)
        i = 0
        while i < n:
            if not known[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and known[j + 1] and on[j + 1] == on[i]:
                j += 1
            inner = i > 0 and known[i - 1] and j + 1 < n and known[j + 1]
            if inner and j - i + 1 < min_run:
                fill = on[i - 1]
                for k in range(i, j + 1):
                    flags[k] = flags[k] | bit if fill else flags[k] & ~bit
                    on[k] = fill
            i = j + 1
    return flags


def sequence_labels(flags):
    """Per-step held flags of one contiguous sequence (-1 = unknown) -> (events (n, 4) int16 with
    -1 where the step or its predecessor is unknown, held-before (n, 4) float32)."""
    flags = np.asarray(flags, np.int16)
    n = len(flags)
    events = np.full((n, 4), -1, np.int16)
    held = np.zeros((n, 4), np.float32)
    for t in range(n):
        prev = flags[t - 1] if t > 0 else -1
        if prev >= 0:
            held[t] = held_vector(int(prev))
        elif flags[t] >= 0:
            held[t] = held_vector(int(flags[t]))
        if prev >= 0 and flags[t] >= 0:
            e = events_between(int(prev), int(flags[t]))
            events[t] = [e[h] for h in KEY_HEADS]
    return events, held


def window_labels(drive, window, step, *, skip=None):
    """Teacher rows (any order) -> (events (N, 4), held-before (N, 4)) by (window, step) sequences.
    Rows where ``skip`` is True (e.g. DAgger learner seats, whose held keys were the learner's)
    get no event labels; their held-before input still follows the teacher labels."""
    drive, window, step = map(np.asarray, (drive, window, step))
    events = np.full((len(drive), 4), -1, np.int16)
    held = np.zeros((len(drive), 4), np.float32)
    order = np.lexsort((step, window))
    w, s = window[order], step[order]
    starts = np.r_[0, np.flatnonzero((np.diff(w) != 0) | (np.diff(s) != 1)) + 1]
    ends = np.r_[starts[1:], len(order)]
    flags = flags_of(drive)
    for a, b in zip(starts, ends):
        rows = order[a:b]
        e, h = sequence_labels(flags[rows])
        events[rows], held[rows] = e, h
    if skip is not None:
        events[np.asarray(skip, bool)] = -1
    return events, held


def event_stats(flags, seconds=None):
    """Statistics of one held-flags sequence (-1 = unknown): presses per minute (per key and
    total), hold durations (s) per key, and A/D wiggles (a switch between A and D, either
    direction, within ``WIGGLE_SECONDS``) per minute."""
    flags = np.asarray(flags, np.int16)
    known = flags >= 0
    minutes = (seconds if seconds is not None else known.sum() * STEP_SECONDS) / 60.
    presses, holds = {}, {}
    for key, bit in zip(KEYS, KEY_BITS):
        on = ((flags & bit) > 0) & known
        starts = np.flatnonzero(on & ~np.r_[False, on[:-1]] & np.r_[False, known[:-1]])
        presses[key] = len(starts)
        runs, length = [], 0
        for t in range(len(flags)):
            if on[t]:
                length += 1
            elif length:
                if known[t]:
                    runs.append(length * STEP_SECONDS)
                length = 0
        holds[key] = runs
    wiggles = 0
    last = None                              # (key, step) of the last A or D press
    for t in range(1, len(flags)):
        if not (known[t] and known[t - 1]):
            continue
        for key, bit in (('a', LEFT), ('d', RIGHT)):
            if flags[t] & bit and not flags[t - 1] & bit:
                if last is not None and last[0] != key and (t - last[1]) * STEP_SECONDS <= WIGGLE_SECONDS:
                    wiggles += 1
                last = (key, t)
    return dict(minutes=float(minutes), presses=presses, holds=holds, wiggles=wiggles)
