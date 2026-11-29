"""Outcome-only chess Elo for reciprocal checkpoint matches.

The stock anchor is 100 and expected score for A against B is
1 / (1 + 10 ** ((R_B - R_A) / 400)). A draw scores one half. For each
matchup we average the games within each independent opening, then weight
openings equally. Joint ratings maximize the resulting Bradley–Terry
fractional-score likelihood with the anchor fixed. No chronological ordering
or choice of K affects the batch fit.

Confidence limits assume independent openings representative of the opening
population, and a common additive rating scale. Within an opening, any number
of side swaps or correlated games may be present. A bounded-score Chernoff
bound inverts n * KL(observed_score || expected_score) <= log(2*m/alpha),
where m is the number of anchor-connected matchups. Bonferroni coverage across
matchups permits reusing an opening for different opponents. Adding simultaneous
log-odds bounds along matchup paths gives conservative anchored Elo limits.
None represents an unidentified rating or an open end of an interval.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
import math


_ELO_PER_LOGIT = 400.0 / math.log(10.0)


@dataclass(frozen=True)
class GameResult:
    """Outcome from first's perspective. Reuse opening across its side swaps."""

    opening: str
    first: str
    second: str
    score: float

    def __post_init__(self):
        for name in (self.opening, self.first, self.second):
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Opening and checkpoint names must be nonempty strings")
        if self.first == self.second:
            raise ValueError("A checkpoint cannot be its own opponent")
        _game_score(self.score)


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _game_score(score):
    if _finite(score, "Score") not in (0, 0.5, 1):
        raise ValueError("A game score must be 0, 0.5, or 1")


def _logistic(logit):
    tail = math.exp(-abs(logit))
    return 1.0 / (1.0 + tail) if logit >= 0 else tail / (1.0 + tail)


def elo_expected(rating: float, opponent_rating: float) -> float:
    """Return the expected game score on the chess 400-point scale."""
    difference = _finite(rating, "Rating") - _finite(opponent_rating, "Opponent rating")
    return _logistic(difference / _ELO_PER_LOGIT)


def update_elo(rating: float, opponent_rating: float, score: float, *, k: float = 32.0) -> float:
    """Single-game chess update R' = R + K * (S - E), using pregame ratings."""
    _game_score(score)
    if _finite(k, "K") < 0:
        raise ValueError("K must be nonnegative")
    return rating + k * (score - elo_expected(rating, opponent_rating))


def _logit(p):
    return math.log(p) - math.log1p(-p)


def performance_rating(score: float, *, opponent_rating: float = 100.0) -> float | None:
    """Invert the expected mean score against a fixed opponent. The ends are open."""
    p = _finite(score, "Mean score")
    base = _finite(opponent_rating, "Opponent rating")
    if not 0 <= p <= 1:
        raise ValueError("Mean score must be between zero and one")
    return base + _ELO_PER_LOGIT * _logit(p) if 0 < p < 1 else None


def _cross_entropy(p, logit):
    # Stable softplus(logit) - p * logit even for very unequal ratings.
    linear = (1 - p) * logit if logit >= 0 else -p * logit
    return linear + math.log1p(math.exp(-abs(logit)))


def _lower_logit(p, divergence):
    """Lower endpoint in log-odds space, including exact boundary behavior."""
    if p == 0:
        return -math.inf
    if p == 1:
        return -math.log(math.expm1(divergence))
    center = _logit(p)
    threshold = _cross_entropy(p, center) + divergence
    step = 1.0
    while _cross_entropy(p, center - step) < threshold:
        step *= 2
    lo, hi = center - step, center
    for _ in range(64):
        mid = (lo + hi) / 2
        if _cross_entropy(p, mid) > threshold:
            lo = mid
        else:
            hi = mid
    return lo


def _limits(p, n, comparisons, alpha):
    divergence = math.log(2 * comparisons / alpha) / n
    return (_ELO_PER_LOGIT * _lower_logit(p, divergence),
            -_ELO_PER_LOGIT * _lower_logit(1 - p, divergence))


def _reachable(graph, start):
    seen = {start}
    pending = [start]
    while pending:
        for other in graph[pending.pop()] - seen:
            seen.add(other)
            pending.append(other)
    return seen


@dataclass(frozen=True)
class _Matchup:
    first: str
    second: str
    openings: int
    score: float
    wins: int
    draws: int
    losses: int


def _matchups(results):
    grouped = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(lambda: [0, 0, 0])
    openings = defaultdict(set)
    for result in results:
        if not isinstance(result, GameResult):
            raise TypeError("Each ladder result must be a GameResult")
        a, b = sorted((result.first, result.second))
        score = result.score if result.first == a else 1 - result.score
        grouped[a, b][result.opening].append(score)
        counts[a, b][2 - int(2 * score)] += 1
        openings[a].add(result.opening)
        openings[b].add(result.opening)
    rows = []
    for (a, b), blocks in sorted(grouped.items()):
        means = [sum(scores) / len(scores) for scores in blocks.values()]
        rows.append(_Matchup(a, b, len(blocks), math.fsum(means) / len(means), *counts[a, b]))
    return rows, openings


def _fit(anchor, core, rows):
    """Fit only the finite, strongly connected component containing the anchor."""
    import numpy as np

    names = sorted(core - {anchor})
    if not names:
        return {anchor: 0.0}
    indices = {name: i for i, name in enumerate(names)}
    rows = [r for r in rows if r.first in core and r.second in core]
    design = np.zeros((len(rows), len(names)))
    for i, row in enumerate(rows):
        if row.first != anchor:
            design[i, indices[row.first]] = 1
        if row.second != anchor:
            design[i, indices[row.second]] = -1
    n = np.array([r.openings for r in rows])
    p = np.array([r.score for r in rows])

    def loss(z):
        # Compute both log probabilities directly to retain minority outcomes.
        return np.dot(n, p * np.logaddexp(0, -z) + (1 - p) * np.logaddexp(0, z))

    theta = np.zeros(len(names))
    for _ in range(256):
        z = design @ theta
        tail = np.exp(-np.abs(z))
        high = 1 / (1 + tail)
        low = tail / (1 + tail)
        # Avoid subtracting nearly equal probabilities on a heavily winning edge.
        residual = np.where(z >= 0, p * low - (1 - p) * high,
                            p * high - (1 - p) * low)
        gradient = design.T @ (n * residual)
        weight = n * high * low
        hessian = design.T @ (weight[:, None] * design)
        delta = np.linalg.solve(hessian, gradient)
        size = np.max(np.abs(delta))
        if size < 1e-10:
            break
        scale = min(1.0, 4.0 / size)
        change = design @ delta
        current = loss(z)
        # Permit a roundoff-sized objective tie close to the optimum.
        while loss(z + scale * change) > current + 4 * np.spacing(current):
            scale *= 0.5
        theta += scale * delta
    else:
        raise ArithmeticError("Anchored Elo likelihood failed to converge")
    return {anchor: 0.0, **dict(zip(names, map(float, theta * _ELO_PER_LOGIT)))}


def _network_limits(anchor, connected, rows, alpha):
    import numpy as np

    names = sorted(connected)
    ix = {name: i for i, name in enumerate(names)}
    dist = np.full((len(names), len(names)), np.inf)
    np.fill_diagonal(dist, 0)
    rows = [r for r in rows if r.first in connected]
    for row in rows:
        lo, hi = _limits(row.score, row.openings, len(rows), alpha)
        a, b = ix[row.first], ix[row.second]
        dist[b, a], dist[a, b] = hi, -lo
    # Each finite edge is an upper bound on a difference of ratings. The
    # shortest path gives the tightest such sum, in either anchor direction.
    for k in range(len(names)):
        dist = np.minimum(dist, dist[:, k, None] + dist[k, :])
    if np.any(np.diag(dist) < -1e-8):
        return None  # The confidence set for a common additive scale is empty.
    root = ix[anchor]
    return {name: (-float(dist[i, root]), float(dist[root, i])) for name, i in ix.items()}


def _anchored(base, offset):
    return base + offset if math.isfinite(offset) else None


def rate_ladder(results: Iterable[GameResult], *, anchor: str = "stock", anchor_rating: float = 100.0,
                confidence: float = 0.95) -> dict:
    """Build a JSON-safe anchored fit, uncertainty limits, and direct performance.

    ratings[name]['vs_anchor'] describes the direct matchup, when played, with
    its own marginal confidence interval. The top-level rating for each name
    uses all anchored matchups and simultaneous intervals. Raw W/D/L are game
    counts. Each opening contributes one score per matchup to the estimators.
    above_anchor and below_anchor describe the direction of separation of the
    point fit. Use the confidence limits to assess evidence for superiority.
    An inconsistent_matchups interval status means the simultaneous bounds
    admit no common additive Elo scale at the specified confidence level.
    """
    if not isinstance(anchor, str) or not anchor.strip():
        raise ValueError("Anchor name must be a nonempty string")
    base = _finite(anchor_rating, "Anchor rating")
    if not 0 < _finite(confidence, "Confidence") < 1:
        raise ValueError("Confidence must be strictly between zero and one")
    alpha = 1 - confidence
    rows, openings = _matchups(results)
    everyone = sorted(set(openings) | {anchor})
    forward, reverse, undirected = ({name: set() for name in everyone} for _ in range(3))
    totals = {name: [0, 0, 0] for name in everyone}
    direct = {}
    for r in rows:
        a, b = r.first, r.second
        for name, other, w, l in ((a, b, r.wins, r.losses), (b, a, r.losses, r.wins)):
            undirected[name].add(other)
            totals[name][0] += w
            totals[name][1] += r.draws
            totals[name][2] += l
            if w or r.draws:
                forward[name].add(other)
                reverse[other].add(name)
            if other == anchor:
                p = r.score if name == a else 1 - r.score
                lo, hi = _limits(p, r.openings, 1, alpha)
                direct[name] = dict(score=p, wins=w, draws=r.draws, losses=l, openings=r.openings,
                                    rating=performance_rating(p, opponent_rating=base),
                                    lower=_anchored(base, lo), upper=_anchored(base, hi))
    wins_from = _reachable(forward, anchor)
    wins_to = _reachable(reverse, anchor)
    core = wins_from & wins_to
    connected = _reachable(undirected, anchor)
    estimates = _fit(anchor, core, rows)
    limits = _network_limits(anchor, connected, rows, alpha)
    ratings = {}
    for name in everyone:
        w, d, l = totals[name]
        status = "rated"
        if name == anchor:
            status = "anchor"
        elif name not in connected:
            status = "disconnected"
        elif name not in core:
            status = ("above_anchor" if name in wins_to else
                      "below_anchor" if name in wins_from else "unidentified")
        lo, hi = limits.get(name, (-math.inf, math.inf)) if limits is not None else (-math.inf, math.inf)
        ratings[name] = dict(rating=(base + estimates[name] if name in estimates else None),
                             lower=(base if name == anchor else _anchored(base, lo)),
                             upper=(base if name == anchor else _anchored(base, hi)), status=status,
                             wins=w, draws=d, losses=l, games=w + d + l, openings=len(openings[name]),
                             vs_anchor=direct.get(name))
    return dict(anchor=anchor, anchor_rating=base, scale=400.0, confidence=confidence,
                interval_status="ok" if limits is not None else "inconsistent_matchups",
                games=sum(r.wins + r.draws + r.losses for r in rows),
                openings=len(set().union(*openings.values())), ratings=ratings)
