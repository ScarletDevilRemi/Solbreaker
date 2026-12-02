"""Compare frozen combat challengers to one incumbent on the same native stock schedule."""
import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
import json
from math import comb
from pathlib import Path

from . import neural_blitz_combat_eval as evaluation
from .bot_elo_series import _run_lock, _save
from .bot_stream_battles import _isolated_map
from .connection import atomic_write
from .neural_blitz_combat_morning import _ratings
from .neural_evaluation import _asset_paths, _assets_digest, _digest, _engine
from .neural_training import _worker_environment
from .resource_source import resolve_resource_root


def bind(path, value):
    if path.is_file():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f"Frozen evaluation input changed: {path}")
    else:
        _save(path, value)


def read_arm(output, arm, cases, pin):
    descriptor = json.loads((output / f"{arm}.json").read_bytes())
    if descriptor["protocol_sha256"] != pin:
        raise ValueError(f"Checkpoint {arm} belongs to another protocol")
    model = descriptor["sha256"]
    rows = []
    for i, case in enumerate(cases):
        path = output / f"{arm}-{i:03}.json"
        row = json.loads(path.read_bytes())
        evaluation._validate(row, arm, case, model, pin)
        rows.append(row)
    return rows


def compare(output, cases, pin, challenger="after"):
    if challenger not in ("after", "shadow"):
        raise ValueError("Choose a registered challenger")
    before = read_arm(output, "before", cases, pin)
    after = read_arm(output, challenger, cases, pin)
    # The overnight summarizer calls the right side of each comparison "after".
    # Integrity and actual arm names were checked above on the original receipts.
    right = after if challenger == "after" else [dict(r, arm="after") for r in after]
    summary = evaluation.summarize(before + right, cases, ["before", "after"])
    if challenger == "shadow":
        summary["arms"]["shadow"] = summary["arms"].pop("after")
        paired = summary["paired"]["before"]
        paired["shadow_minus_comparator_by_map"] = paired.pop("after_minus_comparator_by_map")
    blocks = Counter()
    for first, last in zip(before, after, strict=True):
        c = first["case"]
        blocks[f"{c['map']}/{c['seed']}"] += last["score"] - first["score"]
    improved = sum(v > 0 for v in blocks.values())
    regressed = sum(v < 0 for v in blocks.values())
    n = improved + regressed
    sign_p = min(1., 2 * sum(comb(n, i) for i in range(min(improved, regressed) + 1)) / 2**n)
    result = dict(protocol_sha256=pin, **summary,
                  elo_vs_stock={k: _ratings(v) for k, v in (("before", before), (challenger, after))},
                  paired_score_difference=sum(blocks.values()) / len(cases),
                  point_deltas_by_map_seed=dict(blocks), two_sided_non_tied_block_sign_p=sign_p)
    bind(output / ("results-shadow.json" if challenger == "shadow" else "results.json"), result)
    return result


def run(game, output, maps, seed, arm, weights, workers):
    from .neural_blitz_combat_ppo import CombatPolicy

    if not 1 <= workers <= 64:
        raise ValueError("Expected 1 to 64 local workers")
    game = resolve_resource_root(game).resolve()
    output = output.resolve()
    if output.is_relative_to(game):
        raise ValueError("Choose an output separate from game assets")
    cases = evaluation.plan(maps, seed, lineups=2)
    model = weights.read_bytes()
    CombatPolicy.from_bytes(model, device="cpu")
    digest = sha256(model).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    with _run_lock(output), _worker_environment():
        sources = evaluation._sources()
        names = [p.relative_to(game).as_posix() for p in _asset_paths(game, cases)]
        protocol = dict(format="solbreaker-combat-paired-screen-v1", cases=cases, seed=seed,
                        sources=sources, opponent="stock", greedy_neural=True,
                        game_assets_sha256=_assets_digest(game, names), engine=_engine())
        bind(output / "plan.json", protocol)
        pin = _digest(protocol)
        dest = output / f"{digest}.npz"
        if not dest.exists():
            atomic_write(dest, model)
        if sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError("Corrupt frozen weights")
        bind(output / f"{arm}.json", dict(sha256=digest, protocol_sha256=pin))
        play = partial(evaluation._play, game=game, assets={arm: (str(dest), digest)}, pin=pin,
                       sources=sources)
        missing = []
        for i, case in enumerate(cases):
            path = output / f"{arm}-{i:03}.json"
            if path.is_file():
                evaluation._validate(json.loads(path.read_bytes()), arm, case, digest, pin)
            else:
                missing.append(i)

        def record(slot, row):
            i = missing[slot]
            evaluation._validate(row, arm, cases[i], digest, pin)
            _save(output / f"{arm}-{i:03}.json", row)
            print(f"Completed {arm} room {i + 1}/{len(cases)}", flush=True)

        if missing:
            _isolated_map(play, [(arm, cases[i]) for i in missing], workers, on_result=record)
        rows = read_arm(output, arm, cases, pin)
        rating = _ratings(rows)
        print(json.dumps(rating), flush=True)
        challengers = ("after", "shadow") if arm == "before" else (arm,)
        for challenger in challengers:
            if all((output / f"{other}-{i:03}.json").is_file()
                   for other in ("before", challenger) for i in range(len(cases))):
                compare(output, cases, pin, challenger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("game", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--maps", nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=("before", "after", "shadow"), required=True)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
