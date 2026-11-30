"""A synthetic Blitz HUD lesson using two flat tile panels and an ordinary button.

This generator only admits its own small boards. There is no camera, external
image/mask input, physical ranging, gameplay recording or game-control output.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

WIDTH, HEIGHT, CELL = 160, 90, 9
ROWS, COLS = 5, 7
AROUND = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _interior(tiles):
    """Choose a core cell of a substantial four-connected region of this toy panel."""
    unseen = {(y, x) for y, x in zip(*np.nonzero(tiles))}
    candidates = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        group = {start}
        queue = [start]
        while queue:
            y, x = queue.pop()
            near = {(y + dy, x + dx) for dy, dx in AROUND} & unseen
            unseen -= near
            group.update(near)
            queue.extend(near)
        if len(group) < 5:
            continue
        # Erode from the edges. Thin one-cell strips have no eligible interior.
        core = group
        depth = 0
        while True:
            inner = {(y, x) for y, x in core if all((y + dy, x + dx) in core for dy, dx in AROUND)}
            if not inner:
                break
            core = inner
            depth += 1
        if depth:
            cy, cx = np.mean(sorted(group), axis=0)
            best = min(core, key=lambda cell: ((cell[0] - cy) ** 2 + (cell[1] - cx) ** 2, cell))
            candidates.append((-len(group), -depth, best, group))
    if not candidates:
        return None, set()
    _, _, best, group = min(candidates, key=lambda entry: entry[:3])
    return best, group


def _tiles(rng):
    grid = rng.random((ROWS, COLS)) < .12
    y = int(rng.integers(ROWS - 2))
    x = int(rng.integers(COLS - 2))
    grid[y:y + 3, x:x + 3] = True
    return grid


def _point(origin, tile):
    y, x = tile
    return origin[0] + int(x) * CELL + CELL // 2, origin[1] + int(y) * CELL + CELL // 2


def _teacher(board, cursor, ready):
    if not board['near']:
        return None, None, set()
    selected = board['selected']
    if selected is None:
        return None, 0, set()
    cell, group = _interior(board['tiles'][selected])
    if cell is None:
        return None, 0, set()
    goal = _point(board['origins'][selected], cell)
    centered = max(abs(a - b) for a, b in zip(cursor, goal)) <= 1
    return goal, int(ready and centered), group


def _draw(board, cursor, ready):
    from PIL import Image, ImageDraw

    img = Image.new('RGB', (WIDTH, HEIGHT), (25, 32, 43))
    draw = ImageDraw.Draw(img)
    draw.text((4, 0), 'CLOSE' if board['near'] else 'AWAY', fill=(220, 227, 232))
    draw.rectangle((98, 1, 156, 15), fill=(69, 144, 118) if ready else (82, 82, 96))
    draw.text((101, 1), 'READY' if ready else 'WAIT', fill='white')
    for side, ((ox, oy), grid) in enumerate(zip(board['origins'], board['tiles'])):
        border = (250, 209, 77) if board['selected'] == side else (81, 91, 105)
        draw.rectangle((ox - 3, oy - 3, ox + COLS * CELL + 1, oy + ROWS * CELL + 1), fill=border)
        for y, x in np.ndindex(grid.shape):
            color = board['plain'] if grid[y, x] else board['red']
            px, py = ox + x * CELL, oy + y * CELL
            draw.rectangle((px, py, px + CELL - 1, py + CELL - 1), fill=(50, 52, 58))
            draw.rectangle((px + 1, py + 1, px + CELL - 1, py + CELL - 1), fill=color)
    x, y = cursor
    # A static cyan game pointer. It does not indicate whether the teacher would press.
    draw.rectangle((x - 2, y - 2, x + 2, y + 2), outline=(0, 0, 0))
    draw.rectangle((x - 1, y - 1, x + 1, y + 1), fill=(55, 243, 245))
    return img


def _rgb(rng, color):
    return tuple(int(n) for n in np.clip(np.array(color) + rng.integers(-12, 13, size=3), 0, 255))


def _generate(folder, seed, boards):
    from .neural_player_view import FORMAT

    folder.mkdir()
    frames = folder / 'frames'
    frames.mkdir()
    rng = np.random.default_rng(seed)
    segments, truth = [], []
    modes = ['normal'] * 9 + ['all_red', 'no_selection', 'away']
    for i in range(boards):
        mode = modes[i % len(modes)]
        selected = int(rng.integers(2))
        grids = [_tiles(rng), _tiles(rng)]
        if mode == 'all_red':
            grids[selected][:] = False
        origins = [(int(rng.integers(5, 13)) + side * 78, int(rng.integers(24, 35))) for side in range(2)]
        board = dict(tiles=grids, origins=origins, selected=None if mode == 'no_selection' else selected,
                     near=mode != 'away', plain=_rgb(rng, [173, 183, 183]), red=_rgb(rng, [185, 63, 73]))
        key = dict(board, tiles=[g.astype(int).tolist() for g in grids])
        record = sha256(json.dumps(key, separators=(',', ':'), sort_keys=True).encode()).hexdigest()
        name = f'board-{i:04}'
        if mode == 'normal':
            goal, _, group = _teacher(board, (0, 0), False)
            x, y = goal
            flip = int(rng.choice([-1, 1]))
            other = sorted(p for p in group if _point(origins[selected], p) != goal)
            other_xy = _point(origins[selected], other[int(rng.integers(len(other)))])
            conditions = [('ready_center', (x, y), True), ('ready_near_center', (x + flip, y), True),
                          ('ready_offset_same_tile', (x + flip * 3, y), True),
                          ('ready_other_plain', other_xy, True), ('reloading_center', (x, y), False)]
        else:
            cursor = _point(origins[selected], (int(rng.integers(ROWS)), int(rng.integers(COLS))))
            conditions = [(mode + '_ready', cursor, True), (mode + '_busy', cursor, False)]
        for j, (condition, cursor, ready) in enumerate(conditions):
            goal, click, group = _teacher(board, cursor, ready)
            image = frames / f'{name}-{j}.png'
            _draw(board, cursor, ready).save(image)
            row = dict(time_ms=j * 100, image='frames/' + image.name, sha256=sha256(image.read_bytes()).hexdigest())
            if click is not None:
                row['input'] = dict(time_ms=row['time_ms'], fire=click)
                if goal is not None:
                    row['input']['aim_xy'] = [goal[0] / WIDTH, goal[1] / HEIGHT]
            # A frame is an independent puzzle. The recording ID groups all versions of one board.
            segments.append(dict(recording_id=record, source='synthetic', frames=[row]))
            truth.append(dict(board=record, frame=row['sha256'], condition=condition, ready=ready,
                              click=click, goal=goal, origin=origins[selected], region=group))
    manifest = folder / 'manifest.json'
    manifest.write_text(json.dumps(dict(format=FORMAT, segments=segments), separators=(',', ':')))
    return manifest, truth


def _measure(policy, clips, truth):
    counts = Counter()
    conditions = {}
    for obs, row in zip(clips, truth, strict=True):
        if row['click'] is None:
            counts['skipped_non_close'] += 1
            continue
        prediction, _ = policy.predict(obs)
        click, expected = int(prediction['fire'][0]), row['click']
        counts['evaluated'] += 1
        counts['correct_click_or_wait'] += click == expected
        counts['true_press'] += expected
        counts['correct_press'] += expected == click == 1
        counts['false_press'] += expected == 0 and click == 1
        counts['lamp_only_correct'] += row['ready'] == expected
        category = conditions.setdefault(row['condition'], dict(frames=0, predicted_press=0, teacher_press=0))
        category['frames'] += 1
        category['predicted_press'] += click
        category['teacher_press'] += expected
        if row['goal'] is not None:
            ox, oy = row['origin']
            x, y = prediction['aim_xy'][0] * (WIDTH, HEIGHT)
            chosen = (int((y - oy) // CELL), int((x - ox) // CELL))
            ax, ay = row['goal']
            counts['aim_examples'] += 1
            counts['aim_exact_tile'] += chosen == ((ay - oy) // CELL, (ax - ox) // CELL)
            counts['aim_in_chosen_plain_region'] += chosen in row['region']
    total, positive = counts['evaluated'], counts['true_press']
    return dict(counts=dict(counts), conditions=conditions, button_accuracy=counts['correct_click_or_wait'] / total,
                balanced_button_accuracy=(counts['correct_press'] / positive +
                                          1 - counts['false_press'] / (total - positive)) / 2,
                always_wait_accuracy=(total - positive) / total, ready_lamp_only_accuracy=counts['lamp_only_correct'] / total)


def run(output, *, train_seed=731209, validation_seed=910733, boards=96, validation_boards=32, epochs=16):
    import torch
    from .neural_player_policy import PlayerViewPolicy, evaluate, fit
    from .neural_player_view import iter_segments

    if train_seed == validation_seed or any(not 12 <= n <= 256 for n in (boards, validation_boards)):
        raise ValueError('Use independent seeds and 12–256 synthetic boards per partition')
    if not 1 <= epochs <= 150:
        raise ValueError('Choose between 1 and 150 fitting passes')
    out = Path(output)
    if out.exists():
        raise ValueError('Choose a new output directory for the generated lesson')
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / 'lesson'
        root.mkdir()
        train_path, train_truth = _generate(root / 'train', train_seed, boards)
        test_path, test_truth = _generate(root / 'validation', validation_seed, validation_boards)
        for key in ('board', 'frame'):
            if {r[key] for r in train_truth} & {r[key] for r in test_truth}:
                raise ValueError('Generated partitions overlapped; validation must use independent boards and images')
        train = list(iter_segments(train_path))
        test = list(iter_segments(test_path))
        policy = PlayerViewPolicy(seed=31, device='cpu')
        order = np.random.default_rng(2591)
        def training_examples():
            return (train[i] for i in order.permutation(len(train)))
        fit(policy, training_examples, epochs=epochs, learning_rate=.001)
        policy.save(root / 'player-view.npz')
        report = dict(
            task='Flat tile HUD puzzle; all image content and labels are synthetic',
            teacher='Center of the deepest core of the largest substantial four-connected plain patch in the outlined panel. Press only when the close-mode lamp is active, the button is ready and the cyan pointer is centered. Away examples have no labels.',
            seeds=dict(train=train_seed, validation=validation_seed, actor=31, shuffle=2591),
            boards=dict(train=boards, validation=validation_boards), epochs=epochs, learning_rate=.001,
            validation_unit='Independent board, with several related single-frame button states',
            game_recordings=0, policy_sha256=sha256((root / 'player-view.npz').read_bytes()).hexdigest(),
            train_manifest_sha256=sha256(train_path.read_bytes()).hexdigest(),
            validation_manifest_sha256=sha256(test_path.read_bytes()).hexdigest(),
            supervised_heads=policy.supervised_heads, validation_heads=evaluate(policy, test)['heads'],
            validation=_measure(policy, test, test_truth))
        (root / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        root.rename(out)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--train-seed', type=int, default=731209)
    parser.add_argument('--validation-seed', type=int, default=910733)
    parser.add_argument('--boards', type=int, default=96)
    parser.add_argument('--validation-boards', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=16)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(**vars(args)), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
