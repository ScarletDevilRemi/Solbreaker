"""A finite, synthetic 5×7 tile puzzle with a zoom switch and an acknowledged button.

Input is authored board metadata. The program has no image reader, game client,
controller or action transport. Rows and columns are integer toy-cell addresses.
"""
import argparse
from collections import Counter, deque
from dataclasses import asdict, dataclass
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

from .neural_aim_lesson import COLS, ROWS, _tiles


# X is an explicitly blocked part of the selected panel, . is background, and ?
# is unresolved. Only C is a known, selectable clear tile of that panel.
TILES = frozenset('CX.?')
PLATEAU_MS = 400
MAX_GAP_MS = 160
MAX_JITTER = .06
MIN_CONTRACTION = .25


@dataclass(frozen=True)
class Rect:
    top: int
    left: int
    bottom: int  # exclusive
    right: int   # exclusive

    @property
    def area(self):
        return (self.bottom-self.top)*(self.right-self.left)

    @property
    def center(self):
        # Equidistant middle cells break toward the top and then the left.
        return (self.top+self.bottom-1)//2, (self.left+self.right-1)//2

    def contains(self, row, col):
        return self.top <= row < self.bottom and self.left <= col < self.right


def clear_patch(panel):
    """Maximum-area filled, axis-aligned all-clear rectangle, including a single tile.

    With whole square cells, a geometrically convex union has no reflex grid
    corner and hence is rectangular. This does not approximate a continuous
    silhouette or consider partial cells. Ties prefer width of the smaller
    dimension, then top and left in scan order.
    """
    if (len(panel) != ROWS or any(len(line) != COLS or not set(line) <= TILES for line in panel)):
        raise ValueError('Expected an authored 5×7 C/X/./? panel')
    best = None
    best_rank = (0,0)
    for top in range(ROWS):
        allowed = [True]*COLS
        for row in range(top,ROWS):
            allowed = [ok and tile == 'C' for ok,tile in zip(allowed,panel[row],strict=True)]
            height = row-top+1
            left = 0
            for col, clear in enumerate([*allowed,False]):
                if clear:
                    continue
                width = col-left
                if width:
                    rank = (height*width,min(height,width))
                    rect = Rect(top,left,row+1,col)
                    if rank>best_rank or (rank==best_rank and
                            (rect.top,rect.left,rect.bottom,rect.right) <
                            (best.top,best.left,best.bottom,best.right)):
                        best,best_rank = rect,rank
                left = col+1
    return best


@dataclass(frozen=True)
class Coverage:
    clear: int
    total: int
    unknown: int

    @property
    def above_eighty_percent(self):
        return self.unknown == 0 and 5*self.clear > 4*self.total


def disk_coverage(panel, center, radius):
    """Count every lattice-cell center inside the complete displayed toy disk."""
    if isinstance(radius,bool) or not math.isfinite(radius) or not 0 < radius <= 8:
        raise ValueError('Expected a positive display radius at most eight toy cells')
    y,x = center
    reach = math.ceil(radius)
    clear = total = unknown = 0
    for dy in range(-reach,reach+1):
        for dx in range(-reach,reach+1):
            if dx*dx+dy*dy > radius*radius:
                continue
            total += 1
            row,col = y+dy,x+dx
            if 0 <= row < ROWS and 0 <= col < COLS:
                tile = panel[row][col]
                unknown += tile == '?'
                clear += tile == 'C'
    return Coverage(clear,total,unknown)


@dataclass(frozen=True)
class Frame:
    time_ms: int
    panel: tuple[str,...] | None
    zoomed: bool | None
    ready: bool | None = None
    pointer: tuple[int,int] | None = None
    ring_radius: float | None = None
    begin: bool = False
    acknowledged_entry: int | None = None


@dataclass(frozen=True)
class Decision:
    edge: str
    reason: str
    entry: int
    patch: Rect | None = None
    center: tuple[int,int] | None = None
    coverage: Coverage | None = None
    # Supervision applies to this synthetic button only. Missing observations
    # and transition frames cannot supply a press/wait target.
    button_label: int | None = None


class BoardTeacher:
    def __init__(self):
        self.phase = 'outside'
        self.entry = 0
        self.last_time = -1
        self.begin_held = False
        self._clear_history()

    def _clear_history(self):
        self.patch_key = None
        self.radii = deque()
        self.peak = 0.

    def _settled(self, now, key, radius):
        if (self.patch_key != key or
                self.radii and now-self.radii[-1][0] > MAX_GAP_MS):
            self._clear_history()
            self.patch_key = key
        self.radii.append((now,radius))
        self.peak = max(self.peak,radius)
        while len(self.radii)>1 and self.radii[1][0] <= now-PLATEAU_MS:
            self.radii.popleft()
        values = [v for _,v in self.radii]
        return (len(values)>=5 and now-self.radii[0][0] >= PLATEAU_MS and
                max(values)-min(values) <= MAX_JITTER and self.peak-max(values) >= MIN_CONTRACTION)

    def step(self, frame):
        if type(frame.time_ms) is not int or frame.time_ms <= self.last_time:
            raise ValueError('Toy frames require strictly increasing integer milliseconds')
        if (type(frame.begin) is not bool or any(v is not None and type(v) is not bool
                for v in (frame.zoomed, frame.ready)) or
                frame.acknowledged_entry is not None and
                (type(frame.acknowledged_entry) is not int or frame.acknowledged_entry <= 0)):
            raise ValueError('Invalid toy event or observed switch state')
        self.last_time = frame.time_ms
        new_entry = frame.begin and not self.begin_held
        self.begin_held = frame.begin

        if frame.pointer is not None and (
                not isinstance(frame.pointer,tuple) or len(frame.pointer)!=2 or
                any(type(x) is not int for x in frame.pointer) or
                not 0<=frame.pointer[0]<ROWS or not 0<=frame.pointer[1]<COLS):
            raise ValueError('Synthetic pointer must be a board-cell address')
        if self.phase == 'outside':
            if new_entry and frame.zoomed is False and frame.panel is not None:
                self.entry += 1
                self.phase = 'entering'
                return Decision('zoom_in','new_entry',self.entry)
            return Decision('idle','outside',self.entry)
        if frame.zoomed is None:
            self._clear_history()
            return Decision('abstain','unknown_zoom_state',self.entry)
        if not frame.zoomed:
            if self.phase == 'entering':
                return Decision('wait','awaiting_zoom_view',self.entry)
            self.phase = 'outside'
            self._clear_history()
            return Decision('idle','zoom_out_observed',self.entry)
        if self.phase == 'exiting':
            return Decision('wait','awaiting_zoom_out',self.entry)
        if self.phase == 'pressed':
            if frame.acknowledged_entry == self.entry:
                self.phase = 'exiting'
                return Decision('zoom_out','matching_toy_event',self.entry)
            return Decision('wait','awaiting_matching_toy_event',self.entry)

        self.phase = 'inside'
        rect = clear_patch(frame.panel) if frame.panel is not None else None
        if rect is None:
            self._clear_history()
            return Decision('abstain','no_certified_patch',self.entry)
        center = rect.center
        if frame.pointer is None or frame.ready is None:
            self._clear_history()
            return Decision('abstain','missing_pointer_or_readiness',self.entry,rect,center)
        if frame.pointer != center:
            self._clear_history()
            return Decision('select_tile','point_at_patch_center',self.entry,rect,center,button_label=0)
        if not frame.ready:
            self._clear_history()
            return Decision('wait','cooldown',self.entry,rect,center,button_label=0)
        if frame.ring_radius is None:
            self._clear_history()
            return Decision('abstain','ring_not_visible',self.entry,rect,center)
        coverage = disk_coverage(frame.panel,center,frame.ring_radius)
        if coverage.unknown:
            self._clear_history()
            return Decision('abstain','unresolved_cell_inside_ring',self.entry,rect,center,coverage)
        plateau = self._settled(frame.time_ms,(tuple(frame.panel),rect),frame.ring_radius)
        if coverage.above_eighty_percent or plateau:
            self.phase = 'pressed'
            reason = 'above_eighty_percent' if coverage.above_eighty_percent else 'observed_plateau'
            return Decision('press',reason,self.entry,rect,center,coverage,1)
        return Decision('wait','insufficient_clearance_or_settling',self.entry,rect,center,coverage,0)


def _frames(panel, radii):
    teacher = BoardTeacher()
    patch = clear_patch(panel)
    center = patch.center if patch else None
    frames = [Frame(0,panel,False,begin=True),Frame(100,panel,True,True,(0,0))]
    for i, observation in enumerate(radii):
        radius,ready = observation if isinstance(observation,tuple) else (observation,True)
        frames.append(Frame(200+100*i,panel,True,ready,center,radius))
    end = frames[-1].time_ms
    frames.extend([Frame(end+100,panel,True,True,center,1.,acknowledged_entry=99),
                   Frame(end+200,panel,True,True,center,1.,acknowledged_entry=1),
                   Frame(end+300,panel,False),Frame(end+400,panel,False,begin=True)])
    return [dict(frame=asdict(frame),decision=asdict(teacher.step(frame))) for frame in frames]


def _episode(name, panel, trace):
    steps = []
    for item in trace:
        observation = dict(item['frame'])
        del observation['panel']  # Stored once for the whole episode.
        d = item['decision']
        edge = d['edge']
        steps.append(dict(observation=observation, action=dict(
            zoom={'zoom_in':1,'zoom_out':2}.get(edge,0),
            tile=d['center'] if edge=='select_tile' else None,
            button=d['button_label'] if d['button_label'] is not None else 0),
            valid=dict(zoom=observation['zoomed'] is not None and edge!='abstain',
                       tile=edge=='select_tile',button=d['button_label'] is not None)))
    return dict(episode=name,panel=panel,steps=steps)


def run(output):
    out = Path(output)
    out.mkdir(parents=True,exist_ok=False)
    panels = {
        'exact_eighty_then_settled': ('.......','.CCC...','.CCC...','.......','.......'),
        'direct_clear': ('.......','.CCC...','.CCC...','.CCC...','.......'),
        'blocked_center': ('CCCCCCC','CCCCCCC','CCCXCCC','CCCCCCC','CCCCCCC'),
        'grey_background': ('.......',)*5,
        'singleton': ('.......','.......','..C....','.......','.......'),
        'outside_rectangle_clear': ('.......','..C....','.CCC...','..C....','.......'),
        'unknown_neighbor': ('.???...','.CCC...','.CCC...','.......','.......'),
    }
    radii = [2.2,1.0,1.02,1.0,1.03,1.01,1.0]
    panels['dropout_resets_settling'] = panels['exact_eighty_then_settled']
    panels['visible_cooldown'] = panels['direct_clear']
    special = dict(singleton=[1.,.75],outside_rectangle_clear=[1.],
                   dropout_resets_settling=[2.2,1.01,None,1.01,1.02,1.01,1.03,1.02],
                   visible_cooldown=[(1.,False),(1.,False),1.])
    examples = {name:_frames(panel,special.get(name,radii)) for name,panel in panels.items()}
    episodes = [_episode(name,panel,examples[name]) for name,panel in panels.items()]
    rng = np.random.default_rng(731943)
    random_counts = Counter()
    for i in range(32):
        grid = _tiles(rng)
        panel = tuple(''.join('C' if x else 'X' for x in row) for row in grid)
        rect = clear_patch(panel)
        if rect is None or any(panel[y][x]!='C' for y in range(rect.top,rect.bottom)
                                for x in range(rect.left,rect.right)):
            raise ValueError('Incorrect rectangle on generated toy board')
        trajectory = _frames(panel,[(2.2,False),2.2,1.8,1.6,1.4,1.,.8])
        episodes.append(_episode(f'generated-{i+1:02}',panel,trajectory))
        edges = Counter(x['decision']['edge'] for x in trajectory)
        random_counts['boards'] += 1
        random_counts['exactly_one_press'] += edges['press']==1
        random_counts['matched_exit'] += edges['zoom_out']==1
        random_counts['known_clear_center'] += panel[rect.center[0]][rect.center[1]]=='C'
    outcomes = {k:dict(Counter(row['decision']['reason'] for row in v)) for k,v in examples.items()}
    samples = Counter()
    for episode in episodes:
        complete = False
        for step in episode['steps']:
            samples['frames'] += 1
            act,valid = step['action'],step['valid']
            if valid['button']:
                samples['known_button_press' if act['button'] else 'known_button_wait'] += 1
            else:
                samples['unknown_button'] += 1
            samples['tile_selection_labels'] += valid['tile']
            samples['zoom_labels'] += valid['zoom']
            samples['zoom_in_edges'] += valid['zoom'] and act['zoom']==1
            samples['zoom_out_edges'] += valid['zoom'] and act['zoom']==2
            complete |= valid['zoom'] and act['zoom']==2
        samples['episodes_with_acknowledged_click_and_exit'] += complete
    demos = dict(format='solbreaker-authored-board-demonstrations-v1',source='synthetic-board-metadata',
                 split_unit='whole episode and board geometry; no split assigned',
                 encoding=dict(zoom=['hold','zoom_in','zoom_out'],button=['wait','press'],
                               tile='zero-based (row, column) when valid; null otherwise',
                               valid='Per-head masks. The zero placeholder on a masked button is not a wait label.'),
                 episodes=episodes)
    encoded = (json.dumps(demos,separators=(',',':'),allow_nan=False)+'\n').encode()
    (out/'demonstrations.json').write_bytes(encoded)
    receipt = dict(schema='solbreaker-flat-tile-zoom-lesson-v1',source='synthetic tile metadata only',
                   generated_seed=731943,board_shape=[ROWS,COLS],generated_counts=dict(random_counts),
                   measured_fixture_reasons=outcomes,episodes=len(episodes),demonstration_counts=dict(samples),
                   demonstrations_sha256=sha256(encoded).hexdigest(),demonstrations_bytes=len(encoded),
                   center='Largest solid all-clear axis-aligned tile rectangle, including singletons; upper-left central tile on ties.',
                   disk='Each lattice-cell center in the displayed disk contributes once to the denominator. '
                        'All known clear selected-panel tiles count positive, including outside the rectangle. '
                        'Off-panel cells, background and blocked tiles count zero. '
                        'Any unresolved disk cell masks the button label.',
                   settling=dict(minimum_span_ms=PLATEAU_MS,minimum_observations=5,maximum_gap_ms=MAX_GAP_MS,
                                 maximum_radius_spread=MAX_JITTER,minimum_prior_contraction=MIN_CONTRACTION),
                   supervision='Synthetic decision labels and synthetic acknowledgment tokens only. '
                               'The measured radius plateau is a separate rule and can qualify below 80%. '
                               'Missing observations are unlabeled. No human controls or gameplay outcomes were measured.')
    (out/'examples.json').write_text(json.dumps(examples,indent=2,allow_nan=False)+'\n')
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    print(json.dumps(run(parser.parse_args().output),indent=2))
