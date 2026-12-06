"""Internal module sources for headless arenas (engine, ammo rack, fuel tank, crew).

The installed game data carries module HP, fire chances, crew lists and repair
values (vehicle XML, read by ``module_data``), but **no internal module geometry**:
the collision scenes hold only hull, turret and gun meshes. The server's module,
crew and fire code needs that geometry, so it comes from a pluggable source:

* ``AuthoredVolumes`` (default): boxes placed by vehicle-layout convention from the
  hull/turret collision bounds and the XML pivots. Every manifest is a
  ``local_authored`` document whose ``approximation_notice`` says it is an
  approximation and not game data. The layout rules are in ``_layout``.
* ``ManifestVolumes``: externally prepared manifests (for example viewer data,
  ``transferred_viewer``) loaded through the server's own
  ``internal_geometry.load_experimental_models``, with no code change.

``configure_scene`` attaches the chosen geometry plus the real XML specs to a vehicle
scene exactly as ``BaseEndpoint.configure_internal_modules`` does for a live player.
The fire burn curve is not in the game data either; ``FIRE_POLICY`` is an explicit,
labelled local approximation (the server refuses fire without one).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from ..armor import ArmorModel
from ..internal_geometry import (AUTHORED_VERTEX_FRAME, COORDINATE_SYSTEM, LOCAL_AUTHORED, GeometryConfiguration,
                                 InternalGeometry, InternalMesh, AuthoredProvenance, load_experimental_models,
                                 load_internal_geometry)
from ..module_data import load_module_metadata

VERSION = '1'
AUTHORED_AT = datetime(2026, 12, 2, tzinfo=timezone.utc).isoformat()
NOTICE = ('APPROXIMATION, not game data: internal module boxes placed by layout convention '
          '(engine at the rear, fuel beside it, ammunition under the turret ring, driver front left, '
          'turret crew around the gun) from the hull/turret collision bounds and XML pivots. '
          'Module HP, chances, crew and repair values are the real XML values.')
# LOCAL approximation (the official burn curve is not in the game data): a fire burns
# for 8 s, starting at 2 % of max HP per second and decaying linearly (about 8 % of HP
# in total if not extinguished), and damages the ammo rack at 10 HP/s initially.
FIRE_POLICY = dict(hp_fraction_per_second=.02, module_damage_per_second=10., duration=8.)
DEFAULT_CACHE = Path(__file__).resolve().parents[2] / 'runtime' / 'rl_module_volumes'


def _box(lo, hi):
    """Closed box, outward winding (cross(b - a, c - a) points out)."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    quads = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5))
    tris = []
    for a, b, c, d in quads:
        tris += [(v[a], v[b], v[c]), (v[a], v[c], v[d])]
    return [[list(map(float, p)) for p in t] for t in tris]


def _round(value):
    return [round(float(x), 4) for x in value]


def crew_meshes(metadata):
    """XML people -> mesh names the server can bind (``crew_<holder>`` or numbered)."""
    holders = [person.holder for person in metadata.crew]
    names = []
    for holder in dict.fromkeys(holders):
        count = holders.count(holder)
        if holder == 'radioman':
            continue        # no radioman volume name exists in the server's mesh set
        if count == 1:
            names.append(f'crew_{holder}')
        elif holder in ('gunner', 'loader') and count == 2:
            names += [f'crew_{holder}_1', f'crew_{holder}_2']
    return names


def _layout(model, metadata):
    """mesh name -> (anchor, [(lo, hi), ...]) in anchor-local zero-pose coordinates."""
    parts = {name: tri.reshape(-1, 3) for name, tri, *_ in model.parts}
    definition = model.definition
    hull = parts[definition.hull.geometry]
    lo, hi = hull.min(axis=0), hull.max(axis=0)
    w, h, l = hi - lo
    turret_pos = np.asarray(model.turret_position, dtype=float)
    turret = parts.get(definition.turret.geometry)
    turreted = turret is not None and len(turret) > 0
    y = lambda a, b: (lo[1] + a * h, lo[1] + b * h)
    z = lambda a, b: (lo[2] + a * l, lo[2] + b * l)
    out = {}
    # Hull: engine at the rear, fuel tanks either side of it, ammunition under the ring.
    out['engine'] = ('hull', [((-.3 * w, y(.2, .75)[0], z(.06, .26)[0]), (.3 * w, y(.2, .75)[1], z(.06, .26)[1]))])
    out['fuel'] = ('hull', [((s0 * w, y(.2, .7)[0], z(.28, .4)[0]), (s1 * w, y(.2, .7)[1], z(.28, .4)[1]))
                            for s0, s1 in ((-.33, -.18), (.18, .33))])
    ring = float(np.clip(turret_pos[2], lo[2] + .45 * l, hi[2] - .35 * l)) if turreted else lo[2] + .5 * l
    out['ammo'] = ('hull', [((-.25 * w, y(.1, .38)[0], ring - .1 * l), (.25 * w, y(.1, .38)[1], ring + .04 * l))])
    seat = np.array((.45, .65, .45))           # one crew member: 0.45 x 0.65 x 0.45 m
    def hull_seat(x, zc):
        c = np.array((x, lo[1] + .2 * h + seat[1] / 2, zc))
        return (tuple(c - seat / 2), tuple(c + seat / 2))
    front = hi[2] - .2 * l
    names = crew_meshes(metadata)
    places = {}
    places['crew_driver'] = ('hull', hull_seat(-.18 * w, front))
    if turreted:
        tlo, thi = turret.min(axis=0), turret.max(axis=0)
        def turret_seat(fx, fz):
            c = np.array((fx * (thi[0] if fx > 0 else -tlo[0]), -.1, fz * (thi[2] if fz > 0 else -tlo[2])))
            return (tuple(c - seat / 2), tuple(c + seat / 2))
        places['crew_gunner'] = places['crew_gunner_1'] = ('turret', turret_seat(-.4, .25))
        places['crew_commander'] = ('turret', turret_seat(-.4, -.45))
        places['crew_loader'] = places['crew_loader_1'] = ('turret', turret_seat(.4, -.05))
        places['crew_loader_2'] = ('hull', hull_seat(.18 * w, front))           # hull front right
        places['crew_gunner_2'] = ('turret', turret_seat(.4, -.5))
    else:   # casemate: fighting compartment behind the driver
        places['crew_gunner'] = places['crew_gunner_1'] = ('hull', hull_seat(-.18 * w, front - .2 * l))
        places['crew_commander'] = ('hull', hull_seat(-.18 * w, front - .38 * l))
        places['crew_loader'] = places['crew_loader_1'] = ('hull', hull_seat(.18 * w, front - .2 * l))
        places['crew_loader_2'] = ('hull', hull_seat(.18 * w, front - .38 * l))
        places['crew_gunner_2'] = ('hull', hull_seat(.18 * w, front))
    for name in names:
        anchor, box = places[name]
        out[name] = (anchor, [box])
    return out


def authored_document(game, definition):
    """The ``local_authored`` manifest (dict) for one exact vehicle configuration."""
    model = ArmorModel(Path(game), definition)
    metadata = load_module_metadata(Path(game), definition.nation, definition.name, definition.configuration)
    meshes = []
    for name, (anchor, boxes) in _layout(model, metadata).items():
        triangles = []
        for lo, hi in boxes:
            triangles += _box(_round(lo), _round(hi))
        meshes.append(dict(name=name, anchor=anchor, triangles=triangles))
    configuration = GeometryConfiguration.from_definition(definition)
    provenance = dict(author='Solbreaker stage 0 environment', tool='solbreaker.rl.module_volumes',
                      tool_version=VERSION, authored_at=AUTHORED_AT, approximation_notice=NOTICE)
    geometry = InternalGeometry(configuration, LOCAL_AUTHORED, AuthoredProvenance(**provenance),
                                tuple(definition.aiming.turret_position), tuple(definition.aiming.gun_position),
                                tuple(InternalMesh(**m) for m in meshes))
    return dict(schema=1, coordinate_system=COORDINATE_SYSTEM, source_classification=LOCAL_AUTHORED,
                vertex_frame=AUTHORED_VERTEX_FRAME, configuration=vars(configuration), provenance=provenance,
                turret_position=list(definition.aiming.turret_position),
                gun_position=list(definition.aiming.gun_position), meshes=meshes,
                geometry_sha256=geometry.geometry_digest())


class AuthoredVolumes:
    """Default source: approximate boxes, written once per configuration to a cache dir."""
    classification = LOCAL_AUTHORED

    def __init__(self, cache=DEFAULT_CACHE):
        self.cache = Path(cache)
        self._models = {}

    def model(self, game, definition):
        configuration = GeometryConfiguration.from_definition(definition)
        model = self._models.get(configuration)
        if model is None:
            path = self.cache / f'{configuration.nation}-{configuration.vehicle}-{configuration.turret}-{configuration.gun}-v{VERSION}.json'
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(authored_document(game, definition)))
                tmp.replace(path)
            model = load_internal_geometry(path, definition,
                                           expected_source_classification=LOCAL_AUTHORED).prepare_volume()
            self._models[configuration] = model
        return model


class ManifestVolumes:
    """Externally prepared manifests via the server's loader (e.g. viewer data).

    ``records`` is the server's ``experimental_internal_modules`` list:
    ``[{'path': ..., 'source_classification': 'transferred_viewer' | 'local_authored'}]``.
    Vehicles without a manifest fall back to ``fallback`` (``None``: no modules).
    """

    def __init__(self, game, records, *, lab='.', fallback=None):
        self.models = load_experimental_models(game, lab, records)
        self.fallback = fallback

    def model(self, game, definition):
        model = self.models.get(GeometryConfiguration.from_definition(definition))
        if model is None and self.fallback is not None:
            return self.fallback.model(game, definition)
        return model


def configure_scene(scene, game, source):
    """Attach geometry and real XML module/crew specs to a vehicle scene.

    Mirrors ``BaseEndpoint.configure_internal_modules`` (engine, ammo rack, fuel tank,
    crew bindings, fire policy). ``source=None`` leaves every field None (modules off).
    """
    from ..base import _crew_metadata
    from ..fire import FirePolicy
    from ..modules import ammo_rack_spec_from_metadata, engine_spec_from_metadata, fuel_tank_spec_from_metadata
    from ..bot_roster import BOT_SCENE_FIELDS
    for name in BOT_SCENE_FIELDS:
        setattr(scene, name, None)
    if source is None:
        return
    definition = scene.definition
    model = source.model(game, definition)
    if model is None:
        return
    if (model.geometry.turret_position != tuple(definition.aiming.turret_position)
            or model.geometry.gun_position != tuple(definition.aiming.gun_position)):
        raise ValueError('Internal module pivots do not match selected vehicle')
    metadata = load_module_metadata(Path(game), definition.nation, definition.name, definition.configuration)
    scene.internal_geometry = model
    scene.engine_spec = engine_spec_from_metadata(metadata)
    scene.ammo_rack_spec = ammo_rack_spec_from_metadata(metadata)
    scene.fuel_tank_spec = fuel_tank_spec_from_metadata(metadata)
    crew = _crew_metadata(model, metadata)
    scene.crew_specs, scene.crew_bindings = crew['crew_specs'], crew['crew_bindings']
    scene.fire_policy = FirePolicy(initial_hp_damage_per_second=scene.armor.health * FIRE_POLICY['hp_fraction_per_second'],
                                   initial_module_damage_per_second=FIRE_POLICY['module_damage_per_second'],
                                   duration=FIRE_POLICY['duration'])
    minimum = metadata.min_fire_starting_damage.value
    if minimum is None or minimum <= 0:
        raise ValueError('Missing engine ignition threshold metadata')
    scene.fire_min_damage = minimum
