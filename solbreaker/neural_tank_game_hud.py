"""Version two of the local Blitz actor's own HUD and visible minimap marker fields.

The native-room view approximates displayed quantities at coarse resolution.
Sniper shading is a separate image input. These fields cannot supply it.
"""
import math

from .consumables import ACTIVE, COOLDOWN, READY


OWNER_FIELDS = ('available', 'hp_fraction', 'ammo_present_reload_inactive', 'speed', 'hull_sin', 'hull_cos',
                'turret_sin', 'turret_cos', 'gun_pitch', 'selected_1', 'selected_2', 'selected_3',
                'ammo_1', 'ammo_2', 'ammo_3', 'consumable_1', 'consumable_2', 'consumable_3',
                'damaged_module', 'injured_crew')
MARKER_FIELDS = ('available', 'map_dx', 'map_dz', 'hp_fraction', 'hp_missing')


def _direction(angle):
    # 72 bins around the minimap. The actor never receives a precise joint encoder.
    angle = round(angle * 72 / math.tau) * math.tau / 72
    return math.sin(angle), math.cos(angle)


def owner_hud(hud, arena, tank, now):
    values = hud[28:48]
    # Reload indicator only. Burst, pump-clip and gun damage rules also govern a fire request.
    values[:9] = (1., round(tank.health / tank.max_health, 2), bool(tank.ammo > 0 and not tank.reload_at),
                  round(tank.speed * 3.6) / 100., *_direction(tank.pose.yaw), *_direction(tank.gun.yaw),
                  round(math.degrees(tank.gun.pitch)) / 90.)
    for i, shell_id in enumerate((tank.loadout_shells or ())[::2][:3]):
        values[9+i] = tank.shell_id == shell_id
        values[12+i] = min(tank.ammo_by_shell.get(shell_id, 0), 100) / 100.
    for i, item in enumerate(tank.consumables[:3]):
        if item is not None:
            values[15+i] = {READY: 1., ACTIVE: .5, COOLDOWN: -1.}[item.state_at(now).state]
    values[18] = bool(arena._has_damaged_modules(tank))
    values[19] = bool(arena.injured_crew(tank))


def marker_fields(fields, owner_x, owner_z, marker_x, marker_z, hp_fraction):
    fields[:5] = (1., round((marker_x-owner_x)/4.) / 128., round((marker_z-owner_z)/4.) / 128.,
                  hp_fraction if hp_fraction is not None else 0., hp_fraction is None)
