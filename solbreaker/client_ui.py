"""Small UI overrides for services that the local server does not implement.

Only the lab overlay is writable. The pinned game and the Steam installation
stay intact; generated game resources are never part of the repository.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from xml.etree import ElementTree

import yaml

from . import dvpl, client_branding, client_provisions, client_recon, client_bot_mode, client_battle_settings
from .client_practice_picker import STRINGS as PRACTICE_PICKER_STRINGS
from .consumables import GRAVITY_JUMP_SPEC
from .localization import login_error_labels
from .profile import BOT_QUEUE_TITLES, PROVING_GROUND_DESCRIPTION, PROVING_GROUND_TITLE


BASE_HEADER = "UI/Screens3/Lobby/Common/Headers/BaseHeader.yaml.dvpl"
BASE_LOBBY = "UI/Screens3/BaseLobby.yaml.dvpl"
BASE_LOBBY_ACTIONS = "UI/Screens3/BaseLobby.actions.dvpl"
STATS_ITEM = "UI/Screens3/Lobby/StatsInfoPanelItem.yaml.dvpl"
INVENTORY_PANEL = "UI/Screens3/Lobby/InventoryPanel/InventoryPanel.yaml.dvpl"
INVENTORY_ACTIONS = "UI/Screens3/Lobby/InventoryPanel/InventoryPanel.actions.dvpl"
HANGAR = "UI/Screens3/Lobby/Hangar/Hangar.yaml.dvpl"
HANGAR_ACTIONS = "UI/Screens3/Lobby/Hangar/Hangar.actions.dvpl"
BATTLE_BUTTON = "UI/Screens3/Lobby/Hangar/BattleButton.yaml.dvpl"
TANKS_PANEL = "UI/Screens3/Lobby/Hangar/TanksPanel/TanksPanel.yaml.dvpl"
OWNED_TANK_CELL = "UI/Screens3/Lobby/Hangar/TanksPanel/OwnedTankCell.yaml.dvpl"
INVENTORY = "UI/Screens3/Lobby/Inventory/Inventory.yaml.dvpl"
SIDEBAR = "UI/Screens3/Lobby/Common/Sidebar/SidebarHangarMenu.yaml.dvpl"
COMMUNITY_LIST = "UI/Screens3/Lobby/Hangar/Sidebar/CommunityPanel/CommunityList.yaml.dvpl"
COMMUNITY_ICON = "Gfx/Lobby/icons/solbreaker-github"
ACCOUNT_OPTIONS = "UI/Screens/Common/Settings/PrimaryTab/PrimaryOptionsPage.yaml.dvpl"
KEYBOARD_OPTIONS = "UI/Screens/Common/Settings/KeyboardMouseControlOptionsPage.yaml.dvpl"
GAME_TYPES = "UI/Screens/Lobby/Hangar/GameTypeScreen.yaml.dvpl"
GAME_TYPE_CARD = "UI/Screens/Lobby/Hangar/GameTypeSelector.yaml.dvpl"
BATTLE_LOADING = "UI/Screens/Battle/BattleLoadingScreen.yaml.dvpl"
BATTLE_LOADING_STYLES = "UI/Screens/Battle/Styles/BattleLoadingScreenStyles.yaml.dvpl"
BATTLE_LOADING_RESOURCES = (BATTLE_LOADING, BATTLE_LOADING_STYLES)
GRAVITY_ABILITIES = "XML/item_defs/vehicles/common/consumables/lunar.xml.dvpl"
AVATAR_RATING = "UI/Screens3/Lobby/Hangar/PlayerAvatarWithRating.yaml.dvpl"
CALIBRATION_POPUP = "UI/Screens3/Lobby/Hangar/CalibrationPopup.yaml.dvpl"
NOTIFICATION_7X7 = "UI/Screens3/Lobby/Hangar/Notification7x7Enabled.yaml.dvpl"
SKIP_7X7 = "UI/Screens3/Lobby/Hangar/SolbreakerSkip7x7.animation.dvpl"
LOGIN_ENTRY = 'UI/Screens3/PreLogin/Entry.yaml.dvpl'
SERVER_SELECTION = 'UI/Screens3/PreLogin/ServerSelection.yaml.dvpl'
SERVER_MAP_ELEMENT = 'UI/Screens3/PreLogin/ServerMapElement.yaml.dvpl'
SETTINGS_CASE_RESOURCES = (
    'UI/Screens/Common/Settings/Settings.yaml.dvpl',
    *(f'UI/Screens/Common/Settings/PersonalizedTab/{name}.yaml.dvpl' for name in (
        'ParentalcareContent', 'PersonalizedContent', 'PersonalizedContentCategory',
        'PersonalizedOptionsPage', 'PersonalizedWithdrawResetContent')),
)
HIDDEN_SECTIONS = ("crew_skills", "clans", "tournaments")
PROVING_GROUND_MAP_NAME = '#maps:solbreaker_proving_ground:06_rudniki_rd/solbreaker_proving_ground.sc2'
LOCAL_MAP_STRING_PREFIXES = ("#maps:user_map:", "#maps:solbreaker_proving_ground:")
UI_RESOURCES = (BASE_HEADER, BASE_LOBBY, BASE_LOBBY_ACTIONS, STATS_ITEM, INVENTORY_PANEL, INVENTORY_ACTIONS,
                HANGAR, HANGAR_ACTIONS, BATTLE_BUTTON, TANKS_PANEL, OWNED_TANK_CELL, INVENTORY,
                SIDEBAR, COMMUNITY_LIST, ACCOUNT_OPTIONS, KEYBOARD_OPTIONS, GAME_TYPES, GAME_TYPE_CARD,
                AVATAR_RATING, CALIBRATION_POPUP, NOTIFICATION_7X7, *SETTINGS_CASE_RESOURCES,
                LOGIN_ENTRY, SERVER_SELECTION, SERVER_MAP_ELEMENT, *BATTLE_LOADING_RESOURCES,
                client_battle_settings.FORM, client_battle_settings.ROOM,
                client_battle_settings.BATTLE_MENU, *client_recon.MARKER_OPACITY)
STRINGS_EN = "Strings/en.yaml.dvpl"
STRINGS_RU = "Strings/ru.yaml.dvpl"
SANDBOX_BINDINGS_VERSION = 46
COMMUNITY_STRINGS = {
    STRINGS_EN: {'#community:Viber/OpenPage/Notification': 'Open Solbreaker on GitHub?'},
    STRINGS_RU: {'#community:Viber/OpenPage/Notification': 'Открыть Solbreaker на GitHub?'},
}
SANDBOX_BINDING_STRINGS = {
    STRINGS_EN: {'Title': 'Solbreaker Sandbox', 'Fov': 'FIELD OF VIEW (FOV)',
                 'Abl2': 'ABILITY 2', 'Abl3': 'ABILITY 3',
                 'Boost': 'Toggle boost', 'Flight': 'Toggle flight',
                 'Missile': 'Toggle missile camera', 'Target': 'Place training target',
                 'Reload': 'Fast reload and cooldowns',
                 'God': 'Toggle God Mode', 'God0': 'God Mode off', 'God1': 'God Mode on',
                 'TsGear': 'Time Stop is unavailable while a consumable is active.',
                 'Picked': 'Target selected. Place it with Num 4.',
                 'NoTank': 'Choose another gun, turret or tank for this target.',
                 'Jump': 'Gravity Force thruster',
                 'Boost0': 'Boost off', 'Boost1': 'Boost on',
                 'Fly0': 'Flight off', 'Fly1': 'Flight on',
                 'Cam0': 'Missile camera off', 'Cam1': 'Missile camera armed',
                 'Load0': 'Fast reload and cooldowns off', 'Load1': 'Fast reload and cooldowns on (0.5 s)',
                 'Spawn': 'Target placed', 'TP': 'Teleport to aim point',
                 'Moved': 'Teleported', 'Heal': 'Restore full HP', 'Healed': 'HP restored',
                 'Next': 'Cycle training target tank', 'Fire': 'Toggle target return fire',
                 'Clear': 'Clear training targets', 'Remove': 'Remove target under reticle',
                 'Own': 'Target tank: your tank', 'T59': 'Target tank: Type 59',
                 'KV1': 'Target tank: KV-1', 'PzIV': 'Target tank: Pz. IV',
                 'Fire0': 'New targets hold fire', 'Fire1': 'New targets return fire',
                 'Clean': 'Training targets cleared', 'Full': 'No target slot is available for this tank'},
    STRINGS_RU: {'Title': 'Песочница Solbreaker', 'Fov': 'ПОЛЕ ЗРЕНИЯ (FOV)',
                 'Abl2': 'СПОСОБНОСТЬ 2', 'Abl3': 'СПОСОБНОСТЬ 3',
                 'Boost': 'Включить или выключить форсаж', 'Flight': 'Взлететь или сесть',
                 'Missile': 'Переключить камеру ПТУР', 'Target': 'Поставить мишень на Полигоне',
                 'Reload': 'Быстрая перезарядка и откат',
                 'God': 'Режим бога', 'God0': 'Режим бога выключен', 'God1': 'Режим бога включён',
                 'TsGear': 'Остановка времени недоступна, пока действует снаряжение.',
                 'Picked': 'Мишень выбрана. Чтобы поставить её, нажми Num 4.',
                 'NoTank': 'Выбери другое орудие, башню или танк для мишени.',
                 'Jump': 'Прыгнуть в «Гравитации»',
                 'Boost0': 'Форсаж выключен', 'Boost1': 'Форсаж включён',
                 'Fly0': 'Полёт выключен', 'Fly1': 'Полёт включён',
                 'Cam0': 'Камера ПТУР выключена', 'Cam1': 'Камера ПТУР включится при пуске',
                 'Load0': 'Быстрая перезарядка и откат выкл.', 'Load1': 'Быстрая перезарядка и откат вкл. (0,5 с)',
                 'Spawn': 'Мишень установлена', 'TP': 'Телепорт в точку прицеливания',
                 'Moved': 'Танк перемещён', 'Heal': 'Восстановить прочность',
                 'Healed': 'Прочность восстановлена',
                 'Next': 'Выбрать следующий танк-мишень', 'Fire': 'Переключить ответный огонь мишеней',
                 'Clear': 'Убрать мишени с Полигона', 'Remove': 'Убрать мишень под прицелом',
                 'Own': 'Мишень — твой танк', 'T59': 'Мишень — Type 59',
                 'KV1': 'Мишень — КВ-1', 'PzIV': 'Мишень — Pz. IV',
                 'Fire0': 'Новые мишени не стреляют', 'Fire1': 'Новые мишени отвечают огнём',
                 'Clean': 'Мишени убраны', 'Full': 'Нет свободного места для этого танка'},
}
for _index, _locale in enumerate((STRINGS_EN, STRINGS_RU)):
    SANDBOX_BINDING_STRINGS[_locale].update(
        (key, value[_index]) for key, value in PRACTICE_PICKER_STRINGS.items())
    from .client_battle_setup import STRINGS as SETUP_STRINGS
    SANDBOX_BINDING_STRINGS[_locale].update(
        ('Setup'+key, value[_index]) for key, value in SETUP_STRINGS.items())
LOCAL_TRAINING_MAP_STRINGS = {
    STRINGS_EN: {"#maps:lagoon:15_lagoon_ln/15_lagoon_ln.sc2": "Lagoon"},
    STRINGS_RU: {"#maps:lagoon:15_lagoon_ln/15_lagoon_ln.sc2": "Лагуна"},
}
# Both name keys are absent from the pinned client for these vehicles.
VEHICLE_NAMES = {
    "#china_vehicles:Ch42_M41D": "M41D",
    "#china_vehicles:Ch34_WZ-131G_FT_BP": "Panlong",
    "#china_vehicles:Type_58TUR": "Type 58 50-08",
    "#european_vehicles:S07_Strv74BP": "Turbo",
    "#european_vehicles:Cz08_T-25BP": "Spark",
    "#european_vehicles:Cz20_ShPTK_TVP_100": "ShPTK-TVP 100",
    "#france_vehicles:ARL_44BP": "Eraser BP44",
    "#france_vehicles:F69_AMX_13D": "AMX Defender",
    "#france_vehicles:F140_Sentinelle": "Sentinelle",
    "#germany_vehicles:Waffentrager_IV_CL": "Waffenträger Ritter",
    "#germany_vehicles:PzVI_AusfTUR": "Tiger Frontline",
    "#japan_vehicles:PzVI_GuP": "Tiger Kuromorimine SP",
    "#other_vehicles:Oth36_Indien_Panzer_S1": "Magnate",
    "#other_vehicles:Oth37_T26_E4_SuperPershing_S1": "Fixer",
    "#other_vehicles:Oth38_50TP_Tyszkiewicza_S1": "Regressor",
    "#other_vehicles:Oth51_FD_24": "TSL-7 Defender",
    "#other_vehicles:Oth53_Rammer": "Rammer",
    "#other_vehicles:Oth84_FVE_Defender": "FVE Defender",
    "#other_vehicles:Oth85_Ghoul": "Biter",
    "#uk_vehicles:GB94_Centurion_Mk5-1_RAAC": "Centurion Mk. 5/1 RAAC",
    "#uk_vehicles:GB86_Mark_I_Male": "Mark I Male",
    "#usa_vehicles:A130_Super_Hellcat": "Super Hellcat",
    "#usa_vehicles:M36_BP": "Enforcer",
    "#ussr_vehicles:R175_IS_2E": "IS-2 shielded",
    "#ussr_vehicles:T34_85TUR": "T-34-85 Breakthrough",
    "#ussr_vehicles:R81_IS8_CL": "IS-8 Taurus",
}
VEHICLE_NAMES_RU = {
    "#china_vehicles:Ch34_WZ-131G_FT_BP": "Паньлун",
    "#france_vehicles:ARL_44BP": "Стиратель BP44",
    "#other_vehicles:Oth53_Rammer": "Костолом",
    "#other_vehicles:Oth85_Ghoul": "Кусака",
    "#ussr_vehicles:R175_IS_2E": "ИС-2 экранированный",
    "#ussr_vehicles:T34_85TUR": "Т-34-85 Прорывной",
    "#ussr_vehicles:R81_IS8_CL": "ИС-8 Taurus",
}
VEHICLE_NAME_KEYS = {
    "#germany_vehicles:G125_Spz_57_Rh": "Rhm. Pzw.",
    "#usa_vehicles:A121_T26E3_short": "T26E3 Eagle 7",
}
LOCAL_PROVISION_STRINGS = {
    STRINGS_EN: {'#artefacts:desert_power/name': 'Desert Kit',
                 '#artefacts:desert_power/descr': 'Effects are not implemented yet.',
                 '#artefacts:safety_set/descr': 'Effects are not implemented yet.'},
    STRINGS_RU: {'#artefacts:desert_power/name': 'Пустынный комплект',
                 '#artefacts:desert_power/descr': 'Эффекты пока не реализованы.',
                 '#artefacts:safety_set/descr': 'Эффекты пока не реализованы.'},
}
UPRISING_PROVISION_STRINGS = {
    STRINGS_EN: {
        'provisions/fortuneMedium/Name': 'Fortune I',
        'provisions/fortuneMedium/Description': '50% chance to deal 25% more damage with a shot.',
        'provisions/fortuneStrong/Name': 'Fortune II',
        'provisions/fortuneStrong/Description': '75% chance to deal 25% more damage with a shot.',
    },
    STRINGS_RU: {
        'provisions/fortuneMedium/Name': 'Удача I',
        'provisions/fortuneMedium/Description': 'Шанс 50% нанести на 25% больше урона выстрелом.',
        'provisions/fortuneStrong/Name': 'Удача II',
        'provisions/fortuneStrong/Description': 'Шанс 75% нанести на 25% больше урона выстрелом.',
    },
}
LOCAL_MODE_STRINGS = {
    STRINGS_EN: {'Local PoC': 'Solbreaker',
                 'Local/BotsTitle': 'BATTLE WITH BOTS',
                 'Local/BotsDescription': 'Fight alongside allied bots against enemy bots.',
                 PROVING_GROUND_TITLE: 'PROVING GROUND',
                 PROVING_GROUND_MAP_NAME: 'Proving Ground',
                 PROVING_GROUND_DESCRIPTION: 'Explore the proving ground solo. To play together, select Proving Ground when creating a training room.',
                 'Local/TargetTitle': 'TRAINING GROUND',
                 'Local/TargetDescription': 'Drive freely and practice against stationary targets.'},
    STRINGS_RU: {'Local PoC': 'Solbreaker',
                 'Local/BotsTitle': 'БОЙ С БОТАМИ',
                 'Local/BotsDescription': 'Бой вместе с союзными ботами против команды противника.',
                 PROVING_GROUND_TITLE: 'ИСПЫТАТЕЛЬНЫЙ ПОЛИГОН',
                 PROVING_GROUND_MAP_NAME: 'Испытательный полигон',
                 PROVING_GROUND_DESCRIPTION: 'Свободные испытания на отдельной карте. Чтобы играть с друзьями, выбери «Испытательный полигон» при создании тренировочной комнаты.',
                 'Local/TargetTitle': 'ПОЛИГОН',
                 'Local/TargetDescription': 'Свободная езда и стрельба по неподвижным мишеням.'},
}
BOT_QUEUE_STRINGS = {
    relative: {
        title: f'{client_battle_settings.STRINGS[mode_locale][name_key].upper()} ({suffix})'
        for (mode, title), name_key in zip(
            BOT_QUEUE_TITLES.items(), client_battle_settings.MODE_KEYS, strict=True)
        for mode_locale in ('en' if mode == 'mad_games' else locale,)
    }
    for relative, locale, suffix in (
        (STRINGS_EN, 'en', 'Battles with bots'), (STRINGS_RU, 'ru', 'Бои с ботами'))
}
BATTLE_LOADING_MODES = {
    'regular': 'Encounter',
    'arcade': 'MadGames',
    'hellgames': 'Uprising',
    'bossmode': 'BigBoss',
    'gravitizing': 'Gravity',
}
BATTLE_LOADING_STRINGS = {
    relative: {
        'Local/BattleLoading/Elimination': elimination,
        **{
            f'Local/BattleLoading/{key}': client_battle_settings.STRINGS[
                'en' if key == 'MadGames' else locale][key].upper()
            for key in (*BATTLE_LOADING_MODES.values(), 'Supremacy')
        },
    }
    for relative, locale, elimination in (
        (STRINGS_EN, 'en', 'ELIMINATION'), (STRINGS_RU, 'ru', 'УНИЧТОЖЕНИЕ'))
}
# The native HUD shows the duration, including modifiers from installed equipment.
CONSUMABLE_STRINGS = {
    STRINGS_EN: {
        "consumables/fireControlSystem/Name": "Accelerated Aiming",
        "consumables/fireControlSystem/Description": "Reduces aiming time and shot dispersion by 30%.",
    },
    STRINGS_RU: {
        "consumables/fireControlSystem/Name": "Ускоренное наведение",
        "consumables/fireControlSystem/Description":
            "Уменьшает время сведения и разброс орудия на 30%.",
    },
}


def walk_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_dicts(child)


class _StringsLoader(getattr(yaml, "CBaseLoader", yaml.BaseLoader)):
    """Scalars stay verbatim text; a duplicate mapping key is an error."""

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            seen = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node, deep=deep)
                if not isinstance(key, str):
                    raise ValueError("Unsupported string table key")
                if key in seen:
                    raise ValueError(f"Duplicate string table key: {key}")
                seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _sandbox_binding_strings(relative):
    captions = {'Title', 'Flight', 'Missile', 'TP', 'Heal', 'God', 'Jump'}
    return {f'Local/Sb{key}': value.upper() if key in captions else value
            for key, value in SANDBOX_BINDING_STRINGS[relative].items()}


def _local_labels(relative):
    from .client_battle_setup import STRINGS as setup_strings

    locale, index = ('ru', 1) if relative == STRINGS_RU else ('en', 0)
    labels = {
        **LOCAL_MODE_STRINGS[relative],
        **login_error_labels(locale),
        **BOT_QUEUE_STRINGS[relative],
        **BATTLE_LOADING_STRINGS[relative],
        **_sandbox_binding_strings(relative),
        **{f'Local/BattleSettings/{key}': value
           for key, value in client_battle_settings.STRINGS[locale].items()},
        **{f'Local/SbSetup{key}': values[index] for key, values in setup_strings.items()},
        **COMMUNITY_STRINGS[relative],
    }
    labels['gameplaymode/Supremacy'] = labels['Local/BattleLoading/Supremacy']
    return labels


def _fallback_locale_patches(source, server_title):
    labels = _local_labels(STRINGS_EN)
    labels.update({'Local PoC': server_title, 'Solbreaker': server_title})
    dumper = getattr(yaml, 'CSafeDumper', yaml.SafeDumper)
    patches = {}
    for path in sorted((source/'Data/Strings').glob('*.yaml.dvpl')):
        relative = f'Strings/{path.name}'
        if relative in CONSUMABLE_STRINGS:
            continue
        strings = yaml.load(dvpl.read(path), Loader=_StringsLoader)
        if not isinstance(strings, dict):
            raise ValueError(f'Unsupported string table: {relative}')
        strings.update(labels)
        patches[relative] = dvpl.encode(yaml.dump(
            strings, Dumper=dumper, sort_keys=False, allow_unicode=True, width=1 << 30).encode())
    return patches


def _weather_map_strings(document, relative):
    from .map_catalog import WEATHER_MAPS

    suffixes = {'evening': 'Закат', 'fog': 'Туман'} if relative == STRINGS_RU else {
        'evening': 'Sunset', 'fog': 'Fog'}
    directories = {'rudniki': '06_rudniki_rd', 'amigosville': '05_amigosville_am',
                   'italy': '22_italy_it'}
    for key, (_, base, preset) in WEATHER_MAPS.items():
        directory = directories[base]
        name = document.get(f'#maps:{base}:{directory}/{directory}.sc2')
        if name:
            document[f'#maps:{key}:{directory}/{key}.sc2'] = f'{name} — {suffixes[preset]}'


def _sandbox_controls(document):
    page, = (node for node in document['Prototypes'] if node['name'] == 'KeyboardMouseControlOptionsPage')
    scroll, = (node for node in page['children'] if node['name'] == 'ScrollView')
    container, = (node for node in scroll['children'] if node['name'] == 'scrollContainerControl')
    controls = container['children']
    bindings, = (node for node in controls if node['name'] == 'KeyBindings')

    title = {'class': 'UIStaticText', 'name': 'SolbreakerSandboxControls', 'input': False,
             'size': [1024., 38.], 'classes': 'pane-bg', 'components': {
                 'Anchor': {'leftAnchorEnabled': True, 'leftAnchor': 5.,
                            'rightAnchorEnabled': True, 'rightAnchor': 5.},
                 'Background': {'leftRightStretchCap': 5.},
                 'StyleSheet': {'styles': '~res:/UI/Screens3/Background.style.yaml'},
                 'UITextComponent': {'text': 'Local/SbTitle', 'fontPath': '~res:/Fonts/WarHeliosCondCBold.ttf',
                                     'fontSize': 22., 'color': [1., 1., 1., 1.],
                                     'colorInheritType': 'COLOR_IGNORE_PARENT',
                                     'align': ['HCENTER', 'VCENTER']}}}
    fov = {
        'prototype': 'SettingsCommon/SliderWithCaption', 'name': 'SolbreakerFieldOfView',
        'components': {
            'Anchor': {'leftAnchorEnabled': True, 'leftAnchor': 5.,
                       'rightAnchorEnabled': True, 'rightAnchor': 5.},
            'LinearLayout': {'spacing': 15., 'dynamicSpacing': False},
        },
        'children': [
            {'path': 'ValueAndCaption', 'components': {'SizePolicy': {'horizontalPolicy': 'PercentOfParent'}}},
            {'path': 'ValueAndCaption/GroupCaption', 'components': {'UITextComponent': {'text': 'Local/SbFov'}}},
            {'path': 'ValueAndCaption/Value', 'components': {'UITextComponent': {'text': '54°'}}},
            {'path': 'Slider', 'minValue': 40., 'maxValue': 100., 'value': 54., 'children': [
                {'class': 'UIControl', 'name': 'SolbreakerFovValue', 'input': False, 'visible': False},
            ]},
        ],
    }
    controls[:] = [node for node in controls if node['name'] not in (title['name'], fov['name'])]
    controls.insert(2, fov)
    controls.insert(controls.index(bindings), title)


def _fill_vehicle_names(document, relative):
    names = VEHICLE_NAMES
    if relative == STRINGS_RU:
        names = {**names, **VEHICLE_NAMES_RU}
    keys = {f"{key}{suffix}": name for key, name in names.items() for suffix in ("", "_short")}
    keys.update(VEHICLE_NAME_KEYS)
    for key, name in keys.items():
        current = document.get(key, "").strip()
        if current in ("", key, key.removeprefix("#")):
            document[key] = name


def _fill_uprising_provisions(document, relative):
    for key, text in UPRISING_PROVISION_STRINGS[relative].items():
        if document.get(key, '').strip() in ('', key):
            document[key] = text


def patched_strings(source, relative, *, navigation_enabled=True):
    document = yaml.load(dvpl.read(source), Loader=_StringsLoader)
    if not isinstance(document, dict):
        raise ValueError("Unsupported string table")
    for key, text in CONSUMABLE_STRINGS[relative].items():
        if not isinstance(document.get(key), str):
            raise ValueError(f"Missing string table key: {key}")
        document[key] = text
    # The pinned training catalog exposes Lagoon without either locale label.
    for key, text in LOCAL_TRAINING_MAP_STRINGS.get(relative, {}).items():
        document.setdefault(key, text)
    _fill_vehicle_names(document, relative)
    document.update(LOCAL_PROVISION_STRINGS.get(relative, {}))
    _fill_uprising_provisions(document, relative)
    document.update(_local_labels(relative))
    _settings_parameter_case(document)
    _weather_map_strings(document, relative)
    locale = 'ru' if relative == STRINGS_RU else 'en'
    if navigation_enabled:
        document['#training_rooms:CreationScreen/Header'] = client_battle_settings.STRINGS[locale]['Settings']
    # Every scalar was loaded as text, so the dump quotes anything that would
    # otherwise resolve to another type; all other keys keep their values.
    return dvpl.encode(yaml.safe_dump(document, sort_keys=False, allow_unicode=True,
                                      width=1 << 30).encode())


_SETTINGS_SHARED_LABELS = frozenset((
    'Options', 'hangar menu settings', 'hangar menu logout', 'SETTINGS_BUTTON_LANGUAGE',
    'MARKER_SETTINGS_DESTROYED', 'Allies', 'Enemies', 'Apply', 'Cancel', 'Clear', 'Warning',
    '#battle_results:TeamPage/TeamAlly', '#battle_results:TeamPage/TeamEnemy',
    'Switch/HubridPanel/Lobby/Close',
))
_SETTINGS_SHARED_PREFIXES = (
    '#language:Selection/', '#common:DialogButton/', '#account:Completion/',
    '#account:Blocks/MobilePhone/', '#bonus_code:Dialog_Add/',
    'AccountDeletionCodeDialog/', 'AccountManagement/ClanLeaderWarningDialog',
    'DeletionConfirmationDialog/', 'DeletionPortalOnlyDialog/',
    'Persona/CredentialsConflict', 'Persona/UseExistingAccountError/',
)


def _settings_parameter_case(strings):
    for key, value in strings.items():
        if (not isinstance(key, str) or not isinstance(value, str)
                or any(marker in value for marker in ('{', '%', '<'))):
            continue
        setting = key.startswith('#settings:') and '/InBattleCommands/' not in key
        if not (setting or key in _SETTINGS_SHARED_LABELS or key.startswith(_SETTINGS_SHARED_PREFIXES)):
            continue
        if any(word in key.casefold() for word in ('description', 'tooltip', 'hint')):
            continue
        strings[key] = value.upper()


def _settings_label_bindings(document):
    for node in walk_dicts(document):
        for binding in node.get('bindings', []):
            if (isinstance(binding, list) and len(binding) >= 2
                    and binding[0] == 'UITextComponent.text'
                    and binding[1].startswith('capitalize(') and binding[1].endswith(')')):
                binding[1] = binding[1][11:-1]


def _battle_loading_labels(document):
    container, = (node for node in walk_dicts(document) if node.get('name') == 'battle-type-container')
    container['components']['LinearLayout']['skipInvisible'] = True
    chips = {chip['name']: chip for chip in container['children']}
    for mode_class in BATTLE_LOADING_MODES:
        name = f'solbreaker-loading-{mode_class}'
        chips[name] = {'prototype': 'battle-type', 'name': name}
        container['children'].append(chips[name])
    labels = {
        'battle-type-basic': 'Elimination',
        'battle-type-supremacy': 'Supremacy',
        **{f'solbreaker-loading-{mode_class}': key for mode_class, key in BATTLE_LOADING_MODES.items()},
    }
    for name, key in labels.items():
        chips[name]['children'] = [{
            'path': 'value',
            'components': {'UITextComponent': {'text': f'Local/BattleLoading/{key}'}},
        }]


def _battle_loading_styles(document):
    styles = document['StyleSheets']
    styles.extend([
        {'selectors': [f'#solbreaker-loading-{mode_class}' for mode_class in BATTLE_LOADING_MODES],
         'properties': {'visible': False}},
        {'selectors': [f'.{mode_class} * #solbreaker-loading-{mode_class}'
                       for mode_class in BATTLE_LOADING_MODES],
         'properties': {'visible': True}},
        {'selectors': [f'.{mode_class} * #battle-type-container #battle-type-basic'
                       for mode_class in BATTLE_LOADING_MODES],
         'properties': {'visible': False}},
        # Event names take precedence over round rules. In a regular
        # Supremacy replay, the Supremacy flag takes precedence over Encounter.
        {'selectors': [f'.{mode_class} * #battle-type-container #battle-type-supremacy'
                       for mode_class in BATTLE_LOADING_MODES if mode_class != 'regular']
                      + ['.supremacyMode * #battle-type-container #solbreaker-loading-regular'],
         'properties': {'visible': False}},
    ])


def patched_resource(source, relative, *, navigation_enabled=True):
    if relative in CONSUMABLE_STRINGS:
        return patched_strings(source, relative, navigation_enabled=navigation_enabled)
    if relative == GRAVITY_ABILITIES:
        root = ElementTree.fromstring(dvpl.read(source))
        jump = root.find('gravityJump')
        if jump is None or jump.findtext('id') != str(GRAVITY_JUMP_SPEC.ident):
            raise ValueError('Unsupported Lunar ability catalog')
        # Match the thruster offered in battle. Blitz has four vehicle classes.
        vehicle_filter = jump.find('vehicleFilter')
        vehicle_filter.clear()
        exclude = ElementTree.SubElement(vehicle_filter, 'exclude')
        vehicle = ElementTree.SubElement(exclude, 'vehicle')
        ElementTree.SubElement(vehicle, 'tags').text = 'heavyTank'
        jump.find('script/cooldown').text = f'{GRAVITY_JUMP_SPEC.cooldown:g}'
        return dvpl.encode(ElementTree.tostring(root, encoding='utf-8'))
    if relative not in UI_RESOURCES:
        raise ValueError(f"Unsupported UI resource: {relative}")
    if relative == BASE_LOBBY_ACTIONS:
        text = dvpl.read(source).decode('utf-8')
        return dvpl.encode((text + '''
action SolbreakerSettingsSaved(int arg1)
{
    Event("BACK_EVENT");
    Wait(0.2);
    Event("BACK_EVENT");
    Wait(0.2);
    if (arg1 == 3) { Event("BACK_EVENT"); }
    ChangeData(localSettingsSavedToast, true);
    Wait(3.0);
    ChangeData(localSettingsSavedToast, false);
}
''').encode('utf-8'))
    if relative == HANGAR_ACTIONS:
        text = dvpl.read(source).decode('utf-8')
        return dvpl.encode(client_bot_mode.patch_hangar_actions(text).encode('utf-8'))
    if relative == INVENTORY_ACTIONS:
        text = dvpl.read(source).decode('utf-8')
        before = 'Event("ON_INVENTORY_TAB_SELECT", arg1=selected);'
        if text.count(before) != 1:
            raise ValueError("Unsupported inventory selection action")
        # Hidden tabs must also be skipped by keyboard/controller selection.
        after = ('if (selected == InventoryTabType.CREW)\n'
                 '    {\n'
                 '        Event("ON_INVENTORY_TAB_SELECT", arg1=InventoryTabType.PROGRESS);\n'
                 '    }\n'
                 '    else\n'
                 '    {\n'
                 '        Event("ON_INVENTORY_TAB_SELECT", arg1=selected);\n'
                 '    }')
        return dvpl.encode(text.replace(before, after).encode('utf-8'))
    document = yaml.safe_load(dvpl.read(source))
    if relative == KEYBOARD_OPTIONS:
        _sandbox_controls(document)
    elif relative == BATTLE_LOADING:
        _battle_loading_labels(document)
    elif relative == BATTLE_LOADING_STYLES:
        _battle_loading_styles(document)
    elif relative == BASE_LOBBY:
        root, = [n for n in document['Prototypes'] if n.get('name') == 'BaseLobby']
        root['components']['UIDataLocalVarsComponent']['data'].append(
            ['bool', 'localSettingsSavedToast', 'false'])
        root['children'].append({
            'class': 'UIControl', 'name': 'LocalSettingsSavedToast', 'input': False,
            'size': [420., 56.],
            'components': {
                'Background': {'drawType': 'DRAW_FILL', 'color': [0., 0., 0., .85]},
                'UITextComponent': {'text': 'Local/BattleSettings/Saved',
                    'fontPath': '~res:/Fonts/WarHeliosCondCBold.ttf', 'fontSize': 22.,
                    'color': [1., 1., 1., 1.], 'align': ['HCENTER', 'VCENTER']},
                'Anchor': {'hCenterAnchorEnabled': True, 'topAnchorEnabled': True,
                           'topAnchor': 150.}},
            'bindings': [['visible', 'localSettingsSavedToast']]})
    elif relative == BATTLE_BUTTON:
        client_bot_mode.patch_battle_button(document)
    elif relative == TANKS_PANEL:
        client_bot_mode.patch_tanks_panel(document)
    elif relative == OWNED_TANK_CELL:
        client_bot_mode.patch_owned_cell(document)
    elif relative in client_recon.MARKER_OPACITY:
        if not isinstance(document, dict) or document.get('Header') != {'version': 161}:
            raise ValueError('Unsupported recon marker resource: ' + relative)
        client_recon.add_marker_opacity(document, relative)
    elif relative == ACCOUNT_OPTIONS:
        # Keep the native account/settings controls; remove only the branding
        # block. Its parent layout reclaims the unused vertical space.
        node = document["Prototypes"][0]
        if document.get("Header") != {"version": 161} or node.get("name") != "PrimaryOptionsPage":
            raise ValueError("Unsupported account options prototype")
        for name in ("Content", "ScrollArea", "scrollContainerControl"):
            matches = [child for child in node.get("children", []) if child.get("name") == name]
            if len(matches) != 1:
                raise ValueError(f"Unsupported account options child: {name}")
            node = matches[0]
        container = node
        left, = [child for child in container["children"] if child.get("name") == "Left"]
        player, = [child for child in left["children"] if child.get("name") == "PlayerData"]
        for parent, name in ((player, "CompleteAccount"), (left, "SocialNetwork"), (left, "AccountInfo")):
            matches = [child for child in parent.get("children", []) if child.get("name") == name]
            if len(matches) != 1:
                raise ValueError(f"Unsupported local account block: {name}")
            parent["children"].remove(matches[0])
        node, = [child for child in container["children"] if child.get("name") == "Right"]
        logos = [child for child in node.get("children", []) if child.get("name") == "Logo"]
        if len(logos) != 1 or {child.get("name") for child in logos[0].get("children", [])} != {"DefaultLogo", "NeteaseLogo"}:
            raise ValueError("Unsupported account branding block")
        node["children"].remove(logos[0])
    elif relative == BASE_HEADER:
        expression = "when not isTutorialActive and showShopButton -> shopButton, null"
        matches = [item for item in walk_dicts(document) if item.get("button") == expression]
        if len(matches) != 1:
            raise ValueError("Unsupported BaseHeader shop binding")
        matches[0]["button"] = "null"
    elif relative == STATS_ITEM:
        prototype = document["Prototypes"][0]
        if prototype["name"] != "StatsPanelItem":
            raise ValueError("Unsupported currency panel prototype")
        bindings = [item for item in prototype["bindings"] if item[0] == "input"]
        if len(bindings) != 1:
            raise ValueError("Unsupported currency input binding")
        bindings[0][1] = "false"
        for name in ("UIInputEventComponent", "UIVirtualActionEventComponent0",
                     "UIShortcutEventComponent", "Focus", "UILongTapComponent"):
            prototype["components"].pop(name, None)
        plus = [item for item in walk_dicts(document) if "isPlusTopPaneVisible" in item]
        if len(plus) != 2:
            raise ValueError("Unsupported currency plus bindings")
        for item in plus:
            item["isPlusTopPaneVisible"] = "false"
    elif relative in (HANGAR, INVENTORY):
        matches = [item for item in walk_dicts(document)
                   if item.get("crewFragmentVisible") == "lobby.crewFragmentVisible"]
        if len(matches) != 1:
            raise ValueError("Unsupported inventory crew visibility binding")
        matches[0]["crewFragmentVisible"] = "false"
        if relative == HANGAR:
            client_bot_mode.patch_hangar(document)
    elif relative == INVENTORY_PANEL:
        # Remove the actual switch-bar element, not just its icon. The shared
        # panel is used both in the hangar and inside equipment screens.
        parents = [item for item in walk_dicts(document)
                   if any(child.get("name") == "Crew" for child in item.get("children", []))]
        if len(parents) != 1:
            raise ValueError("Unsupported inventory crew tab")
        parent = parents[0]
        crew, = [child for child in parent["children"] if child.get("name") == "Crew"]
        if crew.get("prototype") != "Item/Item":
            raise ValueError("Unsupported crew tab prototype")
        parent["children"].remove(crew)
        # Prepared clients load their cosmetics from the pinned resources.
        # The live game's DLC status can remain false on a local server.
        root, = document['Prototypes']
        local_data = root['components']['UIDataLocalBindingsComponent']['data']
        camo_gate, = (row for row in local_data if row[1] == 'camoHasLock')
        camo_gate[2] = 'panel.camo.isUniqueInvisExist or isNull(tank)'
    elif relative == COMMUNITY_LIST:
        container, = (node for node in walk_dicts(document)
                      if node.get('name') == 'scrollContainerControl')
        children = container['children']
        slot, = (node for node in children if node.get('name') == 'Viber')
        footer, = (node for node in children if node.get('name') == 'WargamingNet')
        item = slot['components']['UIChildComponent0']
        if item['eventActions'] != [['COMMUNITY_SELECT', 'COMMUNITY_SELECT', '"VIBER"']]:
            raise ValueError('Unsupported community link dispatcher')
        item['args'].update(text='"GITHUB SOLBREAKER"', frame='0',
                            sprite=f'"~res:/{COMMUNITY_ICON}"')
        slot['position'] = [0., 708.]
        children.remove(slot)
        children.insert(children.index(footer) + 1, slot)
    elif relative == SIDEBAR:
        for name in ("Clans", "Tournaments"):
            matches = [item for item in walk_dicts(document) if item.get("name") == name]
            if len(matches) != 1:
                raise ValueError(f"Unsupported sidebar item: {name}")
            component = matches[0]["components"]["UIChildComponent0"]
            if component["args"]["switchId"] != f"int(eMenuType.{name})":
                raise ValueError(f"Unsupported sidebar switch: {name}")
            # Empty wrappers have zero height; no live button or focus target.
            component["condition"] = "false"
        rooms = [item for item in walk_dicts(document)
                 if item.get("name") == "TrainingRooms"]
        if len(rooms) != 1:
            raise ValueError("Unsupported training rooms sidebar item")
        component = rooms[0]["components"]["UIChildComponent0"]
        if component["args"]["switchId"] != "int(eMenuType.TrainingRooms)":
            raise ValueError("Unsupported training rooms sidebar switch")
        # Local training rooms are available without tutorial progression.
        component["condition"] = "true"
    elif relative == GAME_TYPE_CARD:
        root, = document['Prototypes']
        if root.get('name') != 'GameType':
            raise ValueError('Unsupported game type card')
        root.setdefault('bindings', []).append(['visible',
            'mode.gameMode == eGameMode.Regular or mode.gameMode == eGameMode.Rating or ('
            + client_bot_mode.CARD_PROVING_GROUND + ')'])
        client_bot_mode.patch_card(document)
    elif relative == GAME_TYPES:
        panes = [item for item in walk_dicts(document) if item.get('name') == 'Pane'
                 and 'UIRepeatComponent' in item.get('components', {})]
        if len(panes) != 1:
            raise ValueError('Unsupported game type picker')
        panes[0]['components']['LinearLayout']['skipInvisible'] = True
        panes[0]['components']['UIRepeatComponent']['args']['hasBadge'] = 'false'
        checkbox, = [x for x in walk_dicts(document) if x.get('name') == 'CheckboxesContainer']
        checkbox['bindings'] = [['visible', 'false']]
        descriptions, = [x for x in walk_dicts(document) if x.get('name') == 'DescriptionContainer']
        descriptions['bindings'] = [['visible', 'true']]
        if navigation_enabled:
            descriptions['components']['Anchor']['bottomAnchor'] = 110.
            document['ImportedPackages'].append('~res:/UI/Screens/Common/StyledButton.yaml')
            info, = [x for x in walk_dicts(document) if x.get('name') == 'ButtonInfo']
            info.clear()
            info.update({
                'prototype': 'StyledButton/StyledButton', 'name': 'ButtonInfo',
                'classes': 'button button-color-gray',
                'bindings': [['visible', f'({client_bot_mode.SELECTED_BOT_MODE}) or '
                                         f'({client_bot_mode.SELECTED_POLYGON_MODE})']],
                'components': {
                    'Anchor': {'hCenterAnchorEnabled': True, 'vCenterAnchorEnabled': True,
                               'vCenterAnchor': 264.},
                    'SizePolicy': {'horizontalPolicy': 'FixedSize', 'horizontalValue': 360.,
                                   'verticalPolicy': 'FixedSize', 'verticalValue': 56.},
                    'UIInputEventComponent': {'onTouchUpInside': 'INFO_PRESSED'}},
                'children': [{'path': 'Caption', 'bindings': [['UITextComponent.text',
                    f'when {client_bot_mode.SELECTED_POLYGON_MODE} -> '
                    'localize("Local/BattleSettings/PolygonSettings"), localize("Local/BattleSettings/Settings")']]}]})
        else:
            info, = [x for x in walk_dicts(document) if x.get('name') == 'ButtonInfo']
            info['visible'] = False
    elif relative == AVATAR_RATING:
        root, = document['Prototypes']
        values = root['components']['UIDataLocalBindingsComponent']['data']
        matches = [row for row in values if row[:2] == ['bool', 'isRatingVisible']]
        if len(matches) != 1:
            raise ValueError('Unsupported avatar rating binding')
        # Mode 7 is a local bot battle, not competitive ranking/calibration.
        matches[0][2] = 'false'
    elif relative == CALIBRATION_POPUP:
        root, = document['Controls']
        slave, = [x for x in root['children'] if x.get('name') == 'Slave']
        slave['visible'] = False
        slave['bindings'] = [['visible', 'false']]
    elif relative in (LOGIN_ENTRY, SERVER_SELECTION, SERVER_MAP_ELEMENT):
        expressions = {
            'preLoginData.lastLogin.region': 'localize(preLoginData.lastLogin.region)',
            'preLoginData.serverNameTransitionData.nameFirst': 'localize(preLoginData.serverNameTransitionData.nameFirst)',
            'preLoginData.serverNameTransitionData.nameSecond': 'localize(preLoginData.serverNameTransitionData.nameSecond)',
            'capitalize(descr.name)': 'capitalize(localize(descr.name))',
        }
        changed = 0
        for node in walk_dicts(document):
            for binding in node.get('bindings', []):
                if binding[0] == 'UITextComponent.text' and binding[1] in expressions:
                    binding[1] = expressions[binding[1]]
                    changed += 1
        expected = 2 if relative == SERVER_SELECTION else 1
        if changed != expected:
            raise ValueError('Unsupported server display name bindings')
    elif relative == NOTIFICATION_7X7:
        root, = document['Prototypes']
        if root.get('name') != '7x7Enabled' or 'CLOSE_NOTIFICATION' not in root['components']['UIDataParamsComponent']['events']:
            raise ValueError('Unsupported 7x7 notification')
        root['components']['UIAnimationComponent'] = {
            'animations': '_INIT,~res:/'+SKIP_7X7.removesuffix('.dvpl')}
        root['components']['UIOpacityComponent'] = {'opacity': 0.0}
    elif relative == client_battle_settings.FORM and navigation_enabled:
        client_battle_settings.patch_form(document)
    elif relative == client_battle_settings.ROOM and navigation_enabled:
        client_battle_settings.patch_room(document)
    elif relative == client_battle_settings.BATTLE_MENU:
        client_battle_settings.patch_boss_menu(document)
    elif relative in SETTINGS_CASE_RESOURCES:
        _settings_label_bindings(document)
    return dvpl.encode(yaml.safe_dump(document, sort_keys=False, allow_unicode=True).encode())


def local_directory(path, pinned_game):
    """Split one directory symlink into a writable directory of pinned links."""
    if not path.is_symlink():
        if not path.is_dir():
            raise ValueError(f"Missing lab resource directory: {path}")
        return
    source = path.resolve(strict=True)
    if not source.is_relative_to(pinned_game):
        raise ValueError(f"Resource directory is outside the pinned game: {path}")
    old_link = path.readlink()
    temporary = Path(tempfile.mkdtemp(prefix=".local-ui-", dir=path.parent))
    for item in source.iterdir():
        (temporary / item.name).symlink_to(item, target_is_directory=item.is_dir())
    path.unlink()
    try:
        os.rename(temporary, path)
    except OSError:
        path.symlink_to(old_link)
        raise


def community_icon_patches():
    assets = Path(__file__).with_name('assets')
    return {
        f'{COMMUNITY_ICON}{suffix}.packed.webp.dvpl':
        dvpl.encode((assets / f'solbreaker-github{suffix}.packed.webp').read_bytes())
        for suffix in ('', '@2x')
    }


def install_chat_filter(lab, manifest):
    """Disable word filtering in the prepared client while retaining domain rules."""
    if manifest.get('chat_filter_version') == 2:
        return manifest
    from .connection import atomic_write

    game = Path(manifest.get('source_game', manifest['game'])).resolve(strict=True)
    source = game/'Data/MessageFilters'
    patches = {}
    for original in sorted(source.glob('*_messenger_oldictionary.yaml.dvpl')):
        dictionary = yaml.safe_load(dvpl.read(original))
        if not isinstance(dictionary, dict) or not isinstance(dictionary.get('BadWords'), list):
            raise ValueError(f'Unexpected message dictionary: {original.name}')
        dictionary['BadWords'] = []
        if isinstance(dictionary.get('Spacious'), list):
            dictionary['Spacious'] = []
        patches[Path(original.name)] = dvpl.encode(yaml.safe_dump(
            dictionary, sort_keys=False, allow_unicode=True).encode())
    for original in sorted((source/'V2').glob('*.badwords.yaml.dvpl')):
        dictionary = yaml.safe_load(dvpl.read(original))
        if not isinstance(dictionary, dict) or not isinstance(dictionary.get('badwords'), list):
            raise ValueError(f'Unexpected message dictionary: {original.name}')
        dictionary['badwords'] = []
        patches[original.relative_to(source)] = dvpl.encode(yaml.safe_dump(
            dictionary, sort_keys=False, allow_unicode=True).encode())
    if not patches:
        return manifest
    data = lab/'client/Data'
    local_directory(data, game)
    target = data/'MessageFilters'
    local_directory(target, game)
    overrides = dict(manifest.get('ui_overrides', {}))
    for name, content in patches.items():
        if name.parent != Path('.'):
            local_directory(target/name.parent, game)
        atomic_write(target/name, content, replace_symlink=True)
        overrides[f'MessageFilters/{name.as_posix()}'] = hashlib.sha256(content).hexdigest()
    updated = dict(manifest, ui_overrides=overrides, chat_filter_version=2)
    atomic_write(lab/'manifest.json', (json.dumps(updated, indent=2)+'\n').encode())
    return updated


def install_ui_guards(lab):
    lab = lab.resolve(strict=True)
    manifest_path = lab / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    game = Path(manifest["game"]).resolve(strict=True)
    # Prepare every resource before changing the existing overlay.
    patches = {name: patched_resource(game / "Data" / name, name)
               for name in (*UI_RESOURCES, *CONSUMABLE_STRINGS)}
    patches.update(community_icon_patches())
    from .server_identity import server_name
    name = server_name(manifest)
    source_game = Path(manifest.get('source_game', game)).resolve(strict=True)
    patches.update(_fallback_locale_patches(source_game, name))
    for relative in CONSUMABLE_STRINGS:
        document = yaml.load(dvpl.decode(patches[relative]), Loader=_StringsLoader)
        document.update({'Local PoC': name, 'Solbreaker': name})
        patches[relative] = dvpl.encode(yaml.safe_dump(
            document, sort_keys=False, allow_unicode=True, width=1 << 30).encode())
    patches[SKIP_7X7] = dvpl.encode(b'animation CONFIRM_7X7\n{\n    Event("CLOSE_NOTIFICATION");\n}\n')
    from .recon_config import requested_enabled
    from .client_tls import base_hash
    navigation_enabled = (requested_enabled()
                          or base_hash(manifest.get('client_exe_sha256')) == client_recon.OUTPUT_SHA256)
    if GAME_TYPES in patches and not navigation_enabled:
        patches[GAME_TYPES] = patched_resource(game/'Data'/GAME_TYPES, GAME_TYPES,
                                               navigation_enabled=False)
    source = Path(manifest.get('source_game', game)).resolve(strict=True) / 'Data'
    provision_source = source / client_provisions.RESOURCE
    if provision_source.is_file():
        patches[client_provisions.RESOURCE] = client_provisions.patched_resource(provision_source)
    gravity_source = source / GRAVITY_ABILITIES
    if gravity_source.is_file():
        patches[GRAVITY_ABILITIES] = patched_resource(gravity_source, GRAVITY_ABILITIES)
    patches.update(client_branding.patches())
    patches.update(client_battle_settings.extra_resources())
    training_screen = source / client_battle_settings.TRAINING_SCREEN
    if training_screen.is_file():
        patches[client_battle_settings.SOLO_SCREEN] = client_battle_settings.standalone_screen(training_screen)
    # Custom-vehicle game views can expose client/Data/3d as their source.
    # Branding must always rebuild from the immutable pinned installation,
    # otherwise the second launch consumes its own already-patched scenes.
    branding_source = Path(manifest.get("source_game", game)).resolve(strict=True)
    patches.update(client_branding.scene_patches(branding_source))
    patches.update(client_branding.descriptor_patches(branding_source))
    # The map picker is driven by the profile's maps.yaml. Preserve its local
    # display name when rebuilding the pinned localization overlays at launch.
    for relative in (path for path in patches if path.startswith('Strings/')):
        target = lab / "client/Data" / relative
        if not target.is_file():
            continue
        current = yaml.load(dvpl.read(target), Loader=_StringsLoader)
        local_map_strings = {key: value for key, value in current.items()
                             if isinstance(key, str)
                             and key.startswith(LOCAL_MAP_STRING_PREFIXES)
                             and isinstance(value, str)}
        if not local_map_strings:
            continue
        document = yaml.load(dvpl.decode(patches[relative]), Loader=_StringsLoader)
        document.update(local_map_strings)
        patches[relative] = dvpl.encode(yaml.safe_dump(
            document, sort_keys=False, allow_unicode=True, width=1 << 30).encode())
    changed = False
    overrides = dict(manifest.get("ui_overrides", {}))
    # Materialize the root before walking children: a real child directory
    # reached through client/Data -> source/Data is not itself a symlink.
    # Without this split, replacing a child would write into the input tree.
    local_directory(lab / 'client/Data', game)
    for relative, content in patches.items():
        parent = lab / "client/Data"
        for component in Path(relative).parts[:-1]:
            parent /= component
            local_directory(parent, Path(manifest.get('source_game', game)))
        target = parent / Path(relative).name
        if target.is_symlink() or not target.is_file() or target.read_bytes() != content:
            temporary = target.with_name(target.name + ".local-new")
            temporary.write_bytes(content)
            os.replace(temporary, target)
            changed = True
        overrides[relative] = hashlib.sha256(content).hexdigest()
    if (changed or manifest.get("ui_overrides") != overrides
            or manifest.get('sandbox_bindings_version') != SANDBOX_BINDINGS_VERSION
            or manifest.get("hidden_ui_sections") != list(HIDDEN_SECTIONS)):
        manifest["ui_overrides"] = overrides
        manifest['sandbox_bindings_version'] = SANDBOX_BINDINGS_VERSION
        manifest["shop_ui_disabled"] = True
        manifest["hidden_ui_sections"] = list(HIDDEN_SECTIONS)
        temporary = manifest_path.with_suffix(".new")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary, manifest_path)
    return {"shop_ui_disabled": True, "hidden_sections": list(HIDDEN_SECTIONS),
            "changed": changed, "files": list(patches)}


def install_sandbox_bindings(lab, manifest):
    """Update sandbox controls, local labels and inventory in a prepared client."""
    if manifest.get('sandbox_bindings_version') == SANDBOX_BINDINGS_VERSION:
        return manifest
    from .connection import atomic_write

    data = lab/'client/Data'
    if not all((data/relative).is_file() for relative in (KEYBOARD_OPTIONS, *SANDBOX_BINDING_STRINGS)):
        return manifest
    source = Path(manifest.get('source_game', manifest['game'])).resolve(strict=True)
    overrides = dict(manifest.get('ui_overrides', {}))
    patches = {
        KEYBOARD_OPTIONS: patched_resource(data/KEYBOARD_OPTIONS, KEYBOARD_OPTIONS),
        INVENTORY_PANEL: patched_resource(source/'Data'/INVENTORY_PANEL, INVENTORY_PANEL),
        GAME_TYPE_CARD: patched_resource(source/'Data'/GAME_TYPE_CARD, GAME_TYPE_CARD),
    }
    for relative in (*SETTINGS_CASE_RESOURCES, *BATTLE_LOADING_RESOURCES, GRAVITY_ABILITIES, COMMUNITY_LIST):
        original = source/'Data'/relative
        if original.is_file():
            patches[relative] = patched_resource(original, relative)
    if COMMUNITY_LIST in patches:
        patches.update(community_icon_patches())
    from .server_identity import server_name
    patches.update(_fallback_locale_patches(source, server_name(manifest)))
    for relative in SANDBOX_BINDING_STRINGS:
        strings = yaml.load(dvpl.read(data/relative), Loader=_StringsLoader)
        strings.update(CONSUMABLE_STRINGS[relative])
        strings.update(_local_labels(relative))
        _fill_vehicle_names(strings, relative)
        _fill_uprising_provisions(strings, relative)
        _settings_parameter_case(strings)
        _weather_map_strings(strings, relative)
        patches[relative] = dvpl.encode(yaml.safe_dump(strings, sort_keys=False, allow_unicode=True,
                                                       width=1 << 30).encode())
    for relative, content in patches.items():
        parent = data
        for component in Path(relative).parts[:-1]:
            parent /= component
            local_directory(parent, source)
            if parent.resolve(strict=True) != parent:
                raise ValueError(f'Expected a private client UI directory: {parent}')
        target = data/relative
        if target.is_symlink() or not target.is_file() or target.read_bytes() != content:
            atomic_write(target, content, replace_symlink=True)
        overrides[relative] = hashlib.sha256(content).hexdigest()
    updated = dict(manifest, ui_overrides=overrides, sandbox_bindings_version=SANDBOX_BINDINGS_VERSION)
    atomic_write(lab/'manifest.json', (json.dumps(updated, indent=2)+'\n').encode())
    return updated


def install_training_maps(lab, manifest):
    from .connection import atomic_write
    from .map_catalog import MAP_CATALOG_RESOURCE, expose_training_maps

    data = lab/'client/Data'
    target = data/MAP_CATALOG_RESOURCE
    if not target.is_file():
        return
    document = yaml.safe_load(dvpl.read(target))
    if not expose_training_maps(document):
        return
    local_directory(data, Path(manifest.get('source_game', manifest['game'])))
    atomic_write(target, dvpl.encode(yaml.safe_dump(
        document, sort_keys=False, allow_unicode=True).encode()), replace_symlink=True)


def install_server_name(lab):
    """Update prepared locale overlays before launch, retaining their other labels."""
    from .connection import ensure_lab, atomic_write
    from .server_identity import server_name
    lab, manifest = ensure_lab(lab)
    name = server_name(manifest)
    if manifest.get('display_server_name') == name and manifest.get('login_error_labels_version') == 1:
        return
    patches = {}
    for relative in sorted(set(CONSUMABLE_STRINGS) | {
            path for path in manifest.get('ui_overrides', {})
            if Path(path).parent == Path('Strings') and path.endswith('.yaml.dvpl')}):
        target = lab/'client/Data'/relative
        document = yaml.load(dvpl.read(target), Loader=_StringsLoader)
        labels = {'Local PoC': name, 'Solbreaker': name,
                  **login_error_labels('ru' if relative == STRINGS_RU else 'en')}
        if all(document.get(key) == value for key, value in labels.items()):
            continue
        document.update(labels)
        patches[relative] = dvpl.encode(yaml.safe_dump(
            document, sort_keys=False, allow_unicode=True, width=1 << 30).encode())
    for relative, content in patches.items():
        parent = lab/'client/Data'
        local_directory(parent, Path(manifest['game']))
        for component in Path(relative).parts[:-1]:
            parent /= component
            local_directory(parent, Path(manifest.get('source_game', manifest['game'])))
        target = lab/'client/Data'/relative
        temporary = target.with_name(target.name+'.local-new')
        temporary.write_bytes(content)
        os.replace(temporary, target)
        manifest.setdefault('ui_overrides', {})[relative] = hashlib.sha256(content).hexdigest()
    manifest['display_server_name'] = name
    manifest['login_error_labels_version'] = 1
    atomic_write(lab/'manifest.json', (json.dumps(manifest, indent=2)+'\n').encode())
