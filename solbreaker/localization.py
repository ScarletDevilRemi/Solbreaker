"""Small additional server labels; the client already loads packaged strings."""
import yaml

MACOS_BATTLE_NOTICE = (
    'Бои для клиента macOS 11.22 пока недоступны. Используйте ангар или откройте реплей в лаунчере Solbreaker.',
    'Live battles are unavailable for macOS client 11.22. Use the garage or open a replay in the Solbreaker launcher.',
)
BATTLE_REFUSAL_LABEL = 'JOIN_FAILURE_WRONG_ARENA_STATE'

LOGIN_ERROR_LABELS = {
    '#wgn:APIErrors/invalid_grant': (
        'Неверная почта или пароль. Проверь данные аккаунта на этом сервере.',
        'Incorrect email or password. Check your account details for this server.',
    ),
    '#wgn:APIErrors/invalid_token': (
        'Сессия входа истекла. Войди в аккаунт заново.',
        'Your sign-in session has expired. Sign in again.',
    ),
    '#wgn:APIErrors/local_login_busy': (
        'Сервер занят проверкой входа. Повтори попытку через несколько секунд.',
        'The server is busy processing sign-ins. Try again in a few seconds.',
    ),
    '#wgn:APIErrors/local_token_capacity': (
        'На сервере слишком много активных сессий. Повтори попытку позже.',
        'The server has too many active sessions. Try again later.',
    ),
    '#wgn:APIErrors/local_server_stopping': (
        'Сервер останавливается. Дождись его запуска и войди снова.',
        'The server is shutting down. Wait for it to start and sign in again.',
    ),
}


def language_index(locale):
    return 0 if locale.lower().replace('_', '-').split('-')[0] == 'ru' else 1


def request_locale(fields, headers):
    """Choose a supported registration message language, defaulting to English."""
    for key in ('language', 'locale', 'lang'):
        values = fields.get(key, [])
        if len(values) == 1 and isinstance(values[0], str) and values[0]:
            return values[0]
    choices = []
    for entry in headers.get('accept-language', '').split(','):
        tag, _, weight = entry.strip().lower().partition(';')
        language = tag.split('-')[0]
        if language not in ('en', 'ru', '*'):
            continue
        try:
            quality = float(weight.strip().removeprefix('q=')) if weight else 1
        except ValueError:
            continue
        if 0 < quality <= 1:
            choices.append((quality, 'en' if language == '*' else language))
    return max(choices, key=lambda choice: choice[0])[1] if choices else 'en'


def login_error_labels(locale='en'):
    index = language_index(locale)
    return {key: texts[index] for key, texts in LOGIN_ERROR_LABELS.items()}


LABELS={
    'NEWS_NOTIFICATION_BATTLE_WIN':('Победа!','Victory!'),
    'NEWS_NOTIFICATION_BATTLE_DEFEAT':('Поражение','Defeat'),
    'NEWS_NOTIFICATION_BATTLE_DRAW':('Ничья','Draw'),
    '#battle_results:Reason_technical':('Техническое завершение боя','Battle ended by forfeit'),
    '#battle_results:Result/Victory':('Победа!','Victory!'),
    '#battle_results:Result/Defeat':('Поражение','Defeat'),
    '#battle_results:Result/Draw':('Ничья','Draw'),
    'battleType/EncounterBattle':('Встречный бой','Encounter battle'),
    'hangar/BattleButton':('В бой!','Battle!'),
    'hangar/RepairButton':('Ремонт','Repair'),
    'Local/TrainingTitle':('УЧЕБНЫЙ БОЙ','TRAINING BATTLE'),
    'Local/TrainingDescription':('Локальный учебный бой.','Local training battle.'),
    'ratingBattles/gameplayType/dominationTitle':('Встречный бой','Encounter battle'),
    'ratingBattles/gameplayType/supremacyTitle':('Превосходство','Supremacy'),
}


def additional_labels(locale='en', server_name='Solbreaker', *, battle_blocked=False):
    language = language_index(locale)
    labels = {k:v[language] for k,v in LABELS.items()}
    labels.update(login_error_labels(locale))
    if battle_blocked:
        labels[BATTLE_REFUSAL_LABEL] = MACOS_BATTLE_NOTICE[language]
    labels.update({'Local PoC': server_name, 'Solbreaker': server_name})
    return yaml.safe_dump(labels,allow_unicode=True).encode()
