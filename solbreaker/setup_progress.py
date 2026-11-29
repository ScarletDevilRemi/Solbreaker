"""Preparation stages shared by command-line output and the launcher."""
import json
import os


def cli_text(message):
    from .desktop_i18n import translate
    language = 'ru' if os.environ.get('SOLBREAKER_LANGUAGE') == 'ru' else 'en'
    return translate(str(message), language)


def report(message, **progress):
    print(json.dumps(dict(event='setup_progress', message=cli_text(message), **progress)), flush=True)


def report_copy(completed, total):
    report(f'Копируем ресурсы игры — {completed // (1 << 20)} из {total // (1 << 20)} МиБ',
           completed=completed, total=total)


def report_catalog_error(error):
    print(json.dumps(dict(event='vehicle_catalog_error', message=cli_text(error))), flush=True)
