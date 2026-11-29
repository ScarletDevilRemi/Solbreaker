"""Keyboard-first server and client management over a local terminal or SSH."""
from dataclasses import asdict
from pathlib import Path
import sys

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Footer, Header, Input, Label, RichLog, Static, TabbedContent, TabPane

from . import __version__
from .build_info import COMPATIBILITY
from .desktop_i18n import MACOS_GAME_HELP, translate
from .management import Manager, Settings, macos_client_status, read_log


class ExportPath(ModalScreen):
    CSS = '''
    ExportPath { align: center middle; background: $background 80%; }
    #export-dialog { width: 70; height: auto; padding: 2 3; background: #1b2b39; border: solid #627f94; }
    #export-dialog Input { margin: 1 0; }
    #export-dialog Horizontal { height: auto; }
    '''

    def compose(self):
        with VerticalScroll(id='export-dialog'):
            yield Label(self.app.tr('Новый файл подключения'))
            yield Input(str(Path.home()/'solbreaker-connection.json'), id='export-path')
            with Horizontal():
                yield Button(self.app.tr('Экспортировать'), id='confirm', variant='primary')
                yield Button(self.app.tr('Отмена'), id='cancel')

    def on_button_pressed(self, event):
        event.stop()
        value = self.query_one('#export-path', Input).value.strip()
        if event.button.id == 'cancel':
            self.dismiss(None)
        elif not value or Path(value).exists():
            self.notify(self.app.tr('Выбери новое имя файла'), severity='warning')
        else:
            self.dismiss(value)


class Terminal(App):
    TITLE = f'Solbreaker {__version__}'
    SUB_TITLE = COMPATIBILITY
    CSS = '''
    Screen { background: #14202b; color: #e9eef2; }
    Header { background: #0c1117; }
    Footer { background: #0c1117; }
    #status { height: 3; padding: 1 2; background: #1b2b39; color: #f1cb88; }
    TabbedContent { height: 1fr; }
    TabPane { padding: 1 2; }
    .help { color: #9cabb9; margin-bottom: 1; height: auto; }
    .section { margin-top: 1; text-style: bold; color: #e8b866; height: auto; }
    .buttons { height: auto; margin: 1 0; }
    Button { margin-right: 1; background: #253a4b; color: #e9eef2; border: tall #3b5264; }
    Button.-primary { background: #e8b866; color: #17212a; border: tall #e8b866; }
    Button:focus { border: tall #f2cb87; }
    Input { margin: 0 0 1 0; background: #0e1821; border: tall #3a4d5d; }
    Input:focus { border: tall #e8b866; }
    RichLog { background: #0b131a; border: solid #344a5b; height: 1fr; }
    #notice { height: 2; padding: 0 2; color: #aebdca; }
    '''

    def __init__(self, config, *, language=None):
        super().__init__()
        self.macos = sys.platform == 'darwin'
        if self.macos:
            self.sub_title = 'macOS 11.22 · Windows 11.21'
        self.config = Path(config)
        self.manager = Manager(Settings.load(config, language=language))
        self.bind('ctrl+q', 'quit', description=self.tr('Выход'))
        self.bind('f5', 'refresh_log', description=self.tr('Журнал сервера'))

    def tr(self, text):
        return translate(text, self.manager.settings.gui_language)

    def input_field(self, key, title):
        yield Label(self.tr(title))
        yield Input(str(getattr(self.manager.settings, key)), id='field-'+key)

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static('', id='status', markup=False)
        with TabbedContent():
            with TabPane(self.tr('Сервер'), id='server-tab'):
                with VerticalScroll():
                    yield Label(self.tr('Локальный сервер'), classes='section')
                    yield Label(self.tr('При выходе из TUI локальный сервер будет остановлен.\nОтдельно запущенные серверы управляются из их терминала.'), classes='help')
                    with Horizontal(classes='buttons'):
                        yield Button(self.tr('Запустить'), id='server', variant='primary')
                        yield Button(self.tr('Остановить'), id='stop')
                        yield Button(self.tr('Подготовить'), id='prepare-server')
                    if self.macos:
                        yield Label(self.tr('В разделе «Пути» выбери World of Tanks Blitz.app версии 11.22 или папку Windows-сборки 11.21.0.1235_7376187.'), classes='help')
                        yield Button(self.tr('Подготовить карты'), id='prepare-maps')
                        yield Static('', id='map-preparation', markup=False)
                    yield Label(self.tr('Обслуживание'), classes='section')
                    yield Label(self.tr('Резервное копирование выполняется с остановленным сервером.'), classes='help')
                    with Horizontal(classes='buttons'):
                        yield Button(self.tr('Резервная копия'), id='backup')
                        yield Button(self.tr('Экспорт подключения'), id='export')
            with TabPane(self.tr('Клиент'), id='client-tab'):
                yield Label(self.tr('Отдельный клиент Solbreaker'), classes='section')
                if self.macos:
                    yield Label(self.tr('Подготовь локальный сервер, затем копию World of Tanks Blitz 11.22. Используй только локальный аккаунт Solbreaker.') + '\n' + self.tr(MACOS_GAME_HELP), classes='help')
                elif sys.platform == 'win32':
                    yield Label(self.tr('Регистрация и настройки боя доступны в игре.'), classes='help')
                else:
                    yield Label(self.tr('Для Linux нужны установленный Steam и Proton.\nРегистрация и настройки боя доступны в игре.'), classes='help')
                with Horizontal(classes='buttons'):
                    yield Button(self.tr('Открыть ангар' if self.macos else 'Играть'), id='play', variant='primary')
                    if not self.macos:
                        yield Button(self.tr('Подготовить карты'), id='prepare-maps')
                    yield Button(self.tr('Подготовить клиент'), id='prepare-client')
                if not self.macos:
                    yield Static('', id='map-preparation', markup=False)
            with TabPane(self.tr('Пути'), id='paths-tab'):
                with VerticalScroll():
                    for key, title in (('game', 'Папка совместимой сборки'), ('state', 'Данные сервера'),
                                       ('client', 'Отдельный клиент'),
                                       ('backups', 'Резервные копии'),
                                       ('capture_route_policy', 'Модель маршрута к базе')):
                        yield from self.input_field(key, title)
                    if sys.platform.startswith('linux'):
                        yield from self.input_field('proton', 'Исполняемый файл Proton')
                        yield from self.input_field('steam', 'Папка Steam')
                    yield Checkbox(self.tr('Использовать готовые Rust-библиотеки'), self.manager.settings.reuse_native, id='reuse_native')
                    yield Button(self.tr('Сохранить'), id='save')
            with TabPane(self.tr('Сеть'), id='network-tab'):
                with VerticalScroll():
                    if not self.macos:
                        yield Label(self.tr('Адрес имеет приоритет над файлом подключения.'), classes='help')
                        yield from self.input_field('server_url', 'Адрес сервера для игры')
                        yield from self.input_field('connection', 'JSON-профиль подключения')
                    for key, title in (('host', 'Локальный IPv4'), ('http_port', 'HTTP-порт'),
                                       ('login_port', 'Login UDP-порт'), ('network', 'Сетевой TOML')):
                        yield from self.input_field(key, title)
                    with Horizontal(classes='buttons'):
                        if not self.macos:
                            yield Button(self.tr('Подключить клиент'), id='connect', variant='primary')
                        yield Button(self.tr('Применить TOML'), id='network')
            with TabPane(self.tr('Журнал'), id='log-tab'):
                yield RichLog(id='log', max_lines=2000, markup=False, wrap=True)
        yield Static(self.tr('Выбери действие'), id='notice', markup=False)
        yield Footer()

    def on_mount(self):
        self.set_interval(.25, self.poll)
        self.set_interval(1.5, self.refresh_status)
        self.refresh_status()

    def save_settings(self):
        values = asdict(self.manager.settings)
        for field in self.query(Input):
            values[field.id.removeprefix('field-')] = field.value.strip()
        values['reuse_native'] = self.query_one('#reuse_native', Checkbox).value
        if self.macos:
            values['play_mode'] = 'local'
        elif any(values[key] != getattr(self.manager.settings, key) for key in ('connection', 'server_url')):
            values['play_mode'] = 'auto'
        settings = Settings(**values)
        self.manager.update_settings(settings)
        settings.save(self.config)

    def on_button_pressed(self, event):
        action = event.button.id
        try:
            if action == 'stop':
                self.manager.stop_server()
            elif action == 'export':
                self.push_screen(ExportPath(), self.export_profile)
            else:
                self.save_settings()
                if action == 'save':
                    self.manager.notice = 'Настройки сохранены'
                else:
                    self.manager.run(action)
                    if action not in ('play', 'prepare-maps'):
                        self.query_one(TabbedContent).active = 'log-tab'
        except (OSError, ValueError) as error:
            self.notify(self.tr(str(error)), severity='error', timeout=8)
        self.poll()

    def export_profile(self, path):
        if path:
            try:
                self.save_settings()
                self.manager.run('export', output=path)
                self.query_one(TabbedContent).active = 'log-tab'
            except (OSError, ValueError) as error:
                self.notify(self.tr(str(error)), severity='error')

    def refresh_status(self):
        try:
            status_line = self.query_one('#status', Static)
            start = self.query_one('#server', Button)
            stop = self.query_one('#stop', Button)
            prepare_maps = self.query_one('#prepare-maps', Button)
        except NoMatches:
            # The timer can fire while a modal is open or during screen teardown.
            return
        status = self.manager.server_status()
        status_line.update('Solbreaker  /  '+self.tr(status))
        owned = self.manager.server is not None and self.manager.server.running
        start.disabled = owned or self.manager.busy or status not in ('Сервер остановлен', 'Ошибка запуска сервера')
        stop.disabled = not owned
        prepare_maps.display = self.manager.can_prepare_maps
        prepare_maps.disabled = self.manager.busy or status not in (
            'Сервер остановлен', 'Ошибка запуска сервера')
        if self.macos:
            settings = self.manager.settings
            can_prepare, prepared = macos_client_status(settings.game, settings.client, settings.local_profile_path)
            running = self.manager.client is not None and self.manager.client.poll() is None
            self.query_one('#prepare-client', Button).disabled = self.manager.busy or running or not can_prepare
            self.query_one('#play', Button).disabled = self.manager.busy or running or not prepared

    def poll(self):
        try:
            log = self.query_one('#log', RichLog)
            notice = self.query_one('#notice', Static)
            preparation = self.query_one('#map-preparation', Static)
        except NoMatches:
            self.manager.drain()
            return
        for line in self.manager.drain():
            log.write(Text(self.tr(line)))
        notice.update(self.tr(self.manager.notice))
        preparation.update(
            self.manager.map_preparation_status(self.tr) if self.manager.settings.local_connection else '')

    def action_refresh_log(self):
        try:
            self.query_one(TabbedContent).active = 'log-tab'
            self.query_one('#log', RichLog).write(Text(read_log(self.manager.settings.state)))
        except OSError as error:
            self.notify(self.tr(str(error)), severity='error')

    def action_quit(self):
        if self.manager.busy:
            self.notify(self.tr('Дождись завершения текущей операции'), severity='warning')
            return
        self.manager.stop_server()
        if self.manager.server is not None and self.manager.server.running:
            self.notify(self.tr('Сервер завершает работу. Нажми Ctrl+Q ещё раз после остановки'))
            return
        self.exit()

    def on_unmount(self):
        self.manager.stop_server()


def run(config, *, language=None):
    Terminal(config, language=language).run()
