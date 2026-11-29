"""Guided game setup and desktop management for Solbreaker."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime
import json
import os
import re
from pathlib import Path
import sys

from PySide6.QtCore import QLockFile, QRectF, QSize, QStandardPaths, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
    QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QRadioButton, QScrollArea, QSpinBox, QStackedWidget,
    QVBoxLayout, QWidget)

from . import __version__, benchmark_submission, discovery, updates
from .management import PROJECT, Manager, Settings, friendly_error, has_prepared_copy, log_tail, macos_client_status, read_log
from .build_info import COMPATIBILITY
from .connection import atomic_write
from .replay_inspector import ReplayError, load_replay
from .replay_viewer import ViewerError, build_viewer_html, resolve_map
from .desktop_i18n import MACOS_GAME_HELP, tr

ASSETS = Path(__file__).with_name('assets')


def application_icon():
    source = QPixmap(str(ASSETS/'solbreaker.png'))
    icon = QIcon()
    for size in (16, 20, 24, 32, 48, 64, 128, 256):
        canvas = QPixmap(size, size)
        canvas.fill(Qt.transparent)
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor('#211a2b'))
        painter.drawRoundedRect(QRectF(0, 0, size, size), size*.18, size*.18)
        painter.drawPixmap(0, 0, source.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        painter.end()
        icon.addPixmap(canvas)
    return icon


STYLE = '''
QWidget { background: #f8f7fb; color: #312c3c; font-size: 14px; }
QWidget#sidebar { background: #efedf5; }
QLabel { background: transparent; }
QLabel#mark { background: #28232f; border-radius: 9px; padding: 6px; }
QLabel#brand { font-size: 21px; font-weight: 700; }
QLabel#heading { font-size: 27px; font-weight: 700; }
QLabel#muted { color: #776d85; }
QLabel#subheading { font-size: 19px; font-weight: 600; }
QLabel#ready { color: #715593; font-weight: 600; }
QLabel#error { color: #a34d67; background: #fbecf2; padding: 12px; border-radius: 6px; }
QFrame#panel { background: #ffffff; border: 1px solid #e3deec; border-radius: 10px; }
QPushButton { background: #ffffff; border: 1px solid #d5cce2; padding: 11px 17px; border-radius: 6px; }
QPushButton:hover { background: #f0ebf7; border-color: #b29cc9; }
QPushButton:focus { border: 2px solid #9675b4; }
QPushButton:disabled { color: #a39aaa; background: #f1eef5; border-color: #e7e1ee; }
QPushButton#primary { background: #8364a4; color: #ffffff; border-color: #8364a4; font-weight: 600; }
QPushButton#primary:hover { background: #70518e; }
QPushButton#primary:disabled { background: #c8bbd7; border-color: #c8bbd7; }
QPushButton#nav, QPushButton#benchmarkNav { text-align: left; background: transparent; border: 0; padding: 13px 15px; color: #7c708c; }
QPushButton#benchmarkNav:hover { background: #f0ebf7; color: #54396f; }
QPushButton#benchmarkNav:focus { border: 1px solid #9675b4; padding: 12px 14px; }
QPushButton#benchmarkNav:disabled { background: transparent; color: #a39aaa; }
QLabel#updateTitle { font-size: 13px; font-weight: 600; }
QLabel#benchmarkMetrics { color: #776d85; font-size: 12px; }
QLabel#updateVersion { font-size: 12px; color: #776d85; }
QComboBox#updateChannel { padding: 7px 9px; }
QPushButton#updateAction { background: #e5dcee; color: #54396f; border-color: #d5cce2;
    padding: 8px 12px; font-weight: 600; }
QPushButton#updateAction:hover { background: #f0ebf7; border-color: #b29cc9; }
QPushButton#updateAction:focus { border-color: #9675b4; }
QPushButton#updateAction:disabled { color: #a39aaa; background: #f1eef5; border-color: #e7e1ee; }
QPushButton#nav:checked { background: #e5dcee; color: #54396f; font-weight: 600; }
QLineEdit, QSpinBox, QComboBox { background: #ffffff; border: 1px solid #d5cce2; border-radius: 5px; padding: 9px; selection-background-color: #dac8ee; }
QLineEdit:focus, QSpinBox:focus, QComboBox:focus { border-color: #9675b4; }
QRadioButton { padding: 8px 0; spacing: 10px; }
QRadioButton::indicator { width: 15px; height: 15px; border: 1px solid #b6a4c9; border-radius: 8px; background: #ffffff; }
QRadioButton::indicator:checked { background: #9675b4; border: 3px solid #eee6f7; }
QCheckBox { padding: 7px 0; }
QPlainTextEdit { background: #f1edf6; border: 1px solid #ddd3e7; border-radius: 6px; padding: 10px; }
QProgressBar { border: 0; background: #e6deef; height: 5px; border-radius: 2px; }
QProgressBar::chunk { background: #9675b4; }
QScrollArea { border: 0; }
QScrollBar:vertical { background: #f4eff8; width: 9px; }
QScrollBar::handle:vertical { background: #cbbbdc; min-height: 30px; border-radius: 4px; }
'''


DARK_PALETTE = {'#f8f7fb': '#0b0a0e',
 '#312c3c': '#f0ecf5',
 '#efedf5': '#08070b',
 '#28232f': '#08070b',
 '#776d85': '#aaa3b6',
 '#715593': '#d3b6f0',
 '#a34d67': '#e4a6ad',
 '#fbecf2': '#35212b',
 '#ffffff': '#131017',
 '#e3deec': '#302a39',
 '#d5cce2': '#393240',
 '#f0ebf7': '#211a2b',
 '#b29cc9': '#9c83bd',
 '#9675b4': '#ccb1ed',
 '#a39aaa': '#82788f',
 '#f1eef5': '#18151f',
 '#e7e1ee': '#2b2534',
 '#8364a4': '#cfb4ef',
 '#70518e': '#e2cdf7',
 '#c8bbd7': '#514359',
 '#7c708c': '#b0a8bc',
 '#e5dcee': '#251d32',
 '#54396f': '#e5d1fa',
 '#dac8ee': '#534265',
 '#b6a4c9': '#927fa7',
 '#eee6f7': '#30243d',
 '#f1edf6': '#0e0c12',
 '#ddd3e7': '#342a40',
 '#e6deef': '#2d233a',
 '#f4eff8': '#141019',
 '#cbbbdc': '#4a3b5b'}


def theme_style(name):
    if name == 'light':
        return STYLE
    style = re.sub(r'#[0-9a-fA-F]{6}', lambda match: DARK_PALETTE.get(match[0], match[0]), STYLE)
    return style + '\nQPushButton#primary { color: #1b1524; }\nQPushButton#primary:disabled { color: #a497b2; }'


def label(text, role=None):
    result = QLabel(text)
    result.setWordWrap(True)
    result.setTextFormat(Qt.PlainText)
    if role:
        result.setObjectName(role)
    return result


def button(text, callback, primary=False):
    result = QPushButton(text)
    if primary:
        result.setObjectName('primary')
    result.clicked.connect(callback)
    return result


def document(path):
    try:
        path = Path(path)
        if not path.is_file() or path.stat().st_size > 1 << 20:
            return {}
        result = json.loads(path.read_text())
        return result if isinstance(result, dict) else {}
    except (OSError, ValueError):
        return {}


def discovery_interfaces():
    return discovery.local_interfaces()


def prepared_client(settings):
    root = Path(settings.client).expanduser()
    return bool(document(root/'manifest.json')) and (root/'client/wotblitz.exe').is_file()


def prepared_server(settings):
    return (bool(document(settings.local_profile_path.with_name('manifest.json')))
            and bool(document(settings.local_profile_path).get('server_id')))


def remote_profile(settings):
    path = settings.connection.strip()
    try:
        if path and Path(path).expanduser().resolve() != settings.local_profile_path.resolve():
            return path
    except (OSError, RuntimeError):
        pass
    return ''


def server_choice_label(settings, local):
    """Compact, useful label for the connection picker on the home page."""
    if local:
        profile = document(settings.local_profile_path)
        name = profile.get('server_name') or settings.server_name
        return f'{tr("Этот компьютер")} — {name}'
    path = remote_profile(settings)
    profile = document(path) if path else {}
    advertise = profile.get('advertise') if isinstance(profile.get('advertise'), dict) else {}
    name = (profile.get('server_name') or advertise.get('login')
            or settings.server_url.strip() or (Path(path).stem if path else ''))
    return (f'{tr("Другой сервер")} — {name}' if name
            else tr('Подключить другой сервер…'))


def connection_matches(settings, local):
    lab = Path(settings.client).expanduser()
    if not local and settings.server_url.strip():
        from .management_tasks import connection_url_matches
        return connection_url_matches(lab, settings.server_url.strip())
    client = document(lab/'manifest.json')
    profile_path = settings.local_profile_path if local else Path(settings.connection).expanduser()
    from .network import load_network
    try:
        profile = document(profile_path)
        return (bool(profile.get('server_id')) and profile['server_id'] == client.get('server_id')
                and load_network(lab).document()['advertise'] == profile.get('advertise'))
    except (OSError, ValueError, KeyError):
        return False


class LauncherBanner(QFrame):
    def __init__(self, caption=COMPATIBILITY):
        super().__init__()
        self.cover = QPixmap(str(ASSETS/'launcher-cover.png'))
        self.caption = caption
        self.setMaximumHeight(190)
        self.setAccessibleName('Solbreaker — ' + caption)

    def sizeHint(self):
        return QSize(0, 190)

    def minimumSizeHint(self):
        return QSize(0, 76)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(self.rect()), 9, 9)
        painter.setClipPath(shape)
        painter.fillRect(self.rect(), QColor('#15111b'))
        if not self.cover.isNull():
            image = self.cover.scaled(self.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            painter.drawPixmap((self.width()-image.width())//2, (self.height()-image.height())//2, image)
        if self.height() >= 92:
            painter.setPen(QColor('#ddd6e8'))
            painter.drawText(self.rect().adjusted(24, 8, -24, -10),
                             Qt.AlignLeft | Qt.AlignBottom | Qt.TextWordWrap, self.caption)


class SetupWizard(QDialog):
    """Three concrete steps ending in a serial, observable preparation plan."""
    def __init__(self, window, local, *, reuse_client=False):
        super().__init__(window)
        self.window = window
        self.local = local
        self.first_step = 1 if reuse_client else 0
        self.fields = {}
        self.pending = []
        self.job = None
        self.depot_job = None
        self.depot_lock = None
        self.setup_settings = None
        self.failed = False
        self.complete = False
        title = ('Настройка своего сервера' if local else 'Подключение к серверу') if reuse_client else 'Настройка игры'
        self.setWindowTitle(tr(title)+' — Solbreaker')
        self.setWindowModality(Qt.ApplicationModal)
        self.resize(760, 650)
        self.setMinimumSize(680, 600)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(18)
        self.step_label = label('', 'muted')
        layout.addWidget(self.step_label)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        settings = window.manager.settings
        first = self.add_page()
        first.addWidget(label(tr('Откуда взять файлы игры?'), 'heading'))
        first.addWidget(label(tr('Укажи установленную копию совместимой сборки. Лаунчер создаст отдельный клиент Solbreaker.'), 'muted'))
        first.addWidget(button(tr('Скачать совместимую сборку'), self.download_depot))
        form = QFormLayout()
        client = document(Path(settings.client).expanduser()/'manifest.json') if reuse_client else {}
        self.path_field(form, 'game', tr('Папка игры'), client.get('game') or settings.game)
        self.path_field(form, 'client', tr('Куда установить Solbreaker'), settings.client)
        first.addLayout(form)
        first.addWidget(label(tr('Для новой копии выбери родительскую папку. Можно также указать уже подготовленный клиент.'), 'muted'))
        if sys.platform.startswith('linux'):
            first.addWidget(label(tr('Запуск игры в Linux'), 'subheading'))
            first.addWidget(label(tr('Proton запускает Windows-клиент в Linux. Он устанавливается вместе со Steam.'), 'muted'))
            linux = QFormLayout()
            self.path_field(linux, 'proton', tr('Файл Proton'), settings.proton, 'file')
            self.path_field(linux, 'steam', tr('Папка Steam'), settings.steam)
            first.addLayout(linux)
        first.addStretch()
        second = self.add_page()
        if local:
            second.addWidget(label(tr('Сервер на этом компьютере'), 'heading'))
            second.addWidget(label(tr('Лаунчер подготовит свой сервер. При нажатии «Играть» он будет запускаться автоматически.'), 'muted'))
            second.addWidget(label(tr('После входа выбери «Бой с ботами» в самой игре. Там же доступны настройки боя и регистрация аккаунта.')))
            second.addSpacing(15)
            second.addWidget(label(tr('Где хранятся данные'), 'subheading'))
            second.addWidget(label(settings.state, 'muted'))
            second.addWidget(label(tr('Другую папку и сетевые параметры можно выбрать в разделе «Параметры».'), 'muted'))
        else:
            second.addWidget(label(tr('К какому серверу подключиться?'), 'heading'))
            self.lan_scan = None
            self.lan_started = False
            self.lan_timer = QTimer(self)
            self.lan_timer.timeout.connect(self.show_discovered)
            row = QHBoxLayout()
            self.lan_results = QComboBox()
            self.lan_results.setAccessibleName(tr('Найденные серверы'))
            self.lan_results.setPlaceholderText(tr('Найденные серверы'))
            self.lan_results.setEnabled(False)
            self.lan_results.activated.connect(self.choose_discovered)
            row.addWidget(self.lan_results, 1)
            self.search_button = button(tr('Найти серверы'), self.search_discovery)
            row.addWidget(self.search_button)
            second.addLayout(row)
            self.lan_status = label('', 'muted')
            second.addWidget(self.lan_status)
            second.addWidget(label(tr('Можно также указать адрес или файл от владельца сервера.'), 'muted'))
            self.by_url = QRadioButton(tr('У меня есть адрес сервера'))
            self.by_file = QRadioButton(tr('У меня есть файл подключения'))
            saved_profile = remote_profile(settings)
            self.by_url.setChecked(bool(settings.server_url.strip()) or not saved_profile)
            self.by_file.setChecked(not self.by_url.isChecked())
            second.addWidget(self.by_url)
            self.url = QLineEdit(settings.server_url)
            self.url.setPlaceholderText('https://server.example.org')
            self.url.setAccessibleName(tr('Адрес игрового сервера'))
            second.addWidget(self.url)
            second.addWidget(self.by_file)
            profile = QFormLayout()
            self.path_field(profile, 'connection', tr('Файл подключения'), saved_profile, 'file')
            second.addLayout(profile)
            self.by_url.toggled.connect(self.toggle_connection)
            self.toggle_connection()
        second.addStretch()
        third = self.add_page()
        third.addWidget(label(tr(title if reuse_client else 'Подготовка к первому запуску'), 'heading'))
        self.plan = label(tr('Проверим файлы, подготовим клиент и сохраним подключение.'))
        third.addWidget(self.plan)
        self.activity = label('', 'ready')
        third.addWidget(self.activity)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        third.addWidget(self.progress)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumBlockCount(400)
        self.details.setFont(QFont('Monospace', 9))
        third.addWidget(self.details, 1)
        self.error_label = label('', 'error')
        self.error_label.setVisible(False)
        layout.addWidget(self.error_label)
        navigation = QHBoxLayout()
        self.back = button(tr('Назад'), self.previous)
        self.cancel = button(tr('Отмена'), self.reject)
        self.next = button(tr('Далее'), self.advance, True)
        navigation.addWidget(self.back)
        navigation.addStretch()
        navigation.addWidget(self.cancel)
        navigation.addWidget(self.next)
        layout.addLayout(navigation)
        self.show_step(self.first_step)

    def download_depot(self):
        from .desktop_depot import DepotDialog
        steam = self.fields['steam'].text() if 'steam' in self.fields else ''
        dialog = DepotDialog(self, steam, resume_file=self.window.config.parent/'depot-download.json')
        if dialog.exec() == QDialog.Accepted:
            self.fields['game'].setText(dialog.selected_game)
            self.fields['game'].setCursorPosition(0)
            self.fields['game'].setToolTip(dialog.selected_game)

    def add_page(self):
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(16)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        self.pages.addWidget(scroll)
        return column

    def path_field(self, form, key, title, value, kind='directory'):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        field = QLineEdit(value)
        field.setCursorPosition(0)
        field.setToolTip(value)
        field.setAccessibleName(title)
        self.fields[key] = field
        layout.addWidget(field, 1)
        layout.addWidget(button(tr('Выбрать'), lambda: self.choose(key, kind)))
        form.addRow(title, row)

    def choose(self, key, kind):
        current = self.fields[key].text()
        if kind == 'file':
            selected, _ = QFileDialog.getOpenFileName(self, tr('Выбрать файл'), current)
        else:
            selected = QFileDialog.getExistingDirectory(self, tr('Выбрать папку'), current)
            if selected and key == 'client' and not (Path(selected)/'manifest.json').is_file():
                selected = str(Path(selected)/'SolbreakerClient')
        if selected:
            self.fields[key].setText(selected)
            self.fields[key].setCursorPosition(0)
            self.fields[key].setToolTip(selected)
            if key == 'game' and 'proton' in self.fields and not self.fields['proton'].text():
                candidate = Path(selected).parent/'proton/proton'
                if candidate.is_file():
                    self.fields['proton'].setText(str(candidate))

    def toggle_connection(self):
        self.url.setEnabled(self.by_url.isChecked())
        self.fields['connection'].setEnabled(self.by_file.isChecked())

    def search_discovery(self):
        if self.lan_timer.isActive():
            return
        self.lan_started = True
        self.lan_results.clear()
        self.lan_results.setEnabled(False)
        self.search_button.setEnabled(False)
        self.lan_status.setText(tr('Ищем серверы в LAN и VPN…'))
        executor = ThreadPoolExecutor(max_workers=1)
        self.lan_scan = executor.submit(discovery.discover)
        executor.shutdown(wait=False)
        self.lan_timer.start(100)

    def show_discovered(self):
        if not self.lan_scan.done():
            return
        self.lan_timer.stop()
        self.search_button.setEnabled(True)
        try:
            results = self.lan_scan.result()
        except OSError:
            self.lan_status.setText(tr('Не удалось проверить локальную сеть.'))
            return
        for server in results:
            self.lan_results.addItem(f'{server.name} ({server.address})', server)
        self.lan_results.setEnabled(bool(results))
        self.lan_status.setText(tr('Выбери сервер из списка.' if results else
                                   'Серверы не найдены. Можно ввести адрес сервера или импортировать файл подключения.'))

    def choose_discovered(self, index):
        server = self.lan_results.itemData(index)
        if server is None:
            return
        from .connection import atomic_write

        directory = self.window.config.resolve().parent/'discovered-servers'
        path = directory/f'{server.server_id}.json'
        try:
            directory.mkdir(parents=True, exist_ok=True)
            atomic_write(path, server.profile)
        except (OSError, ValueError) as error:
            self.show_error(error)
            return
        self.by_file.setChecked(True)
        self.fields['connection'].setText(str(path))
        self.error_label.setVisible(False)

    def show_step(self, index):
        self.pages.setCurrentIndex(index)
        steps = ('Шаг 1 из 3 — файлы игры', 'Шаг 2 из 3 — сервер', 'Шаг 3 из 3 — подготовка')
        if self.first_step:
            steps = (None, 'Шаг 1 из 2 — сервер', 'Шаг 2 из 2 — настройка')
        self.step_label.setText(tr(steps[index]))
        self.back.setVisible(index > self.first_step)
        action = 'Подключить' if self.first_step and not self.local else 'Подготовить'
        self.next.setText(tr(action if index == 2 else 'Далее'))
        self.error_label.setVisible(False)
        if index == 1 and not self.local and not self.lan_started:
            self.search_discovery()

    def previous(self):
        self.show_step(max(self.first_step, self.pages.currentIndex()-1))

    def advance(self):
        self.error_label.setVisible(False)
        try:
            index = self.pages.currentIndex()
            if self.complete:
                self.accept()
                self.window.refresh_status()
                self.window.play()
                return
            if index == 0:
                game = Path(self.fields['game'].text()).expanduser()
                if (not has_prepared_copy(self.fields['client'].text())
                        and (not (game/'wotblitz.exe').is_file() or not (game/'Data').is_dir())):
                    raise ValueError(tr('Выбери папку игры, в которой находятся wotblitz.exe и Data.'))
                if not self.fields['client'].text().strip():
                    raise ValueError(tr('Укажи папку для отдельного клиента Solbreaker.'))
                if 'proton' in self.fields and not prepared_client(self.settings()):
                    if not Path(self.fields['proton'].text()).expanduser().is_file():
                        raise ValueError(tr('Выбери файл proton из установленного Steam Proton.'))
                    if not Path(self.fields['steam'].text()).expanduser().is_dir():
                        raise ValueError(tr('Укажи папку установленного Steam.'))
            elif index == 1 and not self.local:
                if self.by_url.isChecked() and not self.url.text().strip():
                    raise ValueError(tr('Введи адрес сервера.'))
                if self.by_file.isChecked() and not Path(self.fields['connection'].text()).expanduser().is_file():
                    raise ValueError(tr('Выбери файл подключения от владельца сервера.'))
            if index < 2:
                self.show_step(index+1)
                if index == 1:
                    if self.first_step:
                        plan = ('Подготовим свой сервер для установленного клиента.' if self.local
                                else 'Сохраним подключение для установленного клиента.')
                    else:
                        plan = ('Подготовим свой сервер и отдельный клиент.' if self.local
                                else 'Подготовим клиент для выбранного сервера. Локальный сервер для этого не требуется.')
                    self.plan.setText(tr(plan))
            else:
                self.prepare()
        except (OSError, ValueError) as error:
            self.show_error(error)

    def settings(self):
        values = asdict(self.window.manager.settings)
        for key, field in self.fields.items():
            values[key] = field.text().strip()
        values['play_mode'] = 'local' if self.local else 'remote'
        if not self.local:
            values['server_url'] = self.url.text().strip() if self.by_url.isChecked() else ''
        return Settings(**values)

    def prepare(self):
        settings = self.settings()
        client = document(Path(settings.client).expanduser()/'manifest.json')
        standalone = has_prepared_copy(settings.client)
        if (client and not standalone
                and Path(client.get('game', '')).resolve() != Path(settings.game).expanduser().resolve()):
            raise ValueError(tr('Этот клиент создан из другой папки игры. Выбери новую папку для клиента.'))
        installed = prepared_client(settings)
        if self.first_step and not installed:
            raise ValueError(tr('Сначала подготовь клиент Solbreaker.'))
        self.pending = []
        self.setup_settings = settings
        self.depot_job = None if standalone else self.prepare_depot(settings, installed)
        if self.depot_job is not None:
            _, resources = self.depot_job
            if Path(settings.game).expanduser().resolve() != resources:
                self.pending.append('stage-depot')
                self.setup_settings = replace(settings, game=str(resources))
        if 'stage-depot' not in self.pending:
            self.save_setup_settings()
        if self.local and not prepared_server(settings):
            self.pending.append('prepare-server')
        if not installed:
            self.pending.append('prepare-client')
        elif not connection_matches(settings, self.local):
            self.pending.append('connect')
        if self.depot_job is not None:
            self.pending.append('cleanup-depot')
        self.failed = False
        self.next.setEnabled(False)
        self.back.setEnabled(False)
        self.cancel.setEnabled(False)
        self.progress.setVisible(bool(self.pending))
        self.start_next()

    def prepare_depot(self, settings, installed):
        from .managed_depot import RECEIPT, location, read_record
        receipt = self.window.config.parent/RECEIPT
        record = read_record(receipt)
        if record is None:
            return None
        source = Path(record['source'])
        resources = location(record, Path(settings.client), windows=sys.platform == 'win32')
        game = Path(settings.game).expanduser().resolve()
        server_game = document(settings.local_profile_path.with_name('manifest.json')).get('game')
        if isinstance(server_game, str) and Path(server_game).expanduser().resolve() == source:
            return None
        if game == source:
            if installed:
                return None
        elif game != resources:
            return None
        lock = QLockFile(str(source.with_suffix('.lock')))
        lock.setStaleLockTime(0)
        if not lock.tryLock(0):
            raise ValueError(tr('Скачанный депот сейчас используется.'))
        self.depot_lock = lock
        return receipt, resources

    def save_setup_settings(self):
        self.window.manager.update_settings(self.setup_settings)
        self.setup_settings.save(self.window.config)
        self.window.sync_fields()

    def unlock_depot(self):
        if self.depot_lock is not None:
            self.depot_lock.unlock()
            self.depot_lock = None

    def start_next(self):
        if not self.pending:
            self.unlock_depot()
            self.complete = True
            self.activity.setText(tr('Всё готово. Можно начинать игру.'))
            self.progress.setVisible(False)
            self.next.setText(tr('Играть'))
            self.next.setEnabled(True)
            self.cancel.setText(tr('Готово'))
            self.cancel.setEnabled(True)
            self.window.refresh_status()
            return
        action = self.pending.pop(0)
        self.progress.setRange(0, 0)
        self.activity.setText({'stage-depot': tr('Подготавливаем общее хранилище ресурсов…'),
                               'cleanup-depot': tr('Удаляем временную папку загрузки…'),
                               'prepare-server': tr('Подготавливаем свой сервер…'),
                               'prepare-client': tr('Создаём отдельный клиент Solbreaker…'),
                               'connect': tr('Сохраняем подключение к серверу…')}[action])
        try:
            if action in ('stage-depot', 'cleanup-depot'):
                self.window.manager.run(action, depot=self.depot_job)
            else:
                self.window.manager.run(action)
            self.job = self.window.manager.job
        except (OSError, ValueError) as error:
            self.show_error(error)

    def update_job(self, lines):
        if lines:
            visible = []
            for line in lines:
                try:
                    event = json.loads(line)
                except ValueError:
                    event = None
                if isinstance(event, dict) and event.get('event') == 'setup_progress':
                    line = tr(str(event.get('message', '')))
                    self.activity.setText(line)
                    completed, total = event.get('completed'), event.get('total')
                    if type(completed) is int and type(total) is int and 0 <= completed <= total and total > 0:
                        self.progress.setRange(0, 1000)
                        self.progress.setValue(completed*1000//total)
                    else:
                        self.progress.setRange(0, 0)
                visible.append(line)
            self.details.appendPlainText('\n'.join(visible))
        if self.job is not None and self.job.returncode is not None:
            result = self.job.returncode
            action = self.job.action
            cause = self.job.resource_error or self.job.failure_notice
            self.job = None
            if result == 0 or action == 'cleanup-depot':
                try:
                    if action == 'stage-depot':
                        self.fields['game'].setText(self.setup_settings.game)
                        self.save_setup_settings()
                    self.start_next()
                    if result != 0:
                        self.activity.setText(tr('Игра готова. Папку загрузки пока не удалось удалить.'))
                except (OSError, ValueError) as error:
                    self.show_error(error)
            elif cause:
                self.show_error(cause)
            elif self.first_step and not self.local:
                self.show_error(tr('Не удалось настроить подключение. Причина указана в журнале выше.'))
            else:
                self.show_error(tr('Подготовка завершилась с ошибкой. Причина указана в подробностях выше. Можно исправить параметры и повторить.'))

    def show_error(self, error):
        self.failed = True
        self.unlock_depot()
        self.pending.clear()
        self.job = None
        self.error_label.setText(tr(friendly_error(error) or str(error)))
        self.error_label.setVisible(True)
        self.progress.setVisible(False)
        self.next.setEnabled(True)
        self.back.setEnabled(self.pages.currentIndex() > self.first_step)
        self.cancel.setEnabled(True)

    def reject(self):
        if self.job is None:
            super().reject()

    def closeEvent(self, event):
        if self.job is not None:
            event.ignore()
        else:
            super().closeEvent(event)


def write_replay_preview(path, roots, target):
    replay = load_replay(path)
    games = [root for root in roots if (root/'Data/maps.yaml.dvpl').is_file()]
    for game in games or (None,):
        context = resolve_map(replay, game_dir=game)
        if context.mode == 'terrain':
            break
    page = build_viewer_html(replay, context)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target, page.encode('utf-8'))
    return target


class BenchmarkDialog(QDialog):
    MULTIPLAYER_CHECK = 2

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle(tr('Бенчмарк сервера'))
        form = QFormLayout(self)
        self.multiplayer_button = button(tr('Проверить мультиплеер'), lambda: self.done(self.MULTIPLAYER_CHECK))
        self.multiplayer_button.setAutoDefault(False)
        form.addRow(self.multiplayer_button, label(tr('Проверка входа, очереди и тренировочного боя на сервере использует два временных аккаунта в отдельной базе.'), 'muted'))
        self.maps = QLineEdit('rudniki')
        self.maps.setPlaceholderText('rudniki')
        form.addRow(tr('Ключи карт через запятую'), self.maps)
        self.scenarios = self.combo(form, 'Сценарий', (
            ('solo,bots', 'Один игрок и боты'), ('solo', 'Один игрок'),
            ('bots', 'Боты'), ('players', 'Сетевые игроки')))
        self.arenas = self.spin(form, 'Одновременные арены', 1, 16, 1)
        self.tanks = self.combo(form, 'Танков на арену', (
            ('auto', 'Авто'), *((str(n), str(n)) for n in range(2, 15, 2))))
        self.seconds = self.spin(form, 'Замер, сек.', 5, 3600, 30)
        self.warmup = self.spin(form, 'Прогрев, сек.', 0, 120, 8)
        self.repeat = self.spin(form, 'Повторы', 1, 10, 1)
        self.engine = self.combo(form, 'Режим симуляции', (
            ('owner', 'Отдельный процесс на арену'), ('in-process', 'В процессе сервера')))
        self.inputs = self.combo(form, 'Подача команд', (
            ('burst', 'Пакетами'), ('spread', 'Равномерно')))
        self.vehicle = QLineEdit('usa/A116_XM551')
        form.addRow(tr('Идентификатор танка'), self.vehicle)
        self.seed = self.spin(form, 'Seed', 0, 2**31 - 1, 42)
        self.cold = QCheckBox(tr('Запуск без прогрева метаданных карт'))
        form.addRow(self.cold)
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(button(tr('Отмена'), self.reject))
        self.report_button = button(tr('Выбрать файл отчёта'), self.accept, True)
        actions.addWidget(self.report_button)
        form.addRow(actions)

    def combo(self, form, name, choices):
        field = QComboBox()
        for key, title in choices:
            field.addItem(tr(title), key)
        form.addRow(tr(name), field)
        return field

    def spin(self, form, name, minimum, maximum, default):
        field = QSpinBox()
        field.setRange(minimum, maximum)
        field.setValue(default)
        form.addRow(tr(name), field)
        return field

    def accept(self):
        maps = [key.strip() for key in self.maps.text().split(',')]
        vehicle = self.vehicle.text().strip()
        tanks, scenarios = self.tanks.currentData(), self.scenarios.currentData()
        if any(not re.fullmatch(r'[a-z0-9_]+', key) for key in maps):
            QMessageBox.warning(self, self.windowTitle(), tr('Укажи ключи карт, например rudniki.'))
            return
        if not re.fullmatch(r'[a-z0-9_]+/[A-Za-z0-9_-]+', vehicle):
            QMessageBox.warning(self, self.windowTitle(), tr('Укажи танк в формате нация/имя.'))
            return
        if 'solo' in scenarios.split(',') and tanks not in ('2', 'auto'):
            QMessageBox.warning(self, self.windowTitle(),
                                tr('Для сценария с одним игроком выбери 2 танка или «Авто».'))
            return
        self.options = dict(maps=','.join(maps), scenarios=scenarios, tanks=tanks,
            arenas=self.arenas.value(), seconds=self.seconds.value(), warmup=self.warmup.value(),
            repeat=self.repeat.value(), engine=self.engine.currentData(), vehicle=vehicle,
            seed=self.seed.value(), cold=self.cold.isChecked(), **{'input-pattern': self.inputs.currentData()})
        super().accept()


class Window(QMainWindow):
    update_progress = Signal(str, object, object, object)

    def __init__(self, config, *, macos=None, language=None):
        super().__init__()
        self.macos = sys.platform == 'darwin' if macos is None else macos
        self.config = Path(config)
        self.manager = Manager(Settings.load(config, language=language))
        self.update_kind = updates.package_kind(PROJECT)
        self.update_task = None
        self.benchmark_dialog = None
        self.benchmark_submit_task = None
        self.replay_view_task = None
        self.update_detail = ''
        self.update_progress.connect(self.show_update_progress, Qt.QueuedConnection)
        self.update_result = os.environ.pop('SOLBREAKER_UPDATE_RESULT', '')
        QApplication.instance().setStyleSheet(theme_style(self.manager.settings.gui_theme))
        self.build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(250)
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.refresh_status)
        self.status_timer.start(1500)
        self.refresh_status()
        self.poll()

    def build_ui(self):
        QApplication.instance().setProperty('solbreaker_language', self.manager.settings.gui_language)
        self.fields = {}
        self.wizard = None
        self.setWindowTitle('Solbreaker')
        icon = application_icon()
        QApplication.instance().setWindowIcon(icon)
        self.setWindowIcon(icon)
        self.resize(1120, 700)
        self.setMinimumSize(920, 640)
        root = QWidget()
        self.setCentralWidget(root)
        horizontal = QHBoxLayout(root)
        horizontal.setContentsMargins(0, 0, 0, 0)
        horizontal.setSpacing(0)
        sidebar = QWidget()
        sidebar.setObjectName('sidebar')
        sidebar.setMinimumWidth(200)
        navigation = QVBoxLayout(sidebar)
        navigation.setContentsMargins(20, 24, 20, 24)
        logo = QLabel()
        logo.setObjectName('mark')
        logo.setFixedSize(66, 66)
        logo.setAlignment(Qt.AlignCenter)
        logo.setPixmap(QPixmap(str(ASSETS/'solbreaker.png')).scaled(54, 54, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        navigation.addWidget(logo, 0, Qt.AlignHCenter)
        brand = label('Solbreaker', 'brand')
        brand.setWordWrap(False)
        brand.setAlignment(Qt.AlignCenter)
        navigation.addWidget(brand)
        caption = 'macOS 11.22 · Windows 11.21' if self.macos else COMPATIBILITY
        version = label(caption, 'muted')
        version.setAlignment(Qt.AlignCenter)
        navigation.addWidget(version)
        navigation.addSpacing(24)
        self.nav = []
        self.stack = QStackedWidget()
        first_page = tr('Игра')
        for index, name in enumerate((first_page, tr('Мой сервер'), tr('Параметры'), tr('Журнал'))):
            item = QPushButton(name)
            item.setObjectName('nav')
            item.setCheckable(True)
            item.setAutoExclusive(True)
            item.toggled.connect(lambda checked, page=index: self.select(page) if checked else None)
            navigation.addWidget(item)
            self.nav.append(item)
        navigation.addSpacing(8)
        self.benchmark_button = button(tr('Бенчмарк сервера'), self.start_benchmark)
        self.benchmark_button.setObjectName('benchmarkNav')
        navigation.addWidget(self.benchmark_button)
        navigation.addStretch()
        if self.update_kind:
            navigation.addWidget(self.update_panel())
        sidebar.setFixedWidth(max(200, sidebar.minimumSizeHint().width()))
        horizontal.addWidget(sidebar)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(28, 24, 28, 20)
        layout.setSpacing(12)
        self.heading = label('', 'heading')
        header = QHBoxLayout()
        header.addWidget(self.heading)
        header.addStretch()
        header.addWidget(label(tr('Тема'), 'muted'))
        self.theme_picker = QComboBox()
        self.theme_picker.addItems([tr('Светлая'), tr('Тёмная')])
        self.theme_picker.setAccessibleName(tr('Тема интерфейса'))
        self.theme_picker.setCurrentIndex(1 if self.manager.settings.gui_theme == 'dark' else 0)
        self.theme_picker.currentIndexChanged.connect(self.change_theme)
        header.addWidget(self.theme_picker)
        header.addWidget(label(tr('Язык'), 'muted'))
        self.language_picker = QComboBox()
        self.language_picker.addItem('Русский', 'ru')
        self.language_picker.addItem('English', 'en')
        self.language_picker.setAccessibleName(tr('Язык интерфейса'))
        self.language_picker.setCurrentIndex(1 if self.manager.settings.gui_language == 'en' else 0)
        self.language_picker.currentIndexChanged.connect(self.change_language)
        header.addWidget(self.language_picker)
        layout.addLayout(header)
        layout.addWidget(self.stack, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(5)
        layout.addWidget(self.progress)
        self.notice = label('', 'muted')
        layout.addWidget(self.notice)
        horizontal.addWidget(body, 1)
        if self.macos:
            self.macos_home(caption)
        else:
            self.home()
        self.server_page()
        self.settings_page()
        self.log_page()
        self.select(0)

    def update_panel(self):
        panel = QFrame()
        panel.setObjectName('panel')
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(11, 10, 11, 11)
        layout.setSpacing(7)

        header = QHBoxLayout()
        header.setSpacing(6)
        title = label(tr('Обновления'), 'updateTitle')
        title.setWordWrap(False)
        header.addWidget(title)
        header.addStretch()
        version = re.sub(r'(a|b|rc)(\d+)$',
                         lambda match: '-' + {'a': 'alpha', 'b': 'beta', 'rc': 'rc'}[match[1]]
                         + '.' + match[2], __version__)
        installed = label(version, 'updateVersion')
        installed.setWordWrap(False)
        header.addWidget(installed)
        layout.addLayout(header)

        self.update_channel = QComboBox()
        self.update_channel.setObjectName('updateChannel')
        self.update_channel.setAccessibleName(tr('Канал обновлений'))
        self.update_channel.setToolTip(tr('Канал обновлений'))
        self.update_channel.addItem(tr('Стабильный'), 'stable')
        self.update_channel.addItem(tr('Предварительный'), 'preview')
        self.update_channel.setCurrentIndex(self.update_channel.findData(
            updates.load_channel(self.config, __version__)))
        self.update_channel.currentIndexChanged.connect(self.change_update_channel)
        layout.addWidget(self.update_channel)
        self.update_button = button(tr('Обновить'), self.start_update)
        self.update_button.setObjectName('updateAction')
        layout.addWidget(self.update_button)
        return panel

    def change_language(self, index):
        previous = self.manager.settings
        if self.wizard is not None and self.wizard.isVisible():
            self.language_picker.blockSignals(True)
            self.language_picker.setCurrentIndex(1 if previous.gui_language == 'en' else 0)
            self.language_picker.blockSignals(False)
            return
        try:
            settings = replace(self.collect_settings(), gui_language='en' if index else 'ru')
            self.manager.update_settings(settings)
            settings.save(self.config)
        except (OSError, ValueError) as error:
            self.manager.settings = previous
            self.language_picker.blockSignals(True)
            self.language_picker.setCurrentIndex(1 if previous.gui_language == 'en' else 0)
            self.language_picker.blockSignals(False)
            self.error(error)
            return
        geometry = self.saveGeometry()
        size = self.size()
        page = self.stack.currentIndex()
        local = not self.macos and self.own.isChecked()
        log = self.log.toPlainText()
        old_root = self.takeCentralWidget()
        if self.benchmark_dialog is not None:
            self.benchmark_dialog.deleteLater()
            self.benchmark_dialog = None
        self.build_ui()
        self.sync_fields()
        self.restoreGeometry(geometry)
        if not self.isMaximized():
            self.resize(size)
        if not self.macos:
            self.own.setChecked(local)
        self.select(page)
        self.log.setPlainText(log)
        self.refresh_status()
        self.poll()
        old_root.deleteLater()

    def change_theme(self, index):
        try:
            settings = replace(self.manager.settings, gui_theme='dark' if index else 'light')
            self.manager.update_settings(settings)
            settings.save(self.config)
            QApplication.instance().setStyleSheet(theme_style(settings.gui_theme))
        except (OSError, ValueError) as error:
            self.error(error)

    def page(self):
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(16)
        scroll = QScrollArea()
        # Cocoa can feed a width change back into a wrapped page while resizing its scrollbar.
        if self.macos:
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        self.stack.addWidget(scroll)
        return column

    def select(self, index):
        self.stack.setCurrentIndex(index)
        self.heading.setText(self.nav[index].text())
        self.nav[index].setChecked(True)

    def macos_home(self, caption):
        column = self.page()
        column.addWidget(LauncherBanner(caption), 1)
        column.addWidget(label(tr('Локальная игра на macOS'), 'subheading'))
        column.addWidget(label(tr('Сервер читает ресурсы установленной игры World of Tanks Blitz 11.22 для macOS или Steam-сборки 11.21.0.1235_7376187 для Windows.'), 'muted'))
        paths = QFormLayout()
        self.path_field(paths, 'game', tr('Ресурсы игры'), 'resources')
        self.path_field(paths, 'client', tr('Отдельная копия игры'))
        column.addLayout(paths)
        actions = QHBoxLayout()
        self.prepare_host_button = button(tr('Подготовить сервер'), self.prepare_host)
        actions.addWidget(self.prepare_host_button)
        actions.addWidget(button(tr('Скачать совместимую сборку'), self.download_host_resources))
        actions.addStretch()
        column.addLayout(actions)
        self.host_status = label('', 'ready')
        column.addWidget(self.host_status)
        self.mac_client_status = label('', 'muted')
        column.addWidget(self.mac_client_status)
        self.play_button = button('', self.macos_game_action, True)
        column.addWidget(self.play_button)
        self.prepare_maps_button = button(tr('Подготовить карты'), lambda: self.execute('prepare-maps', play_mode='local'))
        column.addWidget(self.prepare_maps_button)
        self.map_preparation_status = label('', 'muted')
        column.addWidget(self.map_preparation_status)
        self.open_replay_button = button(tr('Открыть реплей…'), self.select_replay)
        self.replay_view_button = button(tr('Посмотреть траекторию…'), self.select_replay_view)
        replay_actions = QHBoxLayout()
        replay_actions.addWidget(self.open_replay_button)
        replay_actions.addWidget(self.replay_view_button)
        column.addLayout(replay_actions)

    def prepare_host(self):
        from .resource_source import resolve_resource_root
        if not has_prepared_copy(self.fields['client'].text()):
            if not self.fields['game'].text().strip():
                self.browse('game', 'app')
                if not self.fields['game'].text().strip():
                    return
            try:
                resolve_resource_root(Path(self.fields['game'].text().strip()).expanduser())
            except (OSError, ValueError) as error:
                self.error(error)
                return
        if self.execute('prepare-server', play_mode='local'):
            self.select(3)

    def macos_game_action(self):
        can_prepare, prepared = self.macos_game_status()
        if prepared:
            self.execute('play', play_mode='local')
        elif can_prepare and self.execute('prepare-client', play_mode='local'):
            self.select(3)

    def macos_game_status(self):
        profile = Path(self.fields['state'].text().strip()).expanduser()/'connection.json'
        return macos_client_status(self.fields['game'].text().strip(), self.fields['client'].text().strip(), profile)

    def download_host_resources(self):
        from .desktop_depot import DepotDialog
        dialog = DepotDialog(self, self.manager.settings.steam, resume_file=self.config.parent/'depot-download.json')
        if dialog.exec() == QDialog.Accepted:
            self.fields['game'].setText(dialog.selected_game)
            self.save()

    def home(self):
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addWidget(LauncherBanner(), 1)
        # Kept as the internal source of truth for existing launch flows; the
        # visible control is a compact server picker that also fits 920 px.
        self.own = QRadioButton(tr('На своём компьютере'), page)
        self.remote = QRadioButton(tr('На другом сервере'), page)
        self.own.setChecked(self.manager.settings.local_connection)
        self.remote.setChecked(not self.own.isChecked())
        self.own.hide()
        self.remote.hide()
        choice = QHBoxLayout()
        choice.addWidget(label(tr('Сервер игры'), 'muted'))
        self.server_choice = QComboBox()
        self.server_choice.setObjectName('serverChoice')
        self.server_choice.setAccessibleName(tr('Сервер игры'))
        self.server_choice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.server_choice.setMinimumContentsLength(24)
        self.server_choice.addItem(server_choice_label(self.manager.settings, True), 'local')
        self.server_choice.addItem(server_choice_label(self.manager.settings, False), 'remote')
        self.server_choice.setCurrentIndex(self.server_choice.findData(
            'local' if self.own.isChecked() else 'remote'))
        choice.addWidget(self.server_choice, 1)
        self.server_setup_button = button(tr('Настроить…'), self.configure_server)
        self.server_setup_button.setObjectName('serverSetup')
        choice.addWidget(self.server_setup_button)
        column.addLayout(choice)
        self.mode_help = label('', 'muted')
        column.addWidget(self.mode_help)
        self.checks = []
        for unused in range(3):
            row = QHBoxLayout()
            mark = label('○', 'ready')
            mark.setFixedWidth(22)
            text = label('')
            row.addWidget(mark)
            row.addWidget(text, 1)
            column.addLayout(row)
            self.checks.append((mark, text))
        column.addWidget(label(tr('Режим, карта и настройки ботов выбираются в игре.'), 'muted'))
        self.remember_login = QCheckBox(tr('Входить автоматически в последний аккаунт'))
        self.remember_login.setStyleSheet('padding: 0;')
        self.remember_login.setToolTip(tr('Использовать сохранённый аккаунт при следующем запуске игры.'))
        self.remember_login.setChecked(self.manager.settings.remember_login)
        self.remember_login.toggled.connect(self.change_login_preference)
        column.addWidget(self.remember_login)
        preparation = QHBoxLayout()
        self.prepare_maps_button = button(tr('Подготовить карты'), lambda: self.execute('prepare-maps'))
        self.prepare_maps_button.setToolTip(tr(
            'Запустить свой сервер и подготовить карты заранее. Можно начать игру в любой момент.'))
        self.map_preparation_status = label('', 'muted')
        preparation.addWidget(self.prepare_maps_button)
        preparation.addWidget(self.map_preparation_status, 1)
        column.addLayout(preparation)
        replay_actions = QHBoxLayout()
        self.open_replay_button = button(tr('Открыть реплей…'), self.select_replay)
        self.replay_view_button = button(tr('Посмотреть траекторию…'), self.select_replay_view)
        if self.replay_view_task is not None:
            self.replay_view_button.setText(tr('Готовим траекторию…'))
            self.replay_view_button.setEnabled(False)
        self.replay_folder_button = button(tr('Папка реплеев'), self.open_replay_folder)
        replay_actions.addWidget(self.open_replay_button)
        replay_actions.addWidget(self.replay_view_button)
        replay_actions.addWidget(self.replay_folder_button)
        replay_actions.addStretch()
        column.addLayout(replay_actions)
        column.addStretch()
        dock = QFrame()
        dock.setObjectName('panel')
        actions = QHBoxLayout(dock)
        actions.setContentsMargins(18, 16, 18, 16)
        actions.setSpacing(22)
        self.play_button = button('', self.primary_action, True)
        self.play_button.setMinimumSize(230, 58)
        self.play_button.setStyleSheet('font-size: 18px;')
        actions.addWidget(self.play_button)
        status = QVBoxLayout()
        status.setSpacing(6)
        self.readiness_title = label('', 'subheading')
        self.launch_help = label('', 'muted')
        status.addWidget(self.readiness_title)
        status.addWidget(self.launch_help)
        actions.addLayout(status, 1)
        column.addWidget(dock)
        self.stack.addWidget(page)
        self.own.toggled.connect(self.connection_radio_changed)
        self.remote.toggled.connect(self.connection_radio_changed)
        self.server_choice.currentIndexChanged.connect(self.change_server_choice)

    def connection_radio_changed(self, checked):
        if not checked:
            return
        self.server_choice.blockSignals(True)
        self.server_choice.setCurrentIndex(self.server_choice.findData(
            'local' if self.own.isChecked() else 'remote'))
        self.server_choice.blockSignals(False)
        self.refresh_status()

    def change_server_choice(self, index):
        local = self.server_choice.itemData(index) == 'local'
        self.own.setChecked(local)
        self.remote.setChecked(not local)
        try:
            settings = replace(self.manager.settings, play_mode='local' if local else 'remote')
            self.manager.update_settings(settings)
            settings.save(self.config)
        except (OSError, ValueError) as error:
            self.server_choice.blockSignals(True)
            self.server_choice.setCurrentIndex(self.server_choice.findData(
                'local' if self.manager.settings.local_connection else 'remote'))
            self.server_choice.blockSignals(False)
            self.error(error)
            return
        self.refresh_status()

    def refresh_server_choices(self):
        selected = 'local' if self.own.isChecked() else 'remote'
        self.server_choice.blockSignals(True)
        self.server_choice.setItemText(self.server_choice.findData('local'),
                                       server_choice_label(self.manager.settings, True))
        self.server_choice.setItemText(self.server_choice.findData('remote'),
                                       server_choice_label(self.manager.settings, False))
        self.server_choice.setCurrentIndex(self.server_choice.findData(selected))
        self.server_choice.blockSignals(False)

    def configure_server(self):
        self.start_wizard(reuse_client=prepared_client(self.manager.settings))

    def change_login_preference(self, checked):
        try:
            settings = replace(self.manager.settings, remember_login=checked)
            self.manager.update_settings(settings)
            settings.save(self.config)
        except (OSError, ValueError) as error:
            self.remember_login.blockSignals(True)
            self.remember_login.setChecked(self.manager.settings.remember_login)
            self.remember_login.blockSignals(False)
            self.error(error)

    def server_page(self):
        column = self.page()
        column.addWidget(label(tr('Нужен, когда играешь на своём компьютере или принимаешь других игроков.'), 'muted'))
        identity = QFormLayout()
        name = self.manager.settings.server_name
        manifest = Path(self.manager.settings.state)/'manifest.json'
        if manifest.is_file():
            from .server_identity import server_name
            name = server_name(json.loads(manifest.read_text()))
        self.fields['server_name'] = QLineEdit(name)
        self.fields['server_name'].setMaxLength(48)
        self.fields['server_name'].setAccessibleName(tr('Название сервера'))
        identity.addRow(tr('Название сервера'), self.fields['server_name'])
        column.addLayout(identity)
        column.addWidget(button(tr('Сохранить название'), lambda: self.execute('server-name')))
        column.addWidget(label(tr('Сначала подготовь сервер. Для смены названия останови его, сохрани имя и запусти снова. Игроки увидят его после переподключения.'), 'muted'))
        self.server_label = label('', 'subheading')
        column.addWidget(self.server_label)
        self.sandbox = QCheckBox(tr('Свободный бой во всех режимах'))
        self.sandbox.setToolTip(tr('Num 1 — форсаж, Num 2 — полёт, Num 3 — камера ПТУР. '
                                   'В полёте используй WASD, пробел для подъёма и Ctrl для снижения. '
                                   'В одиночном бою и владельцу комнаты доступен редактор мишеней.'))
        self.sandbox.setChecked(self.manager.settings.sandbox)
        column.addWidget(self.sandbox)
        policy_form = QFormLayout()
        self.bot_model_rows = []
        strategy = QComboBox()
        strategy.setAccessibleName(tr('Стратегия ботов'))
        for key, title in (('', 'Стандартная'), ('capture-support-pilot', 'Поддержка захвата'),
                           ('scoreboard-pilot', 'По счёту боя'), ('objective-pilot', 'Игра на цель'),
                           ('win-seeking-pilot', 'Игра на победу')):
            strategy.addItem(tr(title), key)
        selected = self.manager.settings.bot_match_strategy
        if strategy.findData(selected) < 0:
            strategy.addItem(selected, selected)
        strategy.setCurrentIndex(strategy.findData(selected))
        self.fields['bot_match_strategy'] = strategy
        self.bot_model_rows.append(strategy)
        policy_form.addRow(tr('Стратегия ботов'), strategy)
        for key, title in (('movement_policy', 'Модель движения ботов'), ('opening_policy', 'Модель начала боя'),
                           ('position_policy', 'Модель выбора позиции'),
                           ('capture_route_policy', 'Модель маршрута к базе')):
            self.path_field(policy_form, key, tr(title), 'file')
            self.fields[key].setPlaceholderText(tr('Пустое поле — стандартное поведение'))
            self.fields[key].setClearButtonEnabled(True)
            self.bot_model_rows.append(self.fields[key].parentWidget())
        column.addLayout(policy_form)
        if not self.macos:
            column.addWidget(label(tr('Кнопка «Играть» сама запускает свой сервер. Здесь можно управлять им вручную.'), 'muted'))
        row = QHBoxLayout()
        self.start_button = button(tr('Запустить сервер'), lambda: self.execute('server'), True)
        self.stop_button = button(tr('Остановить сервер'), self.stop_server)
        row.addWidget(self.start_button)
        row.addWidget(self.stop_button)
        row.addStretch()
        column.addLayout(row)
        self.share_lan_button = button(tr('Настроить доступ по LAN / VPN'), self.share_lan)
        column.addWidget(self.share_lan_button)
        column.addWidget(label(tr('Выбери сеть, затем запусти сервер. Друг увидит его в мастере подключения.'), 'muted'))
        column.addWidget(label(tr('Обслуживание'), 'subheading'))
        column.addWidget(label(tr('Резервная копия содержит аккаунты, прогресс и ключ сервера. Перед копированием останови сервер.'), 'muted'))
        tools = QHBoxLayout()
        tools.addWidget(button(tr('Создать резервную копию'), lambda: self.execute('backup')))
        tools.addWidget(button(tr('Подключение для друга'), self.export))
        tools.addStretch()
        column.addLayout(tools)
        column.addWidget(label(tr('Сервер, запущенный из этого окна, остановится при его закрытии.'), 'muted'))
        column.addStretch()

    def path_field(self, form, key, title, kind='directory'):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        field = QLineEdit(str(getattr(self.manager.settings, key)))
        field.setCursorPosition(0)
        field.setAccessibleName(title)
        self.fields[key] = field
        layout.addWidget(field, 1)
        if kind == 'resources':
            layout.addWidget(button(tr('Приложение…'), lambda: self.browse(key, 'app')))
            layout.addWidget(button(tr('Папка…'), lambda: self.browse(key, 'directory')))
        else:
            layout.addWidget(button(tr('Выбрать'), lambda: self.browse(key, kind)))
        form.addRow(title, row)

    def settings_page(self):
        column = self.page()
        column.addWidget(label(tr('Дополнительные параметры'), 'subheading'))
        if not self.macos:
            column.addWidget(label(tr('Для первого запуска достаточно мастера на главном экране. Здесь можно изменить пути, порты и сетевую конфигурацию.'), 'muted'))
            column.addWidget(button(tr('Открыть мастер установки'), self.start_wizard))
        if sys.platform == 'win32':
            column.addWidget(button(tr('Создать ярлык на рабочем столе'), self.create_windows_shortcut))
        if not self.macos:
            column.addWidget(button(tr('Восстановить текстуры T49 П'), self.restore_t49_textures))
        form = QFormLayout()
        form.setVerticalSpacing(12)
        if not self.macos:
            self.path_field(form, 'game', tr('Оригинальная игра'))
        if not self.macos:
            self.path_field(form, 'client', tr('Клиент Solbreaker'))
        self.path_field(form, 'state', tr('Данные сервера'))
        if not self.macos and sys.platform.startswith('linux'):
            self.path_field(form, 'proton', tr('Файл Proton'), 'file')
            self.path_field(form, 'steam', tr('Папка Steam'))
        self.path_field(form, 'backups', tr('Резервные копии'))
        self.path_field(form, 'network', tr('Сетевой TOML'), 'file')
        if not self.macos:
            lighting = QComboBox()
            for preset, title in (('original', 'Оригинал'), ('evening', 'Закат'), ('fog', 'Туман')):
                lighting.addItem(tr(title), preset)
            lighting.setCurrentIndex(lighting.findData(self.manager.settings.map_lighting))
            lighting.setToolTip(tr('Освещение при следующем запуске игры. Доступно на Рудниках, на Протоке и на Виноградниках.'))
            self.fields['map_lighting'] = lighting
            form.addRow(tr('Освещение карт'), lighting)
        self.fields['host'] = QLineEdit(self.manager.settings.host)
        form.addRow(tr('Локальный IPv4'), self.fields['host'])
        for key, title, maximum in (('http_port', tr('HTTP-порт'), 65535), ('login_port', tr('UDP-порт входа'), 65533)):
            spin = QSpinBox()
            spin.setRange(1024, maximum)
            spin.setValue(getattr(self.manager.settings, key))
            spin.setAccessibleName(title)
            self.fields[key] = spin
            form.addRow(title, spin)
        column.addLayout(form)
        self.reuse = QCheckBox(tr('Использовать уже собранные Rust-библиотеки'))
        self.reuse.setChecked(self.manager.settings.reuse_native)
        column.addWidget(self.reuse)
        actions = QHBoxLayout()
        actions.addWidget(button(tr('Сохранить параметры'), self.save, True))
        actions.addWidget(button(tr('Применить сетевой TOML'), lambda: self.execute('network')))
        actions.addStretch()
        column.addLayout(actions)
        column.addStretch()

    def log_page(self):
        column = self.page()
        column.addWidget(label(tr('Подробности подготовки и запуска'), 'muted'))
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setFont(QFont('Monospace', 10))
        column.addWidget(self.log, 1)
        actions = QHBoxLayout()
        actions.addWidget(button(tr('Прочитать журнал сервера'), self.load_log))
        self.benchmark_report_button = button(tr('Открыть отчёт бенчмарка'), self.open_benchmark_report)
        actions.addWidget(self.benchmark_report_button)
        self.benchmark_submit_button = button(tr('Отправить результат'), self.submit_benchmark)
        actions.addWidget(self.benchmark_submit_button)
        self.benchmark_stop_button = button(tr('Остановить'), self.stop_benchmark)
        actions.addWidget(self.benchmark_stop_button)
        self.benchmark_metrics = label('', 'benchmarkMetrics')
        self.benchmark_metrics.setToolTip(tr('ОЗУ и ЦП бенчмарка и процессов арен. ЦП 100% — одно логическое ядро.'))
        actions.addWidget(self.benchmark_metrics, 1)
        column.addLayout(actions)

    def browse(self, key, kind):
        current = self.fields[key].text()
        if kind == 'app':
            path, _ = QFileDialog.getOpenFileName(self, tr('Выбери приложение World of Tanks Blitz'), '/Applications',
                                                  tr('Приложения macOS (*.app)'))
        elif kind == 'file':
            path, _ = QFileDialog.getOpenFileName(self, tr('Выбрать файл'), current)
        else:
            path = QFileDialog.getExistingDirectory(self, tr('Выбрать папку'), current)
            if path and key in ('client', 'state') and not (Path(path)/'manifest.json').is_file():
                path = str(Path(path)/('SolbreakerClient' if key == 'client' else 'SolbreakerData'))
        if path:
            self.fields[key].setText(path)

    def collect_settings(self):
        values = asdict(self.manager.settings)
        for key, field in self.fields.items():
            if isinstance(field, QComboBox):
                values[key] = field.currentData()
            else:
                values[key] = field.value() if isinstance(field, QSpinBox) else field.text().strip()
        values['reuse_native'] = self.reuse.isChecked()
        values['sandbox'] = self.sandbox.isChecked()
        return Settings(**values)

    def create_windows_shortcut(self):
        from .windows_shortcut import create_shortcut

        try:
            create_shortcut()
        except OSError:
            self.error('Не удалось создать ярлык Solbreaker.')
        else:
            self.manager.notice = 'Ярлык Solbreaker создан на рабочем столе.'
        self.poll()

    def restore_t49_textures(self):
        from .client_t49_textures import restore

        if self.manager.busy:
            return
        client = self.fields['client'].text().strip()
        if not client or not (Path(client).expanduser()/'manifest.json').is_file():
            self.error('Сначала подготовь клиент Solbreaker.')
            return
        source = QFileDialog.getExistingDirectory(self, tr('Выбрать папку Steam depot от 15 июня 2022'))
        if not source:
            return
        try:
            restore(client, source)
        except (ValueError, OSError) as error:
            self.error(error)
        else:
            self.manager.notice = 'Текстуры T49 П восстановлены.'
        self.poll()

    def sync_fields(self):
        for key, field in self.fields.items():
            value = getattr(self.manager.settings, key)
            if isinstance(field, QSpinBox):
                field.setValue(value)
            elif isinstance(field, QComboBox):
                field.setCurrentIndex(field.findData(value))
            else:
                field.setText(value)
        self.reuse.setChecked(self.manager.settings.reuse_native)
        self.sandbox.setChecked(self.manager.settings.sandbox)

    def save(self, **changes):
        try:
            settings = replace(self.collect_settings(), **changes)
            self.manager.update_settings(settings)
            settings.save(self.config)
            self.manager.notice = tr('Параметры сохранены')
            self.refresh_status()
            return True
        except (OSError, ValueError) as error:
            self.error(error)
            return False

    def execute(self, action, **changes):
        if self.save(**changes):
            try:
                self.manager.run(action)
            except (OSError, ValueError) as error:
                self.error(error)
            else:
                self.poll()
                return True
        self.poll()
        return False

    def start_wizard(self, *, reuse_client=False):
        if self.manager.busy:
            self.error(tr('Дождись завершения текущей операции.'))
            return
        if self.save():
            self.wizard = SetupWizard(self, self.own.isChecked(), reuse_client=reuse_client)
            self.wizard.finished.connect(self.wizard_closed)
            self.language_picker.setEnabled(False)
            self.wizard.open()

    def wizard_closed(self):
        if self.wizard is not None:
            self.wizard.deleteLater()
            self.wizard = None
        self.refresh_server_choices()
        self.refresh_status()

    def primary_action(self):
        game, client, server = self.launch_requirements()
        if game and client and server:
            self.play()
        else:
            self.start_wizard(reuse_client=game and client)

    def play(self):
        self.execute('play', play_mode='local' if self.own.isChecked() else 'remote')

    def replay_directory(self):
        lab = Path(self.manager.settings.client).expanduser()
        if self.macos:
            from .macos_client import replay_directory
            try:
                return replay_directory(lab)
            except (OSError, ValueError):
                return Path.home()
        documents = document(lab/'manifest.json').get('documents') or lab/'documents'
        return Path(documents)/'DAVAProject/replays'

    def select_replay(self):
        directory = self.replay_directory()
        path, _ = QFileDialog.getOpenFileName(self, tr('Открыть реплей…'),
            str(directory if directory.is_dir() else Path.home()), tr('Реплеи Blitz (*.wotbreplay)'))
        if not path or not self.save(play_mode='local' if self.macos or self.own.isChecked() else 'remote'):
            return
        try:
            self.manager.run('play', replay=path)
        except (OSError, ValueError) as error:
            self.error(error)
        self.poll()

    def select_replay_view(self):
        if self.replay_view_task is not None:
            return
        directory = self.replay_directory()
        path, _ = QFileDialog.getOpenFileName(self, tr('Посмотреть траекторию…'),
            str(directory if directory.is_dir() else Path.home()), tr('Реплеи Blitz (*.wotbreplay)'))
        if not path:
            return
        settings = self.manager.settings
        client = Path(settings.client).expanduser()/'client' if settings.client else None
        game = Path(settings.game).expanduser() if settings.game else None
        if client is not None and self.macos:
            from .macos_client import APP
            client = Path(settings.client).expanduser() / APP / 'Contents/Resources'
        if game is not None and self.macos:
            from .resource_source import resolve_resource_root
            try:
                game = resolve_resource_root(game)
            except (OSError, ValueError):
                game = None
        roots = tuple(root for root in (client, game) if root is not None)
        target = self.config.expanduser().absolute().with_name('replay-preview.html')
        self.replay_view_button.setText(tr('Готовим траекторию…'))
        self.replay_view_button.setEnabled(False)
        executor = ThreadPoolExecutor(max_workers=1)
        self.replay_view_task = executor.submit(write_replay_preview, path, roots, target)
        executor.shutdown(wait=False)

    def finish_replay_view(self):
        task, self.replay_view_task = self.replay_view_task, None
        self.replay_view_button.setText(tr('Посмотреть траекторию…'))
        self.replay_view_button.setEnabled(True)
        try:
            target = task.result()
        except (OSError, ValueError, ReplayError, ViewerError) as error:
            self.error(tr('Не удалось построить траекторию. {detail}').format(detail=error))
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))):
            self.error(tr('Не удалось открыть просмотрщик реплеев.'))

    def open_replay_folder(self):
        directory = self.replay_directory()
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self.error(error)
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory))):
            self.error(tr('Папка реплеев недоступна.'))

    def share_lan(self):
        if not self.save():
            return
        adapters = discovery_interfaces()
        options = [f'{name} ({interface.ip})' for name, interface, _ in adapters]
        options.append(tr('Только на этом компьютере'))
        choice, accepted = QInputDialog.getItem(self, 'Solbreaker', tr('Через какую сеть открыть сервер?'),
                                                 options, 0, False)
        if accepted:
            choices = [(str(interface.ip), scope) for _, interface, scope in adapters]
            choices.append(('127.0.0.1', '127.0.0.0/8'))
            try:
                self.manager.run('lan', interface=choices[options.index(choice)])
            except (OSError, ValueError) as error:
                self.error(error)
            self.poll()

    def stop_server(self):
        self.manager.stop_server()
        self.poll()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, tr('Сохранить подключение для друга'), 'solbreaker-connection.json',
                                             tr('Файл подключения (*.json)'), options=QFileDialog.DontConfirmOverwrite)
        if path:
            if Path(path).exists():
                self.error(tr('Выбери новое имя файла подключения.'))
                return
            try:
                self.manager.update_settings(self.collect_settings())
                self.manager.run('export', output=path)
            except (OSError, ValueError) as error:
                self.error(error)

    def load_log(self):
        try:
            self.log.setPlainText(tr(read_log(self.manager.settings.state)))
        except OSError as error:
            self.error(error)

    def launch_requirements(self):
        settings = self.manager.settings
        client = document(Path(settings.client).expanduser()/'manifest.json')
        game = Path(client.get('game') or settings.game).expanduser()
        server = (prepared_server(settings) if self.own.isChecked() else
                  bool(settings.server_url.strip() or document(remote_profile(settings)).get('server_id')))
        return (has_prepared_copy(settings.client) or (game/'wotblitz.exe').is_file(),
                prepared_client(settings), server)

    def submit_benchmark(self):
        path = self.manager.benchmark_report
        if path is None or self.benchmark_submit_task is not None:
            return
        try:
            summary = benchmark_submission.public_summary(path.with_suffix('.json'))
        except benchmark_submission.SubmissionError as error:
            self.error(error)
            return
        consent = tr('В таблице сообщества будут видны модель процессора, ОС, число логических ядер, объём ОЗУ, версии Solbreaker и игры, параметры и результаты прогонов. Отправить результат?')
        if QMessageBox.question(self, tr('Отправить результат'), consent, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return
        executor = ThreadPoolExecutor(max_workers=1)
        self.benchmark_submit_task = executor.submit(benchmark_submission.submit, summary)
        executor.shutdown(wait=False)
        self.manager.notice = 'Отправляем результат…'
        self.poll()

    def finish_benchmark_submission(self):
        task, self.benchmark_submit_task = self.benchmark_submit_task, None
        try:
            duplicate = task.result()
        except benchmark_submission.SubmissionError as error:
            self.manager.notice = str(error)
        else:
            self.manager.notice = ('Этот результат уже в таблице.' if duplicate
                                   else 'Результат опубликован в таблице сообщества.')

    def stop_benchmark(self):
        self.manager.stop_benchmark()
        self.poll()

    def show_benchmark_progress(self):
        job = self.manager.job
        active = job is not None and job.action == 'benchmark'
        self.benchmark_stop_button.setVisible(active)
        self.benchmark_metrics.setVisible(active)
        if not active:
            return
        self.benchmark_stop_button.setEnabled(not job.stopping)
        progress = job.progress
        remaining = progress.get('remaining_seconds')
        cpu = progress.get('cpu_percent')
        rss = progress.get('rss_bytes')
        eta = '—'
        if remaining is not None and not job.stopping:
            hours, seconds = divmod(remaining, 3600)
            minutes, seconds = divmod(seconds, 60)
            eta = f'≈ {hours:02d}:{minutes:02d}:{seconds:02d}'
        memory = '—' if rss is None else f'{rss / (1 << 30):.2f} {tr("ГиБ")}'
        processor = '—' if cpu is None else f'{cpu:.0f}%'
        self.benchmark_metrics.setText(tr('Осталось {eta} · ОЗУ {memory} · ЦП {cpu}').format(
            eta=eta, memory=memory, cpu=processor))

    def open_benchmark_report(self, *, automatic=False):
        path = self.manager.benchmark_report
        if path is None or not path.is_file() or QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            return
        message = 'Не удалось открыть HTML-отчёт.'
        if automatic:
            self.log.appendPlainText(tr(message))
        else:
            self.error(message)

    def change_update_channel(self):
        try:
            updates.save_channel(self.config, self.update_channel.currentData())
        except (OSError, ValueError) as error:
            channel = updates.load_channel(self.config, __version__)
            self.update_channel.blockSignals(True)
            self.update_channel.setCurrentIndex(self.update_channel.findData(channel))
            self.update_channel.blockSignals(False)
            self.error(error)

    def start_benchmark(self):
        if self.manager.busy or not self.save():
            return
        if self.benchmark_dialog is None:
            self.benchmark_dialog = BenchmarkDialog(self)
            self.benchmark_dialog.finished.connect(self.finish_benchmark_dialog)
        dialog = self.benchmark_dialog
        dialog.multiplayer_button.setEnabled((Path(self.manager.settings.state).expanduser()/'manifest.json').is_file())
        dialog.report_button.setEnabled(self.benchmark_resources_ready)
        dialog.open()

    def finish_benchmark_dialog(self, result):
        dialog = self.benchmark_dialog
        if result == dialog.MULTIPLAYER_CHECK:
            if self.execute('multiplayer-check'):
                self.select(3)
            return
        if not result:
            return
        name = datetime.now().strftime('solbreaker-benchmark-%Y%m%d-%H%M%S.json')
        documents = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        path, _ = QFileDialog.getSaveFileName(self, tr('Выбрать файл отчёта'),
                                            str(Path(documents)/name), 'JSON (*.json)',
                                            options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() != '.json':
            path = path.with_suffix('.json')
        try:
            self.manager.run('benchmark', benchmark=(path, dialog.options))
        except (OSError, ValueError) as error:
            self.error(error)
        else:
            self.select(3)
        self.poll()

    def start_update(self):
        if not self.update_kind or self.update_task is not None:
            return
        if self.manager.busy or self.wizard is not None:
            self.error(tr('Дождись завершения текущей операции.'))
            return
        if not self.save():
            return
        client = self.manager.client
        if ((client is not None and client.poll() is None)
                or self.manager.server_status() in ('Сервер работает', 'Сервер запускается',
                                                    'Сервер запущен отдельно',
                                                    'Не удалось проверить состояние сервера')):
            self.error(tr('Закрой игру и останови локальный сервер перед обновлением.'))
            return
        self.stack.setEnabled(False)
        self.update_button.setEnabled(False)
        self.update_channel.setEnabled(False)
        self.theme_picker.setEnabled(False)
        self.language_picker.setEnabled(False)
        executor = ThreadPoolExecutor(max_workers=1)
        self.update_task = executor.submit(updates.prepare, PROJECT, __version__, self.update_kind,
                                            channel=self.update_channel.currentData(),
                                            progress=self.report_update_progress)
        executor.shutdown(wait=False)
        self.show_update_progress('Ищем обновление…', None, None, None)
        self.poll()

    def report_update_progress(self, message, completed=None, total=None, speed=None):
        self.update_progress.emit(message, completed, total, speed)

    @Slot(str, object, object, object)
    def show_update_progress(self, message, completed, total, speed):
        if self.update_task is None:
            return
        self.update_detail = tr(message)
        self.progress.setAccessibleName(tr(message))
        self.progress.setRange(0, 1000 if total else 0)
        if total:
            percent = completed * 100 // total
            self.progress.setValue(completed * 1000 // total)
            self.update_detail = self.update_detail.removesuffix('…') + tr(' — {percent}% · {done:.1f} / {total:.1f} МиБ').format(
                percent=percent, done=completed/(1 << 20), total=total/(1 << 20))
            if speed is not None:
                self.update_detail += tr(' · {speed:.1f} МиБ/с').format(speed=speed/(1 << 20))
        self.notice.setText(self.update_detail)
        self.notice.show()

    def finish_update(self):
        task = self.update_task
        self.update_task = None
        self.update_detail = ''
        self.progress.setRange(0, 0)
        self.stack.setEnabled(True)
        self.update_button.setEnabled(True)
        self.update_channel.setEnabled(True)
        self.theme_picker.setEnabled(True)
        self.language_picker.setEnabled(True)
        try:
            release = task.result()
        except Exception as error:
            self.log.appendPlainText(str(error))
            self.error(friendly_error(error) or 'Не удалось подготовить обновление. Подробности в журнале.')
            return
        if release is None:
            self.manager.notice = 'Установлена последняя доступная версия.'
        elif self.close():
            QApplication.instance().exit(updates.RESTART)

    def poll(self):
        job = self.manager.job
        lines = self.manager.drain()
        if lines:
            self.log.appendPlainText('\n'.join(lines))
        if (self.macos and job is not None and job is not self.manager.job and job.returncode == 0
                and job.action in ('prepare-server', 'prepare-client') and self.stack.currentIndex() == 3):
            self.select(0)
            self.refresh_status()
        if (job is not None and job.action == 'benchmark' and job is not self.manager.job
                and job.returncode != 130):
            self.open_benchmark_report(automatic=True)
        self.show_benchmark_progress()
        if self.wizard is not None and self.wizard.isVisible():
            self.wizard.update_job(lines)
        starting = self.manager.server is not None and self.manager.server.running and not self.manager.server.started
        if self.update_task is not None and self.update_task.done():
            self.finish_update()
        if self.replay_view_task is not None and self.replay_view_task.done():
            self.finish_replay_view()
        if self.update_result:
            if self.update_result == 'success':
                self.manager.notice = 'Solbreaker обновлён.'
            else:
                detail = log_tail(PROJECT/'runtime/launcher-update.log')
                self.log.appendPlainText(detail)
                self.manager.notice = (friendly_error(detail) or
                                       'Установка обновления не удалась. См. runtime/launcher-update.log.')
            self.update_result = ''
        if self.benchmark_submit_task is not None and self.benchmark_submit_task.done():
            self.finish_benchmark_submission()
        path = self.manager.benchmark_report
        report_ready = not self.manager.busy and path is not None and path.is_file()
        self.benchmark_report_button.setVisible(report_ready)
        self.benchmark_submit_button.setVisible(report_ready and path.with_suffix('.json').is_file())
        self.benchmark_submit_button.setEnabled(self.benchmark_submit_task is None)
        self.progress.setVisible(self.manager.busy or starting or self.update_task is not None)
        self.notice.setText(self.update_detail or tr(self.manager.notice))
        self.notice.setVisible(bool(self.update_detail) or self.manager.notice not in ('Выбери действие', 'Готово'))

    def refresh_client_status(self):
        local = self.own.isChecked()
        states = self.launch_requirements()
        ready = all(states)
        descriptions = (tr('Файлы игры найдены') if states[0] else tr('Нужно выбрать папку совместимой сборки'),
                        tr('Клиент Solbreaker установлен') if states[1] else tr('Нужно установить отдельный клиент Solbreaker'),
                        (tr('Свой сервер подготовлен') if local else tr('Подключение к серверу сохранено'))
                        if states[2] else (tr('Нужно подготовить свой сервер') if local else tr('Нужно указать адрес или файл подключения')))
        for (mark, text), complete, description in zip(self.checks, states, descriptions):
            mark.setText('✓' if complete else '○')
            text.setText(description)
        self.mode_help.setText(tr('Для боёв с ботами свой сервер запускается автоматически вместе с игрой.') if local
                               else tr('Для боёв с ботами используется выбранный сервер. Здесь запускается клиент.'))
        if ready:
            title, action = 'Можно начинать', 'Играть'
            help_text = ('Сервер запустится автоматически, затем откроется игра.' if local
                         else 'Откроется клиент с выбранным подключением.')
        elif all(states[:2]):
            title, action = (('Настройка своего сервера', 'Настроить сервер') if local
                             else ('Подключение к серверу', 'Выбрать сервер'))
            help_text = ('Подготовим свой сервер для установленного клиента.' if local
                         else 'Укажи адрес, выбери файл подключения или найди сервер в сети.')
        else:
            title, action = 'Подготовим всё для первого запуска', 'Настроить игру'
            help_text = ('Мастер подготовит сервер для боёв с ботами и отдельный клиент.' if local
                         else 'Мастер подготовит клиент и подключение к выбранному серверу.')
        self.readiness_title.setText(tr(title))
        self.play_button.setText(tr(action))
        self.launch_help.setText(tr(help_text))
        wizard_open = self.wizard is not None and self.wizard.isVisible()
        self.language_picker.setEnabled(not self.manager.busy and not wizard_open and self.update_task is None)
        self.play_button.setEnabled(not self.manager.busy)
        self.replay_view_button.setVisible(states[1])
        self.open_replay_button.setVisible(states[1])
        self.open_replay_button.setEnabled(not self.manager.busy)
        self.replay_folder_button.setVisible(states[1])
        self.remember_login.setEnabled(not self.manager.busy)
        self.server_choice.setEnabled(not self.manager.busy)
        self.server_setup_button.setEnabled(not self.manager.busy)
        return states[0]

    def refresh_status(self):
        status = self.manager.server_status()
        if self.macos:
            game = Path(self.fields['game'].text().strip()).expanduser()
            # Final build verification runs during preparation. Keep polling cheap.
            resources = (has_prepared_copy(self.fields['client'].text()) or (game/'wotblitz.exe').is_file()
                         or (game/'Contents/Resources/Data/version.txt.dvpl').is_file()
                         or (game/'Data/version.txt.dvpl').is_file())
            local = True
            self.host_status.setText(tr(status))
            can_prepare, prepared = self.macos_game_status()
            running = self.manager.client is not None and self.manager.client.poll() is None
            self.play_button.setText(tr('Открыть ангар') if prepared else tr('Подготовить копию игры'))
            self.play_button.setEnabled(not self.manager.busy and not running and (prepared or can_prepare))
            if prepared:
                detail = 'Игра откроется в отдельном контейнере. Используй только локальный аккаунт Solbreaker.'
            elif can_prepare:
                detail = 'Лаунчер создаст отдельную копию приложения для локального сервера.'
            else:
                detail = 'Сначала подготовь локальный сервер из приложения World of Tanks Blitz 11.22.'
            self.mac_client_status.setText(tr(detail) + '\n' + tr(MACOS_GAME_HELP))
            self.prepare_host_button.setEnabled(not self.manager.busy and status in (
                'Сервер не подготовлен', 'Сервер остановлен', 'Ошибка запуска сервера'))
            self.language_picker.setEnabled(not self.manager.busy)
            self.open_replay_button.setEnabled(prepared and not running and not self.manager.busy)
            self.replay_view_button.setEnabled(self.replay_view_task is None)
        else:
            local = self.own.isChecked()
            resources = self.refresh_client_status()
        can_prepare = local and self.manager.can_prepare_maps
        self.prepare_maps_button.setVisible(can_prepare)
        self.prepare_maps_button.setEnabled(not self.manager.busy and
            status in ('Сервер остановлен', 'Ошибка запуска сервера'))
        map_status = self.manager.map_preparation_status(tr) if local else ''
        self.map_preparation_status.setText(map_status)
        self.map_preparation_status.setVisible(bool(map_status))
        self.server_label.setText(tr(status))
        owned = self.manager.server is not None and self.manager.server.running
        self.sandbox.setEnabled(not owned and not self.manager.busy)
        for row in self.bot_model_rows:
            row.setEnabled(not owned and not self.manager.busy)
        self.benchmark_resources_ready = resources
        prepared_state = (Path(self.fields['state'].text().strip()).expanduser()/'manifest.json').is_file()
        self.benchmark_button.setEnabled(not self.manager.busy and (resources or prepared_state))
        self.start_button.setEnabled(not owned and not self.manager.busy and status in ('Сервер остановлен', 'Ошибка запуска сервера'))
        self.stop_button.setEnabled(owned)
        self.share_lan_button.setEnabled(not self.manager.busy and
                                        status in ('Сервер остановлен', 'Ошибка запуска сервера'))

    def error(self, error):
        hint = friendly_error(error)
        if hint:
            self.log.appendPlainText(str(error))
        self.manager.notice = hint or str(error)
        QMessageBox.warning(self, 'Solbreaker', tr(self.manager.notice))

    def closeEvent(self, event):
        if self.update_task is not None:
            event.ignore()
            return
        try:
            self.manager.close()
        except ValueError as error:
            event.ignore()
            self.error(error)
        else:
            event.accept()


def run(config, *, language=None):
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName('Solbreaker')
    if sys.platform != 'darwin':
        app.setStyle('Fusion')
        app.setFont(QFont('Segoe UI' if sys.platform == 'win32' else 'DejaVu Sans', 10))
    app.setStyleSheet(STYLE)
    window = Window(config, language=language)
    window.show()
    return app.exec()
