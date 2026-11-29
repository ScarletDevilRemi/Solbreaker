"""Disposable, authenticated players for the local multiplayer check."""
import asyncio
from contextlib import asynccontextmanager, closing
from http.client import HTTPConnection
import json
from pathlib import Path
import secrets
import socket
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

from .bootstrap import prepare
from .server import LocalServer


def _post(port, path, fields=None, *, bearer=None):
    headers = {'Content-Type': 'application/x-www-form-urlencoded'}
    if bearer is not None:
        headers['Authorization'] = f'Bearer {bearer}'
    with closing(HTTPConnection('127.0.0.1', port, timeout=10)) as connection:
        connection.request('POST', path, body=urlencode(fields or {}), headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f'Local multiplayer check received HTTP {response.status} from {path}')
        return json.loads(response.read())


def _register_and_sign_in(port, nickname):
    email = f'{nickname.lower()}@example.invalid'
    password = secrets.token_urlsafe(24)
    receipt = _post(port, '/registration/api/v3/account/basic/',
                    {'name': nickname, 'login': email, 'password': password})
    credentials = '/id/api/v2/account/credentials/create/'
    sign_in = _post(port, credentials + 'oauth/token/',
                    {'grant_type': 'password', 'username': email, 'password': password})
    account_id = receipt['spa_id']
    if receipt.get('status') != 'ok' or sign_in['user'] != account_id:
        raise ValueError('Local sign-in did not match the newly registered account')
    token = sign_in['access_token']
    info = _post(port, '/id/api/v2/account/info/', bearer=token)
    game = _post(port, credentials + 'token1/', bearer=token)
    if info['email'] != email or game['account_id'] != account_id or not game.get('token'):
        raise ValueError('The local account profile or game token has the wrong identity')
    return account_id


@asynccontextmanager
async def isolated_players(game, *, resource_client=None):
    """Yield (LocalServer, (Account, Account)) with fresh state and active game sessions."""
    with TemporaryDirectory(prefix='solbreaker-multiplayer-') as temporary, socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        state = Path(temporary).resolve() / 'state'
        prepare(game, state, http_port=port, resource_client=resource_client)
        server = LocalServer(state)
        try:
            async with await asyncio.start_server(server.http, sock=sock, limit=16384):
                players = []
                for nickname in ('CheckPlayer1', 'CheckPlayer2'):
                    account_id = await asyncio.to_thread(_register_and_sign_in, port, nickname)
                    player = server.accounts.get(account_id)
                    if player.nickname != nickname:
                        raise ValueError('The registered player has the wrong nickname')
                    players.append(player)
                if players[0].id == players[1].id:
                    raise ValueError('Multiplayer registration returned the same account twice')
                yield server, tuple(players)
        finally:
            server.accounts.close()
