BUILD_SHA256 = "5030ee4b9f6ec7db1c06efa2b92f9dd7243574be5d8d9578c118119318bc9608"
BUILD_ID = "11.21.0.1235_7376187"
COMPATIBILITY = f"Compatible with build {BUILD_ID}"
VERSION = BUILD_ID + " release/11.21.0 WOTB_Win7"
MACOS_BUILD_ID = "11.22.189_7407163"
MACOS_VERSION = MACOS_BUILD_ID + " release/11.22.0 WOTB_MacOS"
MACOS_BUILD_SHA256 = "5df9692f1cddad69666539773e95a2361610d41fc7edaf953369e6497f865157"
STEAM_APP = 444200
STEAM_DEPOT = 444202
STEAM_MANIFEST = 7369903689024228557
MACOS_CLIENT_MESSAGE = (
    'This Windows game modification is unavailable for the native macOS game client. '
    'Use prepare-client with the World of Tanks Blitz 11.22.189 Mac app.'
)
SERVER_NAME = 'Solbreaker'
LEGACY_SERVER_NAME = 'Local PoC'


def graphical_battle_blocked(manifest):
    """11.22 Account login works; the graphical Avatar bootstrap is incompatible."""
    return manifest.get('version') == MACOS_VERSION
