BUILD_SHA256 = "5030ee4b9f6ec7db1c06efa2b92f9dd7243574be5d8d9578c118119318bc9608"
BUILD_ID = "11.21.0.1235_7376187"
COMPATIBILITY = f"Compatible with build {BUILD_ID}"
VERSION = BUILD_ID + " release/11.21.0 WOTB_Win7"
MACOS_BUILD_ID = "11.22.189_7407163"
MACOS_VERSION = MACOS_BUILD_ID + " release/11.22.0 WOTB_MacOS"
MACOS_BUILD_SHA256 = "5df9692f1cddad69666539773e95a2361610d41fc7edaf953369e6497f865157"
MACOS_11_21_VERSION = "11.21.220_7376181 release/11.21.0 WOTB_MacOS"
MACOS_11_21_SHA256 = "47891a148eeb355fc216b70187267c59647f8ca04b0f8381b101b9bb26134a59"
MACOS_PINS = {MACOS_VERSION: MACOS_BUILD_SHA256, MACOS_11_21_VERSION: MACOS_11_21_SHA256}
MACOS_BUNDLE_VERSIONS = {version.partition('_')[0] for version in MACOS_PINS}
STEAM_APP = 444200
STEAM_DEPOT = 444202
STEAM_MANIFEST = 7369903689024228557
MACOS_CLIENT_MESSAGE = (
    'This Windows game modification is unavailable for the native macOS game client. '
    'Use prepare-client with the World of Tanks Blitz 11.21.220 or 11.22.189 Mac app.'
)
SERVER_NAME = 'Solbreaker'
LEGACY_SERVER_NAME = 'Local PoC'


def graphical_battle_blocked(manifest):
    """Select the private server's battle protocol by the verified resource build."""
    version = manifest.get('version')
    if version == MACOS_11_21_VERSION:
        return manifest.get('exe_sha256') != MACOS_11_21_SHA256
    return version == MACOS_VERSION
