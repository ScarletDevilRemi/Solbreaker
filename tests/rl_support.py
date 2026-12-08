"""Shared fixtures for the stage 0 environment tests (installed game data required)."""
import os
from pathlib import Path
import unittest

GAME = Path(os.environ.get('SOLBREAKER_GAME', '/Applications/World of Tanks Blitz.app/Contents/Resources'))
HAVE_GAME = (GAME / 'Data/maps.yaml.dvpl').is_file()
NATIVE = (Path(__file__).resolve().parents[1] / 'solbreaker/native/physics_core').glob('*solbreaker_physics_core*')
HAVE_NATIVE = any(NATIVE)

requires_game = unittest.skipUnless(HAVE_GAME and HAVE_NATIVE,
                                    'Set SOLBREAKER_GAME to installed Blitz resources and build native libraries')
