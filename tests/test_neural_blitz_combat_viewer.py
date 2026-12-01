import base64
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from solbreaker.neural_blitz_combat_viewer import build_viewer


class ViewerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.files = {}
        for slot in range(7):
            raw = gzip.compress(json.dumps(dict(slot=slot, frames=[{"t": 0}])).encode())
            name = f"seat-{slot}.json.gz"
            (self.root / name).write_bytes(raw)
            self.files[name] = hashlib.sha256(raw).hexdigest()
        data = dict(files=self.files, map="test", arm="</script>sample")
        (self.root / "manifest.json").write_text(json.dumps(data))

    def test_portable_bundle_embeds_all_seats_and_escapes_manifest(self):
        html = build_viewer(self.root).read_text()
        embedded = html.split('<script id="record" type="application/json">')[1].split("</script>")[0]
        user_data = json.loads(embedded)
        self.assertEqual(user_data["manifest"]["arm"], "</script>sample")
        self.assertIsNone(user_data["terrain"])
        self.assertEqual(len(user_data["seats"]), 7)
        for slot, entry in enumerate(user_data["seats"]):
            self.assertEqual(base64.b64decode(entry), (self.root / f"seat-{slot}.json.gz").read_bytes())
        self.assertNotIn("__EMBED_", html)
        self.assertNotIn('<script src=', html)

    def test_corrupt_seat_prevents_publication(self):
        (self.root / "seat-5.json.gz").write_bytes(b"missing data")
        with self.assertRaisesRegex(ValueError, "seat-5"):
            build_viewer(self.root)
        self.assertFalse((self.root / "index.html").exists())
