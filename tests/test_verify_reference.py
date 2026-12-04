import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.verify_reference import verify


class ReferenceIntegrityTest(unittest.TestCase):
    def test_mutations_to_outputs_or_backup_are_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            archive = Path(tmp) / "sealed.zip"
            hashes = {}
            with zipfile.ZipFile(archive, "w") as snapshot:
                for name in ("incidents.csv", "summary.json", "feature_hashes.json"):
                    payload = name.encode()
                    (run / name).write_bytes(payload)
                    snapshot.writestr(name, payload)
                    hashes[name] = hashlib.sha256(payload).hexdigest()
            lock = {"archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "files": hashes}
            verify(run, archive, lock)
            selected = run / "incidents.csv"
            selected.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Reference file changed"):
                verify(run, archive, lock)
            selected.write_bytes(b"incidents.csv")
            with archive.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "archive digest"):
                verify(run, archive, lock)
