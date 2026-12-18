import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.pipeline import export


class ExportRevision(unittest.TestCase):
    def test_failure_replacing_last_file_restores_prior_exports(self):
        replace = os.replace
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "out"
            out.mkdir()
            (out / "report.json").write_text("old")
            export.write_manifest_hashes(out)
            before = {p.name: p.read_bytes() for p in out.iterdir()}

            def fail_once(src, dst):
                if dst == out / "checksums.json" and src.parent.name != "backup":
                    raise PermissionError("busy")
                return replace(src, dst)

            with self.assertRaises(PermissionError), patch.object(export.os, "replace", fail_once):
                with export.revision(out) as stage:
                    (stage / "report.json").write_text("new")
                    (stage / "extra.csv").write_text("field")
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})


if __name__ == "__main__":
    unittest.main()
