import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {".mp4", ".avi", ".mkv", ".webm", ".mov", ".pt", ".pth", ".tar", ".npz", ".sqlite", ".zip", ".pkl", ".pem", ".key"}
MUST_BE_IGNORED = ["lab/runs/x.json", "lab/data/clip.mp4", "lab/models/w.pt", "lab/uploads/a.avi", "lab/artifacts/o.json",
                   "lab/footage/a.mp4", "lab/survey/answers.csv", "x/clip.webm", "weights/m.pt", "backend/.env", ".env.local",
                   "lab/run.log", "lab/credentials.json"]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ALLOWED_EMAIL_FILES = set()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


class RepositorySafety(unittest.TestCase):
    def test_nothing_private_is_tracked_or_about_to_be(self):
        files = git("ls-files", "--cached", "--others", "--exclude-standard").split("\n")
        files = [f for f in files if f and (ROOT / f).is_file()]
        for f in files:
            path = ROOT / f
            self.assertNotIn(path.suffix.lower(), FORBIDDEN_SUFFIXES, f)
            self.assertLess(path.stat().st_size, 10 * 2**20, f"{f} is larger than 10 MB")
            self.assertFalse(path.name.startswith(".env"), f)
            if f.startswith("lab/") and path.suffix.lower() == ".csv":
                self.fail(f"{f}: CSV files under lab/ may contain personal data")
            if path.suffix.lower() in {".md", ".json", ".py", ".txt", ".cff", ".yml", ".yaml", ".csv"} and f not in ALLOWED_EMAIL_FILES:
                self.assertIsNone(EMAIL.search(path.read_text(encoding="utf-8", errors="ignore")), f"{f} contains an email address")

    def test_private_locations_are_ignored(self):
        for name in MUST_BE_IGNORED:
            result = subprocess.run(["git", "check-ignore", "-q", name], cwd=ROOT)
            self.assertEqual(result.returncode, 0, f"{name} is not ignored")


if __name__ == "__main__":
    unittest.main()
