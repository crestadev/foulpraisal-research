import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.api import jobs
from service.api.store import Settings, Store, read_json


class JobQueue(unittest.TestCase):
    def test_removed_cancelled_entry_and_failed_job_do_not_block_next_job(self):
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        calls = []

        def analyse(manager, job, control):
            video = job["video_id"]
            calls.append(video)
            if video == "first":
                started.set()
                self.assertTrue(release.wait(5))
            elif video == "bad":
                raise ValueError("Invalid video")
            elif video == "last":
                finished.set()

        with tempfile.TemporaryDirectory() as root, patch.object(jobs, "run_analysis", analyse):
            manager = jobs.JobManager(Store(Settings(Path(root), 500, "127.0.0.1", 8765)))
            manager.submit("analysis", "first", {})
            self.assertTrue(started.wait(5))
            try:
                removed = manager.submit("analysis", "removed", {})
                cancelled = manager.submit("analysis", "cancelled", {})
                for job in (removed, cancelled):
                    manager.cancel(job["id"])
                manager.remove_jobs_of("removed")
                bad = manager.submit("analysis", "bad", {})
                last = manager.submit("analysis", "last", {})
            finally:
                release.set()
            self.assertTrue(finished.wait(5), "worker stalled after cancellation")
            manager.queue.join()
            self.assertEqual(calls, ["first", "bad", "last"])
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertFalse((manager.store.jobs / removed["id"]).exists())
            self.assertEqual(bad["status"], "failed")
            self.assertEqual(read_json(manager.store.jobs / last["id"] / "job.json")["status"], "succeeded")


if __name__ == "__main__":
    unittest.main()
