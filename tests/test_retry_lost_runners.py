"""When a CI run is retried after GitHub loses a runner. Invented runs, no network."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

from scripts.retry_lost_runners import main

LOST = "The hosted runner lost communication with the server. Anything in your workflow ..."


class RetryLostRunnersTest(unittest.TestCase):
    def retried(self, jobs, *options, attempt=1, conclusion="failure", others=()):
        """jobs: {name: (conclusion, annotation)}. Return whether the failed jobs were started again."""
        posts = []

        def api(path, *arguments):
            if "POST" in arguments:
                posts.append(path)
            elif path.endswith("/runs/7"):
                return {"conclusion": conclusion, "run_attempt": attempt, "workflow_id": 3, "head_branch": "topic",
                        "event": "pull_request", "run_number": 20}
            elif "/jobs" in path:
                return [{"jobs": [{"id": name, "name": name, "conclusion": end}]} for name, (end, _) in jobs.items()]
            elif path.endswith("/annotations"):
                return [{"message": "Node.js 20 is deprecated."}, {"message": jobs[path.split("/")[-2]][1]}]
            elif path.endswith("/workflows/3/runs"):
                return {"workflow_runs": [{"id": 1, "run_number": n, "conclusion": end} for n, end in others]}
            else:
                self.fail(path)

        with redirect_stdout(StringIO()):
            main(["o/r", "7", *options], api)
        self.assertIn(posts, ([], ["repos/o/r/actions/runs/7/rerun-failed-jobs"]))
        return bool(posts)

    def test_lost_runners_are_retried(self):
        self.assertTrue(self.retried({"mac": ("failure", LOST), "linux": ("success", "")}))
        self.assertTrue(self.retried({"mac 1": ("failure", LOST), "mac 2": ("failure", LOST)}))

    def test_a_real_failure_is_not_retried(self):
        self.assertFalse(self.retried({"linux": ("failure", "Process completed with exit code 1.")}))
        self.assertFalse(self.retried({"mac": ("failure", LOST), "linux": ("failure", "Process completed with exit code 1.")}))
        self.assertFalse(self.retried({"mac": ("failure", LOST), "linux": ("cancelled", "The run was canceled.")}))

    def test_only_a_failed_first_attempt_is_retried(self):
        self.assertFalse(self.retried({"mac": ("failure", LOST)}, attempt=2))
        self.assertFalse(self.retried({"mac": ("failure", LOST)}, conclusion="cancelled"))

    def test_a_newer_run_on_the_branch_is_left_alone(self):
        jobs = {"mac": ("failure", LOST)}
        self.assertFalse(self.retried(jobs, others=[(21, None), (20, "failure")]))
        self.assertTrue(self.retried(jobs, others=[(21, "skipped"), (20, "failure"), (19, "success")]))

    def test_dry_run_starts_nothing(self):
        self.assertFalse(self.retried({"mac": ("failure", LOST)}, "--dry-run"))


if __name__ == "__main__":
    unittest.main()
