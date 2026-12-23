"""Run a CI run's failed jobs once more, if every one of them failed only because GitHub lost its runner."""

import argparse
import json
import subprocess

LOST = "lost communication with the server"
FINE = ("success", "skipped", "neutral")


def gh(path, *options):
    done = subprocess.run(["gh", "api", path, *options], check=True, capture_output=True, text=True, encoding="utf-8")
    return json.loads(done.stdout) if done.stdout.strip() else None


def decide(repository, run_id, api=gh):
    """Return (retry, reason)."""
    base = f"repos/{repository}"
    run = api(f"{base}/actions/runs/{run_id}")
    if run["conclusion"] != "failure" or run["run_attempt"] != 1:
        return False, f"attempt {run['run_attempt']} ended as {run['conclusion']}; only a failed first attempt is retried"
    pages = api(f"{base}/actions/runs/{run_id}/attempts/1/jobs?per_page=100", "--paginate", "--slurp")
    failed = [job for page in pages for job in page["jobs"] if job["conclusion"] not in FINE]
    if not failed:
        return False, "no failed job"
    for job in failed:
        notes = api(f"{base}/check-runs/{job['id']}/annotations")
        if not any(LOST in (note["message"] or "") for note in notes):
            return False, f"{job['name']} did not lose its runner"
    # A retry joins the run's concurrency group, where it could cancel a newer commit's run. That run also covers this
    # commit, so leave it alone. Runs that were skipped whole (an unrelated label) do not count.
    newer = api(f"{base}/actions/workflows/{run['workflow_id']}/runs", "--method", "GET", "-f", "per_page=50",
                "-f", f"branch={run['head_branch']}", "-f", f"event={run['event']}")["workflow_runs"]
    for other in newer:
        if other["run_number"] > run["run_number"] and other["conclusion"] != "skipped":
            return False, f"run {other['id']} is newer on {run['head_branch']}"
    return True, "lost runners only: " + ", ".join(job["name"] for job in failed)


def main(argv=None, api=gh):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="owner/name")
    parser.add_argument("run_id", type=int)
    parser.add_argument("--dry-run", action="store_true", help="decide, but do not start the retry")
    args = parser.parse_args(argv)
    retry, reason = decide(args.repository, args.run_id, api)
    print(f"{'retry' if retry else 'no retry'}: {reason}")
    if retry and not args.dry_run:
        api(f"repos/{args.repository}/actions/runs/{args.run_id}/rerun-failed-jobs", "--method", "POST")


if __name__ == "__main__":
    main()
