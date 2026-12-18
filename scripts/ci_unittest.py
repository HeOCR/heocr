"""Run the offline unittest suite by module on hosted Macs, from the repo root."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from io import StringIO
import multiprocessing
import sys
import time
import unittest


@cache
def discover():
    # Use the same loader and top level as 'unittest discover -s tests -t .'.
    # Keep the loader's suites intact, including module/class fixtures and
    # any cases discovered more than once via imports.
    loader = unittest.TestLoader()
    suites = list(loader.discover("tests", top_level_dir="."))
    if loader.errors:
        raise RuntimeError("\n".join(loader.errors))
    return suites


def case_ids(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from case_ids(test)
        else:
            yield test.id()


def run_suite(index, expected):
    suite = discover()[index]
    if tuple(case_ids(suite)) != expected:
        raise RuntimeError(f"Worker discovery differs for {expected[0]}")
    output = StringIO()
    start = time.monotonic()
    result = unittest.TextTestRunner(stream=output).run(suite)
    elapsed = time.monotonic() - start
    ok = result.wasSuccessful()
    return elapsed, result.testsRun, len(result.skipped), "" if ok else output.getvalue()


def main(workers, shard=None):
    groups = [(i, tuple(case_ids(s))) for i, s in enumerate(discover()) if s.countTestCases()]
    if shard is not None:
        # The test_ocr* suites took 57% of worker time in run 50333378024.
        # Partition by the first case, keeping every discovered suite whole.
        groups = [(i, ids) for i, ids in groups if ids[0].startswith("tests.test_ocr") == (shard == 1)]
    if not groups:
        raise RuntimeError("No tests discovered")
    # Give large modules a head start. A free worker takes the next module,
    # so a slow module does not hold up an entire static shard.
    groups.sort(key=lambda item: len(item[1]), reverse=True)
    start = time.monotonic()
    total = skipped = failures = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(run_suite, i, ids): ids[0] for i, ids in groups}
        for task in as_completed(pending):
            elapsed, count, skips, error = task.result()
            total += count
            skipped += skips
            name = pending[task].rsplit(".", 2)[0]
            print(f"{elapsed:6.1f}s {name} ({count} tests, {skips} skipped)", flush=True)
            if error:
                failures += 1
                print(error, file=sys.stderr, flush=True)
    print(f"Ran {total} tests in {time.monotonic() - start:.1f}s ({skipped} skipped, {failures} failed suites)")
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--shard", type=int, choices=(1, 2), help="1 for test_ocr*, 2 for the rest. Default: all")
    args = parser.parse_args()
    sys.exit(main(args.workers, args.shard))
