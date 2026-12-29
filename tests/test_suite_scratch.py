"""The test harness must leave no worker caches behind, even after an abrupt exit."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from heocr import models
from tests import _FETCHED


class SuiteScratchTests(unittest.TestCase):
    def test_release_downloads_are_not_copied_into_test_scratch(self):
        for model in (models.PRINT_LINE_READER, models.HANDWRITING_READER, models.NUMERIC_LATTICE):
            self.assertIn(model.name + model.suffix, _FETCHED)

    def test_parent_cleans_scratch_left_by_a_spawned_worker(self):
        # Run the suite bootstrap in a separate parent so we can inspect its
        # temporary root after it exits. The worker skips Python exit hooks.
        worker = """
import os, tempfile
tempfile.tempdir = root
import tests
os._exit(17)
"""
        parent = """
import multiprocessing, sys, tempfile
tempfile.tempdir = sys.argv[1]
import tests
child = multiprocessing.get_context("spawn").Process(
    target=exec, args=(sys.argv[2], {"root": sys.argv[1]}))
child.start()
child.join()
if child.exitcode != 17:
    raise SystemExit("worker failed before the simulated abrupt exit")
"""
        with tempfile.TemporaryDirectory() as root:
            subprocess.run([sys.executable, "-c", parent, root, worker], check=True, timeout=60)
            self.assertEqual(list(Path(root).iterdir()), [])
