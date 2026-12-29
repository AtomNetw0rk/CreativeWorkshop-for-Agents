"""Provider CI entry point."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from test_time import TimeTests
from test_inputs import InputTests
from test_writer import WriterTests
from test_bundle import BundleTests
from test_media import MediaTests


if __name__ == "__main__":
    unittest.main()
