import tempfile
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from pathlib import Path

import diagnostics


class DiagnosticsTests(unittest.TestCase):
    def test_collect_reports_disk_and_python(self):
        with tempfile.TemporaryDirectory() as temp:
            result = diagnostics.collect(Path(temp))
        self.assertIn("python", result)
        self.assertGreater(result["disk_total_mb"], 0)
        self.assertIn("disk_space_recommended", result["checks"])

    def test_memory_estimate_grows_with_batch_size(self):
        small = diagnostics.estimate_scratch_memory_mb(512, 32, 64, 1, 1)
        large = diagnostics.estimate_scratch_memory_mb(512, 32, 64, 1, 4)
        self.assertGreater(large, small)

    def test_rejects_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            diagnostics.estimate_scratch_memory_mb(0, 32, 64, 1, 1)


if __name__ == "__main__":
    unittest.main()
