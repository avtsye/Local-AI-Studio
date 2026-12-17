import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("local_ai_server", ROOT / "app" / "server.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

class CoreTests(unittest.TestCase):
    def test_safe_name(self):
        self.assertEqual(server.safe_name("../bad name"), "bad-name")
    def test_csv_extraction(self):
        text = server.extract_text("title,body\nשלום,עולם\n", "csv")
        self.assertIn("שלום עולם", text)
    def test_jsonl_extraction(self):
        text = server.extract_text('{"text":"שלום"}\n{"content":"עולם"}', "jsonl")
        self.assertEqual(text, "שלום\nעולם")
    def test_bad_jsonl_reports_line(self):
        with self.assertRaisesRegex(ValueError, "שורה 2"):
            server.extract_text('{"text":"ok"}\nnot-json', "jsonl")
    def test_dataset_folder_exists(self):
        self.assertTrue(server.DATASETS.exists())

if __name__ == "__main__":
    unittest.main()
