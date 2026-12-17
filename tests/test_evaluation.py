import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import evaluation


class EvaluationTests(unittest.TestCase):
    def test_character_f1_exact_and_partial(self):
        self.assertEqual(evaluation.character_f1("שלום", "שלום"), 1.0)
        self.assertGreater(evaluation.character_f1("שלום", "שלומ"), 0.5)

    def test_load_jsonl_reports_bad_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "eval.jsonl"
            path.write_text(
                json.dumps({"prompt": "שאלה", "expected": "תשובה"}, ensure_ascii=False)
                + "\ninvalid-json\n",
                encoding="utf-8",
            )
            records, errors = evaluation.load_evaluation_records(path)
        self.assertEqual(len(records), 1)
        self.assertEqual(errors[0]["line"], 2)

    def test_run_evaluation_summarizes_results(self):
        records = [{"prompt": "שלום", "expected": "שלום לך"}]
        result = evaluation.run_evaluation(
            "test-model", records,
            lambda model, prompt, **kwargs: "שלום לך",
        )
        self.assertEqual(result["summary"]["exact_match_rate"], 1.0)
        self.assertEqual(result["summary"]["examples"], 1)


if __name__ == "__main__":
    unittest.main()
