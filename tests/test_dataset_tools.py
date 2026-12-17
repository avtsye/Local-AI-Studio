import json
import tempfile
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from dataset_tools import (
    dataset_summary,
    inspect_jsonl,
    load_jsonl_conversations,
    parse_conversation_record,
    stable_source_split,
)


class DatasetToolsTests(unittest.TestCase):
    def test_validates_and_normalizes_conversation(self):
        result = parse_conversation_record({
            "messages": [
                {"role": "user", "content": "  שלום  "},
                {"role": "assistant", "content": "  וברכה  "},
            ]
        })
        self.assertEqual(result["messages"][0]["content"], "שלום")

    def test_rejects_missing_assistant(self):
        with self.assertRaisesRegex(ValueError, "at least two entries"):
            parse_conversation_record({"messages": [{"role": "user", "content": "שלום"}]})

    def test_jsonl_loader_reports_bad_lines_and_keeps_valid_records(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "conversations.jsonl"
            valid = {"messages": [
                {"role": "user", "content": "שאלה"},
                {"role": "assistant", "content": "תשובה"},
            ]}
            path.write_text(json.dumps(valid, ensure_ascii=False) + "\nnot-json\n", encoding="utf-8")
            records, errors = load_jsonl_conversations(path)
        self.assertEqual(len(records), 1)
        self.assertEqual(errors[0]["line"], 2)

    def test_split_is_deterministic_and_keeps_source_groups_together(self):
        rows = [{"source": f"source-{i}", "id": i} for i in range(100)]
        first = stable_source_split(rows)
        second = stable_source_split(rows)
        self.assertEqual(first, second)
        group_map = {}
        for split_name, values in first.items():
            for item in values:
                previous = group_map.setdefault(item["source"], split_name)
                self.assertEqual(previous, split_name)
        self.assertEqual(sum(len(values) for values in first.values()), len(rows))

    def test_small_source_collection_keeps_train_and_validation(self):
        rows = [{"source": "file-a", "id": 1}, {"source": "file-b", "id": 2}]
        split = stable_source_split(rows, validation_fraction=0.1, test_fraction=0.0)
        self.assertTrue(split["train"])
        self.assertTrue(split["validation"])
        self.assertFalse(split["test"])

    def test_inspect_jsonl_accepts_text_and_conversation_records(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mixed.jsonl"
            text_record = {"text": "טקסט אתר", "source_url": "https://example.org/a"}
            conversation = {"messages": [
                {"role": "user", "content": "שאלה"},
                {"role": "assistant", "content": "תשובה"},
            ]}
            path.write_text(
                json.dumps(text_record, ensure_ascii=False) + "\n"
                + json.dumps(conversation, ensure_ascii=False) + "\n"
                + "bad-json\n",
                encoding="utf-8",
            )
            report = inspect_jsonl(path)
        self.assertEqual(report["text_records"], 1)
        self.assertEqual(report["conversations"], 1)
        self.assertEqual(report["sources"], 1)
        self.assertEqual(len(report["invalid_rows"]), 1)

    def test_summary_counts_messages_and_characters(self):
        records = [{"messages": [
            {"role": "user", "content": "שלום"},
            {"role": "assistant", "content": "עולם"},
        ]}]
        summary = dataset_summary(records)
        self.assertEqual(summary["messages"], 2)
        self.assertEqual(summary["characters"], 8)


if __name__ == "__main__":
    unittest.main()
