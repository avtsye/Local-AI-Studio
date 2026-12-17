import importlib.util
import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import tokenizer as bpe
import external_runtime
import tempfile
import json
from unittest.mock import patch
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
    def test_jsonl_extracts_multi_turn_messages(self):
        raw = json.dumps({"messages": [{"role": "user", "content": "שלום"}, {"role": "assistant", "content": "שלום וברכה"}]}, ensure_ascii=False)
        text = server.extract_text(raw, "jsonl")
        self.assertIn("user: שלום", text)
        self.assertIn("assistant: שלום וברכה", text)
        self.assertIn("\n", text)
        self.assertNotIn("\\n", text)

    def test_sft_loader_keeps_structured_roles(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dialogue.jsonl"
            path.write_text(json.dumps({"messages": [{"role": "user", "content": "שאלה"}, {"role": "assistant", "content": "תשובה"}]}, ensure_ascii=False) + "\n", encoding="utf-8")
            conversations = external_runtime.load_sft_conversations([path])
            self.assertEqual(len(conversations), 1)
            self.assertEqual([m["role"] for m in conversations[0]], ["user", "assistant"])
            self.assertEqual(conversations[0][1]["content"], "תשובה")
    def test_bad_jsonl_reports_line(self):
        with self.assertRaisesRegex(ValueError, "שורה 2"):
            server.extract_text('{"text":"ok"}\nnot-json', "jsonl")
    def test_dataset_folder_exists(self):
        self.assertTrue(server.DATASETS.exists())

    def test_bpe_round_trip_hebrew(self):
        sample = "שלום עולם. שלום עולם!\\nעברית טובה"
        tokenizer = bpe.train(sample, 64)
        ids = bpe.encode(sample, tokenizer)
        self.assertEqual(bpe.decode(ids, tokenizer), sample)
        self.assertLessEqual(len(ids), len(sample))

    def test_bpe_vocab_contains_all_merge_symbols(self):
        tokenizer = bpe.train("אבג אבג אבג אבג", 64)
        vocab = set(tokenizer["vocab"])
        for left, right, merged in tokenizer["merges"]:
            self.assertIn(left, vocab)
            self.assertIn(right, vocab)
            self.assertIn(merged, vocab)

    def test_lora_token_split_keeps_validation_tail_when_large_enough(self):
        train, validation, available = external_runtime.split_token_ids(list(range(1000)), 64)
        self.assertTrue(available)
        self.assertGreater(len(train), 64)
        self.assertGreater(len(validation), 64)
        self.assertEqual(train + validation, list(range(1000)))

    def test_lora_token_split_falls_back_for_short_corpus(self):
        values = list(range(50))
        train, validation, available = external_runtime.split_token_ids(values, 64)
        self.assertFalse(available)
        self.assertEqual(train, values)
        self.assertEqual(validation, values)

    def test_external_model_discovery_is_local_and_requires_config(self):
        original = external_runtime.PRETRAINED
        with tempfile.TemporaryDirectory() as temp:
            external_runtime.PRETRAINED = Path(temp)
            valid = Path(temp) / "tiny-local"
            valid.mkdir()
            (valid / "config.json").write_text(json.dumps({"model_type": "gpt2"}), encoding="utf-8")
            (Path(temp) / "not-a-model").mkdir()
            try:
                found = external_runtime.list_models()
                self.assertEqual([item["model_id"] for item in found], ["external-tiny-local"])
            finally:
                external_runtime.PRETRAINED = original

class PersistenceTests(unittest.TestCase):
    def test_atomic_checkpoint_save_preserves_previous_file_on_failure(self):
        class BrokenTorch:
            @staticmethod
            def save(payload, path):
                Path(path).write_text("partial", encoding="utf-8")
                raise OSError("simulated disk failure")

        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "checkpoint.pt"
            target.write_text("known-good", encoding="utf-8")
            with self.assertRaises(OSError):
                server.atomic_torch_save(BrokenTorch, {"value": 1}, target)
            self.assertEqual(target.read_text(encoding="utf-8"), "known-good")
            self.assertFalse(target.with_name("checkpoint.pt.saving").exists())

    def test_atomic_checkpoint_save_replaces_previous_file(self):
        class FakeTorch:
            @staticmethod
            def save(payload, path):
                Path(path).write_text(str(payload["value"]), encoding="utf-8")

        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "checkpoint.pt"
            target.write_text("old", encoding="utf-8")
            server.atomic_torch_save(FakeTorch, {"value": "new"}, target)
            self.assertEqual(target.read_text(encoding="utf-8"), "new")

    def test_prepare_corpus_writes_source_aware_train_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_a = root / "a.txt"
            data_b = root / "b.txt"
            data_a.write_text("\\n\\n".join("מקור א פסקה מספר " + str(i) for i in range(12)), encoding="utf-8")
            data_b.write_text("\\n\\n".join("מקור ב פסקה מספר " + str(i) for i in range(12)), encoding="utf-8")
            processed = root / "data" / "processed"
            processed.mkdir(parents=True)
            with patch.object(server, "dataset_files", return_value=[data_a, data_b]), patch.object(server, "PROCESSED", processed), patch.object(server, "ROOT", root):
                result = server.prepare_corpus()
            self.assertEqual(result["split_strategy"], "source")
            self.assertGreater(result["train_paragraphs"], 0)
            self.assertGreater(result["validation_paragraphs"], 0)
            self.assertTrue((processed / "corpus-test.txt").is_file())

    def test_crawler_jsonl_pages_keep_site_origin_as_source(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pages.jsonl"
            path.write_text(
                json.dumps({"source_url": "https://example.org/a", "text": "עמוד ראשון"}, ensure_ascii=False)
                + "\n" +
                json.dumps({"source_url": "https://example.org/b", "text": "עמוד שני"}, ensure_ascii=False),
                encoding="utf-8",
            )
            records = list(server._dataset_records(path))
        self.assertEqual(records[0][0], "https://example.org")
        self.assertEqual(records[1][0], "https://example.org")

    def test_register_local_model_does_not_copy_or_delete_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pretrained = root / "pretrained"
            pretrained.mkdir()
            model_folder = root / "existing-model"
            model_folder.mkdir()
            (model_folder / "config.json").write_text('{"model_type":"gpt2"}', encoding="utf-8")
            weights = model_folder / "model.safetensors"
            weights.write_bytes(b"local model weights")
            with patch.object(external_runtime, "PRETRAINED", pretrained), patch.object(external_runtime, "REGISTRY_FILE", pretrained / "registry.json"):
                model_id = external_runtime.register_model("registered-test", model_folder)
                self.assertEqual(model_id, "external-registered-test")
                self.assertEqual(external_runtime._folder(model_id), model_folder.resolve())
                external_runtime.unregister_model(model_id)
            self.assertTrue(weights.is_file())

    def test_external_model_memory_estimate_uses_local_config(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "config.json").write_text(json.dumps({
                "hidden_size": 4096, "num_hidden_layers": 32,
                "vocab_size": 32000, "intermediate_size": 11008
            }), encoding="utf-8")
            estimate = external_runtime.estimate_model_memory_mb(folder, training=True)
            self.assertIsNotNone(estimate)
            self.assertGreater(estimate, 10000)

    def test_adapter_manifest_detects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "adapter_config.json").write_text("{}", encoding="utf-8")
            external_runtime._write_adapter_manifest(folder)
            self.assertTrue(external_runtime._verify_adapter_manifest(folder))
            (folder / "adapter_config.json").write_text('{"changed":true}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "אימות שלמות מתאם"):
                external_runtime._verify_adapter_manifest(folder)

    def test_model_manifest_detects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "model.json").write_text("{}", encoding="utf-8")
            server.write_model_manifest(folder)
            self.assertTrue(server.verify_model_manifest(folder)["verified"])
            (folder / "model.json").write_text('{"changed":true}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "אימות שלמות"):
                server.verify_model_manifest(folder)


if __name__ == "__main__":
    unittest.main()
