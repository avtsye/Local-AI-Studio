import tempfile
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from pathlib import Path

import tokenizer as bpe


class HebrewTokenizerQualityTests(unittest.TestCase):
    def test_round_trip_mixed_hebrew_english_digits_and_punctuation(self):
        sample = "שלום, עולם! ABC-123; מספר 42.\nשורה שנייה עם ניקוד: שָׁלוֹם"
        tokenizer = bpe.train(sample * 3, 96)
        self.assertEqual(bpe.decode(bpe.encode(sample, tokenizer), tokenizer), sample)

    def test_empty_text_encodes_and_decodes(self):
        tokenizer = bpe.train("אבגדהוזחטיכלמנסעפצקרשת " * 3, 64)
        self.assertEqual(bpe.encode("", tokenizer), [])
        self.assertEqual(bpe.decode([], tokenizer), "")

    def test_rejects_invalid_token_ids(self):
        tokenizer = bpe.train("שלום עולם " * 4, 64)
        with self.assertRaises(ValueError):
            bpe.decode([-1], tokenizer)
        with self.assertRaises(ValueError):
            bpe.decode([len(tokenizer["vocab"])], tokenizer)

    def test_rejects_corrupt_merge(self):
        with self.assertRaises(ValueError):
            bpe.validate({"version": 1, "vocab": ["א"], "merges": [["א", "ב", "אב"]]})

    def test_save_load_preserves_unicode_and_merges(self):
        sample = "עברית English 123 🙂\n"
        tokenizer = bpe.train(sample * 5, 80)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            bpe.save(tokenizer, path)
            loaded = bpe.load(path)
        self.assertEqual(loaded, tokenizer)
        self.assertEqual(bpe.decode(bpe.encode(sample, loaded), loaded), sample)

    def test_training_is_deterministic(self):
        sample = "שלום עולם. שלום עולם. בדיקת BPE. " * 20
        self.assertEqual(bpe.train(sample, 96), bpe.train(sample, 96))


if __name__ == "__main__":
    unittest.main()
