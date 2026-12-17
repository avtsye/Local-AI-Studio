import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import external_runtime


class Linear:
    pass


class FakeTorch:
    long = "long"

    class nn:
        Linear = Linear

    @staticmethod
    def tensor(values, dtype=None):
        return list(values)

    @staticmethod
    def stack(values):
        return values

    class no_grad:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False


class FakeModel:
    def __init__(self, fail=False):
        self.training = True
        self.fail = fail

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def __call__(self, input_ids, labels):
        if self.fail:
            raise RuntimeError("simulated forward failure")
        return type("Output", (), {"loss": type("Loss", (), {"item": lambda self: 1.25})()})()


class LoraCompatibilityTests(unittest.TestCase):
    def test_discovers_common_projection_names_across_architectures(self):
        model = type("Model", (), {
            "named_modules": lambda self: [
                ("model.layers.0.self_attn.q_proj", Linear()),
                ("model.layers.0.self_attn.v_proj", Linear()),
                ("transformer.h.0.attn.c_attn", Linear()),
                ("gpt_neox.layers.0.attention.query_key_value", Linear()),
                ("transformer.blocks.0.attn.Wqkv", Linear()),
                ("model.layers.0.mlp.dense_h_to_4h", Linear()),
                ("model.layers.0.norm", object()),
                ("unrelated.custom_layer", Linear()),
            ]
        })()
        self.assertEqual(
            external_runtime._discover_lora_target_modules(model, FakeTorch),
            ["Wqkv", "c_attn", "dense_h_to_4h", "q_proj", "query_key_value", "v_proj"],
        )

    def test_lora_validation_restores_training_mode_after_forward_error(self):
        model = FakeModel(fail=True)
        with self.assertRaisesRegex(RuntimeError, "simulated forward failure"):
            external_runtime._evaluate_lora(model, list(range(100)), 32, FakeTorch)
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
