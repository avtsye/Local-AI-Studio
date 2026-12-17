import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import external_runtime


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def unsqueeze(self, _dimension):
        return self


class FakeTorch:
    long = "long"

    @staticmethod
    def tensor(values, dtype=None):
        return FakeTensor(values)

    class no_grad:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False


class FakeLoss:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeModel:
    def __init__(self):
        self.training = True

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def __call__(self, input_ids, labels):
        count = sum(value != -100 for value in labels.values)
        loss = 2.0 if count == 1 else 4.0
        return type("Output", (), {"loss": FakeLoss(loss)})()


class SFTValidationTests(unittest.TestCase):
    def test_validation_indices_are_deterministic_and_evenly_spaced(self):
        self.assertEqual(external_runtime._select_validation_window_indices(5, 32), [0, 1, 2, 3, 4])
        self.assertEqual(external_runtime._select_validation_window_indices(100, 5), [0, 25, 50, 74, 99])
        self.assertEqual(external_runtime._select_validation_window_indices(100, 1), [50])
        self.assertEqual(external_runtime._select_validation_window_indices(0, 5), [])

    def test_sft_validation_averages_loss_by_assistant_target_tokens(self):
        model = FakeModel()
        windows = [
            ([1, 2], [1, -100]),
            ([1, 2, 3], [1, 2, 3]),
        ]
        result = external_runtime._evaluate_sft_windows(model, windows, FakeTorch)
        self.assertAlmostEqual(result, 3.5)
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
