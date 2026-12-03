"""Regression checks for the complete NumPy GPT path."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import model as gpt
from scaffold import (
    build_model,
    continue_prompt,
    load_checkpoint,
    parameter_arrays,
    save_checkpoint,
)


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12)
        self.config = dict(block_size=5, d_model=8, n_heads=2, d_ff=12, n_layers=2)
        self.vocab = list("abcdefg")
        self.params = build_model(len(self.vocab), **self.config, rng=self.rng)
        self.x = np.array([[1, 2, 1], [2, 2, 3]])
        self.y = np.array([[2, 1, 4], [2, 3, 5]])

    def test_gradients_match_finite_differences(self):
        logits, cache = gpt.full_model_forward(self.x, self.params)
        _, d_logits = gpt.logits_loss(logits, self.y, gradient=True)
        grads = dict(parameter_arrays(gpt.full_model_backward(d_logits, cache, self.params)))
        self.assertEqual(grads.keys(), dict(parameter_arrays(self.params)).keys())
        delta = 1e-5

        def loss():
            updated, _ = gpt.full_model_forward(self.x, self.params)
            return gpt.logits_loss(updated, self.y)

        for name, parameter in parameter_arrays(self.params):
            grad = grads[name]
            self.assertEqual(parameter.shape, grad.shape)
            sample = self.rng.choice(parameter.size, min(12, parameter.size), replace=False)
            for flat_index in sample:
                index = np.unravel_index(flat_index, parameter.shape)
                saved = parameter[index]
                parameter[index] = saved + delta
                plus = loss()
                parameter[index] = saved - delta
                minus = loss()
                parameter[index] = saved
                np.testing.assert_allclose(
                    grad[index], (plus - minus) / (2 * delta), atol=2e-8, rtol=2e-4,
                    err_msg=name,
                )
        np.testing.assert_array_equal(grads["pos_emb"][self.x.shape[1]:], 0)

    def test_causality_and_extreme_logit_loss(self):
        changed = self.x.copy()
        changed[:, -1] = 6
        original_logits, _ = gpt.full_model_forward(self.x, self.params)
        changed_logits, _ = gpt.full_model_forward(changed, self.params)
        np.testing.assert_array_equal(changed_logits[:, :-1], original_logits[:, :-1])
        self.assertEqual(gpt.logits_loss(np.array([[[1500., -1500.]]]), np.array([[1]])), 3000)

    def test_training_checkpoint_and_generation(self):
        ids = np.tile(np.arange(len(self.vocab)), 20)
        before = gpt.logging_and_validation_loss(
            self.params, ids, 5, 4, 3, rng=np.random.default_rng(7),
        )
        params, _ = gpt.wire_full_training_loop(
            self.params, ids, ids, 5, 4, 30, 0.01, (0.9, 0.99), 1e-8, rng=self.rng,
        )
        after = gpt.logging_and_validation_loss(
            params, ids, 5, 4, 3, rng=np.random.default_rng(7),
        )
        self.assertLess(after, before * 0.7)
        metadata = {"format": 1, "vocab": self.vocab, "model": self.config, "dtype": "float64"}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.npz"
            save_checkpoint(checkpoint, params, metadata)
            loaded, read_metadata = load_checkpoint(checkpoint)
        self.assertEqual(read_metadata, metadata)
        for (_, actual), (_, expected) in zip(parameter_arrays(loaded), parameter_arrays(params)):
            np.testing.assert_array_equal(actual, expected)
        text = continue_prompt(loaded, self.vocab, "abcdefg", 7, 1.0, 1, 0)
        self.assertEqual(text, "abcdefgabcdefg")
        with self.assertRaisesRegex(ValueError, "outside the checkpoint vocabulary"):
            continue_prompt(loaded, self.vocab, "!", 1, 1.0, 1, 0)


if __name__ == "__main__":
    unittest.main()
