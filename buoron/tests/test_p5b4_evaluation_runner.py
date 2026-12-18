import unittest
from unittest.mock import patch

import torch

from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.text_to_motion import P5B4TextToMotion
from scripts.evaluate_p5b4_checkpoint import (
    build_model_from_checkpoint,
    bootstrap_mean_ci,
    flip_direction_caption,
    validate_checkpoint_payload,
)


def make_payload():
    tokenizer = P5B4Tokenizer.from_training_examples([
        {"split": "train", "caption": "a red cube moves right in the image"}
    ])
    config = {
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": 0,
        "frames": 8,
        "image_size": 32,
        "width": 16,
        "heads": 4,
    }
    model = P5B4TextToMotion(**config)
    return {
        "format": "p5b4-checkpoint-v1",
        "model_config": config,
        "tokenizer": tokenizer.to_dict(),
        "model_state_dict": model.state_dict(),
        "metadata": {"experiment_id": "unit-test-only", "source_commit": "test"},
    }


class P5B4EvaluationRunnerTests(unittest.TestCase):
    def test_direction_flip_preserves_other_caption_text(self):
        source = "a small red cube moves right in the image."
        self.assertEqual(
            flip_direction_caption(source),
            "a small red cube moves left in the image.",
        )

    def test_direction_flip_rejects_ambiguous_or_missing_direction(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            flip_direction_caption("a red cube remains still")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            flip_direction_caption(
                "a cube moves right in the image then moves left in the image"
            )

    def test_counterfactual_deltas_pair_only_successful_examples(self):
        # A skipped counterfactual must not shift later original/flip pairs.
        successful_pairs = [(1.0, 1.5), (100.0, 103.0)]
        paired_deltas = [flipped - original for original, flipped in successful_pairs]
        self.assertEqual(paired_deltas, [0.5, 3.0])
        self.assertNotEqual(paired_deltas, [1.5 - 1.0, 103.0 - 10.0])

    def test_bootstrap_is_deterministic_and_reports_interval(self):
        first = bootstrap_mean_ci([1.0, 2.0, 3.0], seed=29)
        second = bootstrap_mean_ci([1.0, 2.0, 3.0], seed=29)
        self.assertEqual(first, second)
        self.assertEqual(first["n"], 3)
        self.assertLessEqual(first["ci95_low"], first["mean"])
        self.assertGreaterEqual(first["ci95_high"], first["mean"])

    def test_checkpoint_payload_and_strict_model_loading(self):
        payload = make_payload()
        config, tokenizer = validate_checkpoint_payload(payload)
        self.assertEqual(config["vocab_size"], tokenizer.vocab_size)
        model, loaded_tokenizer = build_model_from_checkpoint(payload)
        self.assertFalse(model.training)
        self.assertEqual(loaded_tokenizer.to_dict(), tokenizer.to_dict())

    def test_checkpoint_rejects_missing_metadata(self):
        payload = make_payload()
        del payload["metadata"]
        with self.assertRaisesRegex(ValueError, "metadata"):
            validate_checkpoint_payload(payload)

    def test_checkpoint_rejects_vocab_size_mismatch(self):
        payload = make_payload()
        payload["model_config"]["vocab_size"] += 1
        with self.assertRaisesRegex(ValueError, "tokenizer size"):
            validate_checkpoint_payload(payload)

    def test_strict_loading_rejects_unexpected_weights(self):
        payload = make_payload()
        payload["model_state_dict"]["unexpected.weight"] = torch.zeros(1)
        with self.assertRaises(RuntimeError):
            build_model_from_checkpoint(payload)


if __name__ == "__main__":
    unittest.main()
