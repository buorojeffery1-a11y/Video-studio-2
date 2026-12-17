import unittest

from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.movi_track_dataset import build_track_examples


class P5B4TokenizerTests(unittest.TestCase):
    def test_fits_deterministic_vocabulary_from_train_only(self):
        examples = [
            {"split": "train", "caption": "A red sphere moves right"},
            {"split": "train", "caption": "A blue sphere moves left"},
        ]
        first = P5B4Tokenizer.from_training_examples(examples)
        second = P5B4Tokenizer.from_training_examples(examples)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.PAD_ID, 0)
        self.assertEqual(first.UNK_ID, 1)
        self.assertEqual(first.vocab_size, 9)

    def test_rejects_validation_examples_during_vocabulary_fit(self):
        with self.assertRaises(ValueError):
            P5B4Tokenizer.from_training_examples([
                {"split": "train", "caption": "sphere moves right"},
                {"split": "validation", "caption": "sphere moves left"},
            ])

    def test_unseen_validation_words_map_to_unknown(self):
        tokenizer = P5B4Tokenizer.from_training_examples([
            {"split": "train", "caption": "red sphere moves right"},
        ])
        encoded = tokenizer("purple sphere moves left")
        self.assertEqual(encoded[0], tokenizer.UNK_ID)
        self.assertEqual(encoded[-1], tokenizer.UNK_ID)

    def test_tokenizer_plugs_directly_into_track_adapter(self):
        caption = "red sphere moves right"
        tokenizer = P5B4Tokenizer.from_training_examples([
            {"split": "train", "caption": caption},
        ])
        rows = [{
            "split": "train",
            "clip_index": 2,
            "objects": [{
                "object_id": 7,
                "caption": caption,
                "centroid_path_normalized": [
                    [0.1, 0.2], [0.2, 0.2], [0.3, 0.2], [0.4, 0.2],
                ],
            }],
        }]
        examples = build_track_examples(rows, tokenizer, frame_count=8)
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0]["token_ids"], tokenizer.encode(caption))
        self.assertEqual(len(examples[0]["trajectory"]), 8)
        self.assertEqual(len(examples[0]["visibility"]), 8)
        self.assertEqual(examples[0]["split"], "train")

    def test_round_trip_preserves_encoding(self):
        tokenizer = P5B4Tokenizer.from_training_examples([
            {"split": "train", "caption": "A small blue object"},
        ])
        restored = P5B4Tokenizer.from_dict(tokenizer.to_dict())
        self.assertEqual(restored.encode("A small blue object"), tokenizer.encode("A small blue object"))

    def test_respects_vocabulary_size_limit(self):
        tokenizer = P5B4Tokenizer.from_training_examples(
            [{"split": "train", "caption": "one two three four five"}],
            max_vocab_size=4,
        )
        self.assertEqual(tokenizer.vocab_size, 4)

    def test_rejects_invalid_training_input(self):
        with self.assertRaises(ValueError):
            P5B4Tokenizer.from_training_examples([])
        with self.assertRaises(ValueError):
            P5B4Tokenizer.from_training_examples(
                [{"split": "train", "caption": "   "}]
            )
        with self.assertRaises(ValueError):
            P5B4Tokenizer.from_training_examples(
                [{"split": "train", "caption": "word"}], max_vocab_size=1
            )


    def test_unknown_tokens_reports_strings_without_changing_vocabulary(self):
        tokenizer = P5B4Tokenizer.from_training_examples([
            {"split": "train", "caption": "red sphere moves right"},
        ])
        before = tokenizer.to_dict()
        self.assertEqual(tokenizer.unknown_tokens("purple sphere moves left"), ["purple", "left"])
        self.assertEqual(tokenizer.to_dict(), before)


if __name__ == "__main__":
    unittest.main()
