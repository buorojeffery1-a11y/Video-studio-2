"""Deterministic train-only caption tokenizer for P5-B4."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping


_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def _split_caption(caption: str) -> list[str]:
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("caption must be a non-empty string")
    normalized = unicodedata.normalize("NFKC", caption).casefold()
    tokens = _TOKEN_PATTERN.findall(normalized)
    if not tokens:
        raise ValueError("caption produced no tokens")
    return tokens


class P5B4Tokenizer:
    """Small reproducible tokenizer whose vocabulary is fitted on train only.

    ID 0 is padding and ID 1 is the unknown token. Validation captions are
    encoded with this fixed vocabulary; they must never be used to fit it.
    Persist the output of to_dict() with any future model checkpoint.
    """

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, vocabulary: Mapping[str, int]) -> None:
        vocab = dict(vocabulary)
        if vocab.get(self.PAD_TOKEN) != self.PAD_ID:
            raise ValueError("padding token must have ID 0")
        if vocab.get(self.UNK_TOKEN) != self.UNK_ID:
            raise ValueError("unknown token must have ID 1")
        ids = list(vocab.values())
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in ids):
            raise ValueError("vocabulary IDs must be non-negative integers")
        if len(set(ids)) != len(ids) or set(ids) != set(range(len(ids))):
            raise ValueError("vocabulary IDs must be unique and contiguous from zero")
        self.vocabulary = vocab

    @classmethod
    def from_training_examples(
        cls,
        examples: Iterable[dict],
        *,
        max_vocab_size: int = 8192,
        min_frequency: int = 1,
    ) -> "P5B4Tokenizer":
        if isinstance(max_vocab_size, bool) or not isinstance(max_vocab_size, int) or max_vocab_size < 2:
            raise ValueError("max_vocab_size must be at least 2")
        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")

        counts: Counter[str] = Counter()
        example_count = 0
        for example in examples:
            if example.get("split") != "train":
                raise ValueError("tokenizer vocabulary may be fitted from train examples only")
            counts.update(_split_caption(example.get("caption")))
            example_count += 1
        if example_count == 0:
            raise ValueError("at least one training example is required")

        eligible = [
            token for token, count in counts.items()
            if count >= min_frequency and token not in {cls.PAD_TOKEN, cls.UNK_TOKEN}
        ]
        eligible.sort(key=lambda token: (-counts[token], token))
        selected = eligible[: max_vocab_size - 2]
        vocabulary = {cls.PAD_TOKEN: cls.PAD_ID, cls.UNK_TOKEN: cls.UNK_ID}
        vocabulary.update({token: index + 2 for index, token in enumerate(selected)})
        return cls(vocabulary)

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    def encode(self, caption: str) -> list[int]:
        return [
            self.vocabulary.get(token, self.UNK_ID)
            for token in _split_caption(caption)
        ]

    def unknown_tokens(self, caption: str) -> list[str]:
        """Return unseen token strings without modifying the train-only vocabulary."""
        return [token for token in _split_caption(caption) if token not in self.vocabulary]

    def __call__(self, caption: str) -> list[int]:
        return self.encode(caption)

    def to_dict(self) -> dict:
        return {
            "format": "p5b4-tokenizer-v1",
            "pad_token": self.PAD_TOKEN,
            "unk_token": self.UNK_TOKEN,
            "vocabulary": dict(self.vocabulary),
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> "P5B4Tokenizer":
        if payload.get("format") != "p5b4-tokenizer-v1":
            raise ValueError("unsupported tokenizer format")
        if payload.get("pad_token") != cls.PAD_TOKEN or payload.get("unk_token") != cls.UNK_TOKEN:
            raise ValueError("tokenizer special-token metadata is invalid")
        vocabulary = payload.get("vocabulary")
        if not isinstance(vocabulary, Mapping):
            raise ValueError("tokenizer payload is missing its vocabulary")
        return cls(vocabulary)
