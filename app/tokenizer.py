"""Dependency-free Unicode BPE tokenizer for offline Hebrew experiments.

The JSON format remains compatible with existing TinyGPT checkpoints. Version 1
files are still accepted; new files add explicit metadata for validation.
"""
from collections import Counter
import json
from pathlib import Path


def validate(tokenizer):
    """Validate the persisted tokenizer structure before encoding or decoding."""
    if not isinstance(tokenizer, dict):
        raise ValueError("Tokenizer must be a JSON object.")
    vocab = tokenizer.get("vocab")
    merges = tokenizer.get("merges")
    if not isinstance(vocab, list) or not all(isinstance(item, str) and item for item in vocab):
        raise ValueError("Tokenizer vocabulary is missing or invalid.")
    if len(set(vocab)) != len(vocab):
        raise ValueError("Tokenizer vocabulary contains duplicate entries.")
    if not isinstance(merges, list):
        raise ValueError("Tokenizer merges are missing or invalid.")
    vocab_set = set(vocab)
    for index, merge in enumerate(merges):
        if (not isinstance(merge, list) or len(merge) != 3
                or not all(isinstance(part, str) and part for part in merge)):
            raise ValueError(f"Invalid tokenizer merge at index {index}.")
        left, right, merged = merge
        if left not in vocab_set or right not in vocab_set or merged not in vocab_set:
            raise ValueError(f"Tokenizer merge {index} references a missing vocabulary item.")
        if merged != left + right:
            raise ValueError(f"Tokenizer merge {index} has inconsistent output.")
    return True


def train(text, vocab_size=512, progress=None):
    """Train deterministic BPE merges using counted adjacent pairs.

    Pair counting uses Counter's optimized iterator path. Replacement remains
    left-to-right and non-overlapping, matching the original tokenizer format.
    """
    if not isinstance(text, str):
        raise TypeError("Tokenizer training input must be text.")
    if not text:
        raise ValueError("Tokenizer training input is empty.")
    target = max(32, min(int(vocab_size), 2048))
    tokens = list(text)
    symbols = set(tokens)
    merges = []

    while len(set(tokens)) < target:
        counts = Counter(zip(tokens, tokens[1:]))
        if not counts:
            break
        pair, count = max(counts.items(), key=lambda item: (item[1], item[0]))
        if count < 2:
            break

        merged = pair[0] + pair[1]
        merges.append([pair[0], pair[1], merged])
        symbols.add(merged)

        out = []
        index = 0
        length = len(tokens)
        while index < length:
            if (index + 1 < length and tokens[index] == pair[0]
                    and tokens[index + 1] == pair[1]):
                out.append(merged)
                index += 2
            else:
                out.append(tokens[index])
                index += 1
        tokens = out
        if progress and (len(merges) % 8 == 0):
            progress(len(merges), target)

    result = {"version": 1, "vocab": sorted(symbols), "merges": merges}
    validate(result)
    if progress:
        progress(len(merges), target)
    return result


def encode(text, tokenizer, progress=None):
    """Encode text without losing Unicode characters."""
    if not isinstance(text, str):
        raise TypeError("Tokenizer input must be text.")
    validate(tokenizer)
    tokens = list(text)
    merges = tokenizer["merges"]
    total = len(merges)
    for index, (left, right, merged) in enumerate(merges, 1):
        out = []
        position = 0
        length = len(tokens)
        while position < length:
            if (position + 1 < length and tokens[position] == left
                    and tokens[position + 1] == right):
                out.append(merged)
                position += 2
            else:
                out.append(tokens[position])
                position += 1
        tokens = out
        if progress and (index % 32 == 0 or index == total):
            progress(index, total)

    ids = {token: index for index, token in enumerate(tokenizer["vocab"])}
    unknown = ids.get("\\ufffd")
    encoded = []
    for token in tokens:
        token_id = ids.get(token)
        if token_id is None:
            if unknown is None:
                raise ValueError("Text contains a character absent from this tokenizer vocabulary.")
            token_id = unknown
        encoded.append(token_id)
    return encoded


def decode(ids, tokenizer):
    """Decode token IDs, rejecting invalid IDs rather than silently corrupting text."""
    validate(tokenizer)
    vocab = tokenizer["vocab"]
    output = []
    for value in ids:
        index = int(value)
        if index < 0 or index >= len(vocab):
            raise ValueError(f"Token ID {index} is outside the vocabulary.")
        output.append(vocab[index])
    return "".join(output)


def save(tokenizer, path):
    validate(tokenizer)
    Path(path).write_text(
        json.dumps(tokenizer, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load(path):
    tokenizer = json.loads(Path(path).read_text(encoding="utf-8"))
    validate(tokenizer)
    return tokenizer
