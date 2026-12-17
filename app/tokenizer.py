"""Small dependency-free byte-safe Unicode BPE tokenizer for offline experiments."""
import json
import re
from pathlib import Path

def train(text, vocab_size=512):
    # Start with Unicode characters; merge frequent adjacent pairs.
    tokens = list(text)
    merges = []
    symbols = set(text)
    target = max(32, min(int(vocab_size), 2048))
    while len(set(tokens)) < target:
        counts = {}
        for a, b in zip(tokens, tokens[1:]):
            pair = (a, b)
            counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break
        pair, count = max(counts.items(), key=lambda item: (item[1], item[0]))
        if count < 2:
            break
        merged = pair[0] + pair[1]
        merges.append([pair[0], pair[1], merged])
        symbols.add(merged)
        out, i = [], 0
        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                out.append(merged)
                i += 2
            else:
                out.append(tokens[i])
                i += 1
        tokens = out
    vocab = sorted(symbols)
    return {"version": 1, "vocab": vocab, "merges": merges}

def encode(text, tokenizer):
    tokens = list(text)
    for left, right, merged in tokenizer["merges"]:
        out, i = [], 0
        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i] == left and tokens[i+1] == right:
                out.append(merged)
                i += 2
            else:
                out.append(tokens[i])
                i += 1
        tokens = out
    ids = {token: i for i, token in enumerate(tokenizer["vocab"])}
    return [ids.get(token, ids.get(token[0], 0)) for token in tokens]

def decode(ids, tokenizer):
    vocab = tokenizer["vocab"]
    return "".join(vocab[int(i)] for i in ids)

def save(tokenizer, path):
    Path(path).write_text(json.dumps(tokenizer, ensure_ascii=False, indent=2), encoding="utf-8")

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
