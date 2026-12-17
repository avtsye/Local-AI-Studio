"""Local evaluation helpers for prompt/expected-answer JSONL datasets."""
import json
import re
import time
from datetime import datetime
from pathlib import Path


def normalize_answer(value):
    value = str(value or "").casefold()
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def character_f1(prediction, reference):
    """Whitespace-insensitive character multiset F1; a rough diagnostic only."""
    pred = normalize_answer(prediction).replace(" ", "")
    ref = normalize_answer(reference).replace(" ", "")
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    from collections import Counter
    pred_counts, ref_counts = Counter(pred), Counter(ref)
    overlap = sum((pred_counts & ref_counts).values())
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def load_evaluation_records(path, limit=100):
    """Load JSONL records with prompt and optional expected answer."""
    source = Path(path)
    records, errors = [], []
    for line_number, line in enumerate(source.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if not isinstance(item, dict) or not isinstance(item.get("prompt"), str) or not item["prompt"].strip():
                raise ValueError("record requires a non-empty prompt string")
            expected = item.get("expected")
            if expected is not None and not isinstance(expected, str):
                raise ValueError("expected must be a string when supplied")
            records.append({"prompt": item["prompt"].strip(), "expected": expected})
            if len(records) >= max(1, min(int(limit), 100)):
                break
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append({"line": line_number, "error": str(exc)})
    if not records:
        raise ValueError("No valid evaluation prompts were found.")
    return records, errors


def run_evaluation(model_id, records, generate_fn, max_tokens=128, temperature=0.2, top_p=0.9):
    """Run a bounded local evaluation and return per-example results and summary."""
    results = []
    durations = []
    exact = []
    overlap = []
    for index, record in enumerate(records, 1):
        started = time.perf_counter()
        answer = generate_fn(
            model_id, record["prompt"], max_tokens=max_tokens,
            temperature=temperature, top_p=top_p
        )
        elapsed = time.perf_counter() - started
        durations.append(elapsed)
        expected = record.get("expected")
        row = {
            "index": index,
            "prompt": record["prompt"],
            "answer": answer,
            "expected": expected,
            "seconds": round(elapsed, 3),
        }
        if expected is not None:
            row["exact_match"] = normalize_answer(answer) == normalize_answer(expected)
            row["character_f1"] = round(character_f1(answer, expected), 4)
            exact.append(row["exact_match"])
            overlap.append(row["character_f1"])
        results.append(row)
    summary = {
        "model_id": model_id,
        "examples": len(results),
        "average_seconds": round(sum(durations) / len(durations), 3),
        "exact_match_rate": round(sum(exact) / len(exact), 4) if exact else None,
        "average_character_f1": round(sum(overlap) / len(overlap), 4) if overlap else None,
        "scored_examples": len(exact),
        "metric_note": "Character F1 and exact match are rough diagnostics, not a substitute for human review.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    return {"summary": summary, "results": results}
