"""Dataset validation and deterministic source-level splitting helpers."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ALLOWED_ROLES = {"system", "user", "assistant"}


def parse_conversation_record(record, line_number=None):
    """Return a normalized conversation or raise a concise validation error."""
    prefix = f"JSONL line {line_number}: " if line_number is not None else ""
    if not isinstance(record, dict):
        raise ValueError(prefix + "record must be a JSON object.")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(prefix + "messages must contain at least two entries.")
    normalized = []
    for index, message in enumerate(messages, 1):
        if not isinstance(message, dict):
            raise ValueError(prefix + f"message {index} must be an object.")
        role = str(message.get("role", "")).strip().lower()
        content = message.get("content")
        if role not in ALLOWED_ROLES:
            raise ValueError(prefix + f"message {index} has an unsupported role.")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(prefix + f"message {index} has empty or invalid content.")
        normalized.append({"role": role, "content": content.strip()})
    if not any(item["role"] == "user" for item in normalized):
        raise ValueError(prefix + "conversation has no user message.")
    if not any(item["role"] == "assistant" for item in normalized):
        raise ValueError(prefix + "conversation has no assistant answer.")
    return {"messages": normalized}


def load_jsonl_conversations(path):
    """Load valid conversation records and report malformed line numbers."""
    source = Path(path)
    conversations = []
    errors = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            conversations.append(parse_conversation_record(record, line_number))
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append({"line": line_number, "error": str(exc)})
    return conversations, errors


def inspect_jsonl(path):
    """Inspect both plain-text JSONL and structured conversation JSONL records."""
    source = Path(path)
    conversations = 0
    text_records = 0
    characters = 0
    errors = []
    sources = set()
    for line_number, line in enumerate(source.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict) and "messages" in item:
                normalized = parse_conversation_record(item, line_number)
                conversations += 1
                characters += sum(len(message["content"]) for message in normalized["messages"])
            elif isinstance(item, dict):
                value = item.get("text", item.get("content", item.get("prompt")))
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"JSONL line {line_number}: expected non-empty text/content/prompt or messages.")
                text_records += 1
                characters += len(value)
                source_id = item.get("source_id") or item.get("source_url")
                if source_id:
                    sources.add(str(source_id))
            elif isinstance(item, str) and item.strip():
                text_records += 1
                characters += len(item)
            else:
                raise ValueError(f"JSONL line {line_number}: unsupported record type.")
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append({"line": line_number, "error": str(exc)})
    return {
        "conversations": conversations,
        "text_records": text_records,
        "characters": characters,
        "sources": len(sources),
        "invalid_rows": errors,
    }


def stable_source_split(items, validation_fraction=0.1, test_fraction=0.1, key="source"):
    """Deterministically split records by source, preventing same-source leakage."""
    validation_fraction = float(validation_fraction)
    test_fraction = float(test_fraction)
    if validation_fraction < 0 or test_fraction < 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be non-negative and sum to less than 1.")
    groups = {}
    for item in items:
        source = str(item.get(key, "unknown"))
        groups.setdefault(source, []).append(item)
    train, validation, test = [], [], []
    assignments = {}
    for source in sorted(groups):
        bucket = int.from_bytes(hashlib.sha256(source.encode("utf-8")).digest()[:8], "big") / 2**64
        if bucket < test_fraction:
            assignments[source] = "test"
        elif bucket < test_fraction + validation_fraction:
            assignments[source] = "validation"
        else:
            assignments[source] = "train"
    sources = sorted(groups)
    if validation_fraction > 0 and len(sources) >= 2 and "validation" not in assignments.values():
        candidate = next((source for source in reversed(sources) if assignments[source] == "train"), None)
        if candidate is not None and sum(value == "train" for value in assignments.values()) > 1:
            assignments[candidate] = "validation"
    if test_fraction > 0 and len(sources) >= 3 and "test" not in assignments.values():
        candidate = next((source for source in reversed(sources) if assignments[source] == "train"), None)
        if candidate is not None and sum(value == "train" for value in assignments.values()) > 1:
            assignments[candidate] = "test"
    if "train" not in assignments.values() and len(sources) > 1:
        candidate = next((source for source in sources if assignments[source] != "train"), None)
        if candidate is not None:
            assignments[candidate] = "train"
    for source, split_name in assignments.items():
        {"train": train, "validation": validation, "test": test}[split_name].extend(groups[source])
    return {"train": train, "validation": validation, "test": test}


def dataset_summary(records):
    """Return basic, non-sensitive corpus counts for a dataset preview."""
    roles = Counter()
    characters = 0
    for record in records:
        for message in record.get("messages", []):
            roles[message["role"]] += 1
            characters += len(message["content"])
    return {
        "conversations": len(records),
        "messages": sum(roles.values()),
        "characters": characters,
        "messages_by_role": dict(sorted(roles.items())),
    }
