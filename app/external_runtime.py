"""Offline-only Hugging Face Transformers runtime for local causal language models."""
from pathlib import Path
import threading
import json

ROOT = Path(__file__).resolve().parent.parent
PRETRAINED = ROOT / "models" / "pretrained"
ADAPTERS = ROOT / "models" / "adapters"
CACHE = {}
LOCK = threading.Lock()


def _write_adapter_manifest(folder):
    import hashlib
    import json
    folder = Path(folder)
    files = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            files[path.name] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
    (folder / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "files": files}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def _verify_adapter_manifest(folder):
    import hashlib
    import json
    folder = Path(folder)
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest.get("files", {}).items():
        candidate = (folder / name).resolve()
        if candidate.parent != folder.resolve() or not candidate.is_file():
            raise RuntimeError("קובץ חסר במניפסט של מתאם LoRA.")
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected.get("sha256") or candidate.stat().st_size != expected.get("bytes"):
            raise RuntimeError(f"אימות שלמות מתאם LoRA נכשל בקובץ {name}.")
    return True

def estimate_model_memory_mb(folder, training=False):
    """Estimate CPU RAM demand from local model config; returns None if unknown."""
    config_path = Path(folder) / "config.json"
    if not config_path.is_file():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        hidden = int(config.get("hidden_size") or config.get("n_embd") or config.get("d_model") or 0)
        layers = int(config.get("num_hidden_layers") or config.get("n_layer") or config.get("n_layers") or 0)
        vocab = int(config.get("vocab_size") or 0)
        intermediate = int(config.get("intermediate_size") or config.get("n_inner") or hidden * 4)
        if min(hidden, layers, vocab, intermediate) <= 0:
            return None
        parameters = 2 * vocab * hidden + layers * (4 * hidden * hidden + 3 * hidden * intermediate)
        weight_and_runtime = parameters * 4 / (1024 * 1024)
        return round(768 + weight_and_runtime * (1.8 if training else 1.35), 1)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def enforce_memory_preflight(folder, training=False):
    estimate = estimate_model_memory_mb(folder, training=training)
    if estimate is None:
        return {"estimate_mb": None, "warning": "לא ניתן לאמוד זיכרון לפי config.json."}
    try:
        import diagnostics
        available = diagnostics.collect(ROOT)["memory_available_mb"]
    except Exception:
        available = None
    if available is not None and estimate > available * 0.8:
        action = "אימון" if training else "טעינה"
        raise RuntimeError(
            f"פעולת {action} בוטלה כדי למנוע מחסור בזיכרון: אומדן שמרני {estimate}MB, "
            f"RAM פנוי {available}MB. בחר מודל קטן יותר או פנה זיכרון."
        )
    return {"estimate_mb": estimate, "warning": None}


def dependencies():
    result = {"torch": None, "transformers": None, "accelerate": None, "peft": None}
    errors = {}
    for package in result:
        try:
            module = __import__(package)
            result[package] = getattr(module, "__version__", "installed")
        except Exception as exc:
            errors[package] = str(exc)
    result["scratch_ready"] = result["torch"] is not None
    result["external_inference_ready"] = all(result[name] is not None for name in ("torch", "transformers", "accelerate"))
    result["lora_ready"] = all(result[name] is not None for name in ("torch", "transformers", "accelerate", "peft"))
    result["errors"] = errors
    return result

def list_models():
    PRETRAINED.mkdir(parents=True, exist_ok=True)
    items = []
    for folder in sorted(PRETRAINED.iterdir()):
        if folder.is_dir() and (folder / "config.json").is_file():
            items.append({
                "model_id": "external-" + folder.name,
                "base_model": folder.name,
                "architecture": "Transformers-local",
                "language": "unknown",
                "path": str(folder),
                "training_steps": 0,
                "final_loss": None,
                "config": {}
            })
    for name, folder_path in sorted(_registered_models().items()):
        folder = Path(folder_path).expanduser()
        config = {}
        try:
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        except Exception:
            pass
        items.append({"model_id": "external-" + name, "base_model": folder.name, "architecture": config.get("model_type", "Transformers"), "language": "unknown", "training_steps": 0, "final_loss": None, "config": config, "registered_path": str(folder)})
    ADAPTERS.mkdir(parents=True, exist_ok=True)
    for folder in sorted(ADAPTERS.iterdir()):
        if folder.is_dir() and (folder / "adapter_config.json").is_file():
            metadata = {}
            metadata_path = folder / "local-ai-studio-training.json"
            if metadata_path.is_file():
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                except Exception:
                    metadata = {}
            items.append({
                "model_id": "adapter-" + folder.name,
                "base_model": Path(metadata.get("base_model_name_or_path", "LoRA adapter")).name,
                "architecture": "Transformers-LoRA", "language": "unknown",
                "training_steps": metadata.get("training_steps", 0),
                "final_loss": metadata.get("final_loss"),
                "validation_loss": metadata.get("validation_loss"),
                "perplexity": metadata.get("perplexity"),
                "version": metadata.get("version", 1),
                "config": metadata,
            })
    return items

REGISTRY_FILE = PRETRAINED / "registry.json"


def _registered_models():
    try:
        data = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def register_model(model_id, folder_path):
    PRETRAINED.mkdir(parents=True, exist_ok=True)
    key = str(model_id).removeprefix("external-")
    folder = Path(folder_path).expanduser().resolve()
    if not key or not folder.is_dir() or not (folder / "config.json").is_file():
        raise ValueError("בחר תיקיית מודל מקומית תקינה הכוללת config.json.")
    weight_candidates = [
        "model.safetensors", "pytorch_model.bin",
        "model.safetensors.index.json", "pytorch_model.bin.index.json",
    ]
    if not any((folder / name).is_file() for name in weight_candidates):
        raise ValueError("לא נמצאו קובצי משקולות Transformers בתיקייה.")
    if folder == PRETRAINED.resolve() or PRETRAINED.resolve() in folder.parents:
        raise ValueError("מודל שכבר נמצא בתיקיית models/pretrained אינו דורש רישום נוסף.")
    registry = _registered_models()
    if key in registry or (PRETRAINED / key).is_dir():
        raise ValueError("כבר קיים מודל בשם זה.")
    registry[key] = str(folder)
    temporary = REGISTRY_FILE.with_name(REGISTRY_FILE.name + ".saving")
    temporary.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(REGISTRY_FILE)
    return "external-" + key


def unregister_model(model_id):
    key = str(model_id).removeprefix("external-")
    registry = _registered_models()
    if key not in registry:
        raise ValueError("המודל אינו רשום כמודל מקומי חיצוני.")
    folder_path = registry.pop(key)
    temporary = REGISTRY_FILE.with_name(REGISTRY_FILE.name + ".saving")
    temporary.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(REGISTRY_FILE)
    with LOCK:
        stale = CACHE.pop(str(Path(folder_path).expanduser().resolve()), None)
    del stale
    return key


def _folder(model_id):
    name = model_id.removeprefix("external-")
    registry = _registered_models()
    if name in registry:
        folder = Path(registry[name]).expanduser().resolve()
    else:
        folder = (PRETRAINED / name).resolve()
        if folder.parent != PRETRAINED.resolve():
            raise RuntimeError("נתיב המודל החיצוני אינו תקין.")
    if not folder.is_dir() or not (folder / "config.json").is_file():
        raise RuntimeError("המודל החיצוני לא נמצא או שחסר config.json.")
    return folder

def generate(model_id, prompt, max_tokens=160, temperature=0.8, top_p=0.9, messages=None, stream_callback=None, stop_sequences=None):
    adapter_mode = str(model_id).startswith("adapter-")
    if adapter_mode:
        adapter_name = str(model_id).removeprefix("adapter-")
        folder = (ADAPTERS / adapter_name).resolve()
        if folder.parent != ADAPTERS.resolve() or not (folder / "adapter_config.json").is_file():
            raise RuntimeError("מתאם LoRA לא נמצא או אינו תקין.")
        _verify_adapter_manifest(folder)
        import json
        adapter_info = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        base_folder = Path(adapter_info.get("base_model_name_or_path", "")).expanduser().resolve()
        if not base_folder.is_dir() or not (base_folder / "config.json").is_file():
            raise RuntimeError("תיקיית מודל הבסיס של מתאם LoRA אינה זמינה או שחסר config.json.")
    else:
        folder = _folder(model_id)
        base_folder = folder
    key = str(folder)
    with LOCK:
        cached = CACHE.get(key)
    if cached is None:
        with LOCK:
            stale_models = list(CACHE.values())
            CACHE.clear()
        del stale_models
        import gc
        gc.collect()
        enforce_memory_preflight(base_folder, training=False)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:
            raise RuntimeError("להפעלת מודל Transformers נדרשות חבילות torch ו-transformers תואמות שהותקנו מראש: " + str(exc))
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(base_folder), local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(
                str(base_folder), local_files_only=True, trust_remote_code=False,
                low_cpu_mem_usage=True, torch_dtype=torch.float32
            )
            if adapter_mode:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, str(folder), local_files_only=True)
            model.to("cpu")
            model.eval()
        except Exception as exc:
            raise RuntimeError("טעינת המודל המקומי נכשלה. בדוק שהמודל שלם ותואם ל-Transformers: " + str(exc))
        cached = (torch, tokenizer, model)
        with LOCK:
            CACHE[key] = cached
    torch, tokenizer, model = cached
    configured_context = (
        getattr(model.config, "max_position_embeddings", None)
        or getattr(model.config, "n_positions", None)
        or getattr(model.config, "max_sequence_length", None)
        or 1024
    )
    context_limit = min(max(int(configured_context), 128), 8192)
    requested_new_tokens = min(max(int(max_tokens), 1), 256)
    input_budget = max(1, context_limit - requested_new_tokens)
    # Keep the newest user turn when the token budget is exceeded.
    tokenizer.truncation_side = "left"
    if messages and getattr(tokenizer, "chat_template", None):
        try:
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=input_budget)
        except Exception:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=input_budget)
    else:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=input_budget)
    available_generation = max(1, context_limit - int(inputs["input_ids"].shape[1]))
    generation_tokens = min(requested_new_tokens, available_generation)
    pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = getattr(model.generation_config, "pad_token_id", None)
    generation_args = {
        **inputs, "max_new_tokens": generation_tokens,
        "do_sample": True, "temperature": min(max(float(temperature), 0.1), 2.0),
        "top_p": min(max(float(top_p), 0.05), 1.0),
        "pad_token_id": pad_token_id,
    }
    stop_texts = [str(value) for value in (stop_sequences or []) if str(value)]
    stop_token_ids = [tokenizer.encode(value, add_special_tokens=False) for value in stop_texts]
    stop_token_ids = [value for value in stop_token_ids if value]
    if stop_token_ids:
        from transformers import StoppingCriteria, StoppingCriteriaList
        class StopOnSequences(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                generated_ids = input_ids[0].tolist()
                return any(len(generated_ids) >= len(sequence) and generated_ids[-len(sequence):] == sequence for sequence in stop_token_ids)
        generation_args["stopping_criteria"] = StoppingCriteriaList([StopOnSequences()])
    if stream_callback is not None:
        from transformers import TextIteratorStreamer
        import threading
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=None)
        generation_errors = []
        def run_generation():
            try:
                with torch.no_grad():
                    model.generate(**generation_args, streamer=streamer)
            except Exception as exc:
                generation_errors.append(exc)
                streamer.end()
        worker = threading.Thread(target=run_generation, daemon=True)
        worker.start()
        chunks = []
        pending = ""
        stop_emitted = False
        try:
            for chunk in streamer:
                if not chunk:
                    continue
                chunks.append(chunk)
                if stream_callback is None or stop_emitted:
                    continue
                if not stop_texts:
                    stream_callback(chunk)
                    continue
                pending += chunk
                matches = [(pending.find(stop_text), stop_text) for stop_text in stop_texts if pending.find(stop_text) >= 0]
                if matches:
                    position, _stop = min(matches, key=lambda item: item[0])
                    if position:
                        stream_callback(pending[:position])
                    pending = ""
                    stop_emitted = True
                else:
                    keep = max(len(value) - 1 for value in stop_texts)
                    if len(pending) > keep:
                        safe = pending[:-keep] if keep else pending
                        if safe:
                            stream_callback(safe)
                        pending = pending[-keep:] if keep else ""
        finally:
            worker.join()
        if generation_errors:
            raise RuntimeError("יצירת התשובה בזרימה נכשלה: " + str(generation_errors[0]))
        if pending and not stop_emitted and stream_callback is not None:
            stream_callback(pending)
        answer = "".join(chunks)
        for stop_text in stop_texts:
            if stop_text in answer:
                answer = answer.split(stop_text, 1)[0]
        return answer
    with torch.no_grad():
        output = model.generate(**generation_args)
    generated = output[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    for stop_text in stop_texts:
        if stop_text in answer:
            answer = answer.split(stop_text, 1)[0]
    return answer

from pathlib import Path

def split_token_ids(token_ids, sequence_length, validation_fraction=0.1):
    """Split a token stream in order, keeping a validation tail when it is large enough."""
    values = list(token_ids)
    seq = min(max(int(sequence_length), 32), 128)
    split = int(len(values) * (1.0 - float(validation_fraction)))
    if split > seq + 2 and len(values) - split > seq + 2:
        return values[:split], values[split:], True
    return values, values, False


def _evaluate_lora(model, token_ids, sequence_length, torch):
    """Deterministic, bounded validation loss over up to eight non-overlapping windows."""
    seq = min(max(int(sequence_length), 32), 128)
    if len(token_ids) <= seq + 1:
        return None
    count = min(8, max(1, (len(token_ids) - 1) // seq))
    starts = [int(i * (len(token_ids) - seq - 1) / max(count - 1, 1)) for i in range(count)]
    batches = [torch.tensor(token_ids[pos:pos + seq], dtype=torch.long) for pos in starts]
    input_ids = torch.stack(batches)
    model.eval()
    try:
        with torch.no_grad():
            loss = model(input_ids=input_ids, labels=input_ids).loss
        return float(loss.item())
    finally:
        model.train()


def train_lora(model_id, corpus_path, adapter_name, steps=100, sequence_length=96, rank=4, stop_event=None, progress_callback=None):
    """Train a local LoRA adapter and persist train/validation metrics."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, TaskType, get_peft_model
    except Exception as exc:
        raise RuntimeError("נדרשות חבילות torch, transformers, accelerate ו-peft תואמות: " + str(exc))
    base = _folder(model_id)
    text = Path(corpus_path).read_text(encoding="utf-8", errors="replace")
    if len(text) < 100:
        raise RuntimeError("מאגר האימון קצר מדי.")
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(str(base), local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True, torch_dtype=torch.float32)
    targets = _discover_lora_target_modules(model, torch)
    if not targets:
        raise RuntimeError("לא זוהו שכבות Linear מוכרות ל-LoRA בארכיטקטורה זו.")
    rank = min(max(int(rank), 2), 16)
    config = LoraConfig(r=rank, lora_alpha=rank*2, target_modules=targets, lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, config)
    model.train()
    encoded = tokenizer(text[:2000000], return_tensors="pt", truncation=True, max_length=200000)[ "input_ids"][0].tolist()
    seq = min(max(int(sequence_length), 32), 128)
    train_ids, val_ids, has_validation = split_token_ids(encoded, seq)
    if len(train_ids) <= seq + 2:
        raise RuntimeError("לא נותרו מספיק tokens לאחר tokenization.")
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    last_loss = None
    validation_loss = None
    validation_perplexity = None
    total_steps = min(max(int(steps), 10), 500)
    safe = "".join(c for c in adapter_name if c.isalnum() or c in "-_")[:48] or "hebrew-lora"
    ADAPTERS.mkdir(parents=True, exist_ok=True)
    target = (ADAPTERS / safe).resolve()
    if target.parent != ADAPTERS.resolve() or target.exists():
        raise RuntimeError("שם המתאם אינו תקין או שכבר קיים מתאם בשם זה.")
    history_path = target.with_name(target.name + ".training-history.jsonl")
    completed = 0
    for step in range(1, total_steps + 1):
        if stop_event is not None and stop_event.is_set():
            break
        start = int(torch.randint(0, len(train_ids) - seq - 1, (1,)).item())
        batch = torch.tensor(train_ids[start:start + seq], dtype=torch.long).unsqueeze(0)
        loss = model(input_ids=batch, labels=batch).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        completed = step
        last_loss = float(loss.item())
        if step == 1 or step % 5 == 0 or step == total_steps:
            validation_loss = _evaluate_lora(model, val_ids, seq, torch) if has_validation else None
            validation_perplexity = round(__import__("math").exp(min(validation_loss, 20)), 6) if validation_loss is not None else None
            metric = {
                "step": step, "train_loss": round(last_loss, 6),
                "validation_loss": round(validation_loss, 6) if validation_loss is not None else None,
                "perplexity": validation_perplexity,
                "validation_available": has_validation,
                "timestamp": __import__("datetime").datetime.now().isoformat(timespec="seconds")
            }
            history_path.parent.mkdir(parents=True, exist_ok=True)
            with history_path.open("a", encoding="utf-8") as f:
                f.write(__import__("json").dumps(metric, ensure_ascii=False) + "\n")
            if progress_callback is not None:
                progress_callback(step, total_steps, last_loss, validation_loss, validation_perplexity)
    if completed == 0 or last_loss is None:
        raise RuntimeError("האימון נעצר לפני שבוצע צעד.")
    # Save to a temporary sibling first, so an interrupted save does not expose a partial adapter.
    import shutil
    temp_target = target.with_name(target.name + ".saving")
    if temp_target.exists():
        shutil.rmtree(temp_target)
    temp_target.mkdir(parents=True)
    model.save_pretrained(str(temp_target))
    tokenizer.save_pretrained(str(temp_target))
    metadata = {
        "base_model_name_or_path": str(base),
        "training_steps": completed,
        "final_loss": round(last_loss, 6),
        "validation_loss": round(validation_loss, 6) if validation_loss is not None else None,
        "perplexity": validation_perplexity,
        "validation_available": has_validation,
        "target_modules": targets,
        "sequence_length": seq,
        "rank": rank
    }
    (temp_target / "local-ai-studio-training.json").write_text(
        __import__("json").dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_adapter_manifest(temp_target)
    temp_target.replace(target)
    return {
        "model_id": "adapter-" + target.name, "steps": completed,
        "final_loss": round(last_loss, 6), "validation_loss": metadata["validation_loss"],
        "perplexity": validation_perplexity, "validation_available": has_validation,
        "base_model": base.name, "target_modules": targets
    }


def load_sft_records(dataset_paths):
    """Load validated conversations and preserve their source identity for splitting."""
    import json
    from dataset_tools import parse_conversation_record

    records, errors = [], []
    for source_path in dataset_paths:
        path = Path(source_path)
        if path.suffix.lower() != ".jsonl" or not path.is_file():
            continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                normalized = parse_conversation_record(item, line_no)
                source_value = item.get("source_id") or item.get("source_url") or path.name
                source = str(source_value)
                if item.get("source_url") and not item.get("source_id"):
                    from urllib.parse import urlsplit
                    parsed_source = urlsplit(source)
                    if parsed_source.scheme and parsed_source.netloc:
                        source = parsed_source.scheme + "://" + parsed_source.netloc
                records.append({"messages": normalized["messages"], "source": source})
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append({"file": path.name, "line": line_no, "error": str(exc)})
    return records, errors


def load_sft_conversations(dataset_paths):
    """Backward-compatible messages-only view of validated conversation records."""
    records, _errors = load_sft_records(dataset_paths)
    return [record["messages"] for record in records]

def _select_validation_window_indices(count, max_windows=32):
    """Choose a deterministic, evenly spaced subset of validation windows."""
    count = max(0, int(count))
    limit = max(1, int(max_windows))
    if count <= limit:
        return list(range(count))
    if limit == 1:
        return [count // 2]
    return sorted({round(index * (count - 1) / (limit - 1)) for index in range(limit)})


def _evaluate_sft_windows(model, validation_windows, torch, max_windows=32):
    """Evaluate a stable, bounded set of windows, weighted by assistant target tokens."""
    indices = _select_validation_window_indices(len(validation_windows), max_windows)
    if not indices:
        return None
    weighted_loss = 0.0
    target_tokens = 0
    model.eval()
    try:
        with torch.no_grad():
            for index in indices:
                input_values, label_values = validation_windows[index]
                count = sum(label != -100 for label in label_values)
                if count <= 0:
                    continue
                input_ids = torch.tensor(input_values, dtype=torch.long).unsqueeze(0)
                labels = torch.tensor(label_values, dtype=torch.long).unsqueeze(0)
                loss = model(input_ids=input_ids, labels=labels).loss
                weighted_loss += float(loss.item()) * count
                target_tokens += count
    finally:
        model.train()
    return weighted_loss / target_tokens if target_tokens else None


def _discover_lora_target_modules(model, torch):
    """Return supported Linear projection names present in a local causal LM."""
    supported = {
        # Llama, Mistral, Qwen, Gemma and related architectures
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        # GPT-2, GPT-J and GPT-Neo
        "c_attn", "c_proj", "q_attn",
        # GPT-NeoX, Falcon and several fused-QKV architectures
        "query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h",
        # OPT and encoder-decoder style projections
        "out_proj", "fc1", "fc2",
        # MPT and other fused projection variants
        "Wqkv", "wo", "wq", "wk", "wv",
    }
    found = {
        name.rsplit(".", 1)[-1]
        for name, layer in model.named_modules()
        if name and isinstance(layer, torch.nn.Linear)
        and name.rsplit(".", 1)[-1] in supported
    }
    return sorted(found)


def train_lora_sft(model_id, dataset_paths, adapter_name, steps=100, sequence_length=96, rank=4, stop_event=None, progress_callback=None):
    """Supervised fine-tuning: only assistant content contributes to the loss."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, TaskType, get_peft_model
    except Exception as exc:
        raise RuntimeError("נדרשות חבילות torch, transformers, accelerate ו-peft תואמות: " + str(exc))
    records, dataset_errors = load_sft_records(dataset_paths)
    if len(records) < 2:
        detail = f" נמצאו גם {len(dataset_errors)} שורות לא תקינות." if dataset_errors else ""
        raise RuntimeError("לא נמצאו לפחות שתי שיחות תקינות בקובצי JSONL עם הודעות user ו-assistant." + detail)
    from dataset_tools import stable_source_split
    source_names = {record["source"] for record in records}
    if len(source_names) > 1:
        split_records = stable_source_split(records, validation_fraction=0.1, test_fraction=0.0)
        train_records = split_records["train"]
        val_records = split_records["validation"]
        split_strategy = "source"
    else:
        # When every row comes from one file and has no source metadata, use a
        # deterministic content-hash split rather than claiming source isolation.
        import hashlib
        ordered = sorted(records, key=lambda row: hashlib.sha256(
            json.dumps(row["messages"], ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest())
        validation_count = max(1, int(len(ordered) * 0.1))
        train_records, val_records = ordered[:-validation_count], ordered[-validation_count:]
        split_strategy = "conversation_hash_fallback"
    conversations = [record["messages"] for record in train_records]
    validation_conversations = [record["messages"] for record in val_records]
    if not conversations:
        raise RuntimeError("לא נותרו שיחות בקבוצת האימון לאחר חלוקת הנתונים.")
    base = _folder(model_id)
    # Release previously cached inference models before allocating a training model.
    with LOCK:
        stale_models = list(CACHE.values())
        CACHE.clear()
    del stale_models
    import gc
    gc.collect()
    enforce_memory_preflight(base, training=True)
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(str(base), local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True, torch_dtype=torch.float32)
    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "c_attn", "c_proj", "query_key_value", "dense"}
    targets = sorted({name.rsplit(".", 1)[-1] for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear) and name.rsplit(".", 1)[-1] in suffixes})
    if not targets:
        raise RuntimeError("לא זוהו שכבות Linear מוכרות ל-LoRA בארכיטקטורה זו.")
    rank = min(max(int(rank), 2), 16)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank*2, target_modules=targets, lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM))
    seq = min(max(int(sequence_length), 32), 128)
    eos = tokenizer.eos_token_id
    def encode_conversation(messages):
        # Prefer the model's own chat template and its assistant-token mask.
        # Some older/custom templates do not expose generation spans; those use
        # the explicit role-prefix fallback below.
        if getattr(tokenizer, "chat_template", None):
            try:
                packed = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=False,
                    return_dict=True, return_assistant_tokens_mask=True
                )
                ids = packed["input_ids"]
                assistant_mask = packed.get("assistant_masks")
                if hasattr(ids, "tolist"):
                    ids = ids.tolist()
                if hasattr(assistant_mask, "tolist"):
                    assistant_mask = assistant_mask.tolist()
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                if assistant_mask and isinstance(assistant_mask[0], list):
                    assistant_mask = assistant_mask[0]
                if assistant_mask and len(ids) == len(assistant_mask) and any(assistant_mask):
                    labels = [int(token) if bool(is_assistant) else -100
                              for token, is_assistant in zip(ids, assistant_mask)]
                    return list(ids), labels
            except Exception:
                pass
        ids, labels = [], []
        for msg in messages:
            role = msg["role"]
            prefix = tokenizer.encode(role + ": ", add_special_tokens=False)
            body = tokenizer.encode(msg["content"], add_special_tokens=False)
            ids.extend(prefix)
            labels.extend([-100] * len(prefix))
            ids.extend(body)
            labels.extend(body if role == "assistant" else [-100] * len(body))
            if eos is not None:
                ids.append(eos)
                labels.append(eos if role == "assistant" else -100)
        return ids, labels
    train_conversations = conversations
    val_conversations = validation_conversations
    def windows(items):
        result = []
        stride = max(16, seq // 2)
        for messages in items:
            ids, labels = encode_conversation(messages)
            if len(ids) < 2:
                continue
            for start in range(0, max(1, len(ids) - 1), stride):
                x = ids[start:start + seq]
                y = labels[start:start + seq]
                if len(x) >= 2 and any(v != -100 for v in y[1:]):
                    result.append((x, y))
                if start + seq >= len(ids):
                    break
        return result
    train_windows = windows(train_conversations)
    val_windows = windows(val_conversations)
    if not train_windows:
        raise RuntimeError("לא נמצאו חלונות אימון שבהם יש תוכן של תשובות assistant.")
    device = torch.device("cpu")
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    total_steps = min(max(int(steps), 10), 500)
    safe = "".join(ch for ch in adapter_name if ch.isalnum() or ch in "-_")[:48] or "hebrew-sft"
    ADAPTERS.mkdir(parents=True, exist_ok=True)
    target = (ADAPTERS / safe).resolve()
    if target.parent != ADAPTERS.resolve() or target.exists():
        raise RuntimeError("שם המתאם אינו תקין או שכבר קיים מתאם בשם זה.")
    history_path = target.with_name(target.name + ".training-history.jsonl")
    import random, math, datetime, json
    last_loss = validation_loss = None
    completed = 0
    model.train()
    for step in range(1, total_steps + 1):
        if stop_event is not None and stop_event.is_set():
            break
        batch_x, batch_y = random.choice(train_windows)
        input_ids = torch.tensor(batch_x, dtype=torch.long, device=device).unsqueeze(0)
        labels = torch.tensor(batch_y, dtype=torch.long, device=device).unsqueeze(0)
        loss = model(input_ids=input_ids, labels=labels).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        completed = step
        last_loss = float(loss.item())
        if step == 1 or step % 5 == 0 or step == total_steps:
            if val_windows:
                validation_loss = _evaluate_sft_windows(model, val_windows, torch)
            metric = {"step": step, "train_loss": round(last_loss, 6), "validation_loss": round(validation_loss, 6) if validation_loss is not None else None, "timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "objective": "assistant_tokens_only"}
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metric, ensure_ascii=False) + "\n")
            if progress_callback:
                progress_callback(step, total_steps, last_loss, validation_loss, math.exp(min(validation_loss, 20)) if validation_loss is not None else None)
    if completed == 0:
        raise RuntimeError("האימון נעצר לפני שבוצע צעד.")
    import shutil
    temp_target = target.with_name(target.name + ".saving")
    if temp_target.exists():
        shutil.rmtree(temp_target)
    temp_target.mkdir(parents=True)
    model.save_pretrained(str(temp_target))
    tokenizer.save_pretrained(str(temp_target))
    validation_perplexity = math.exp(min(validation_loss, 20)) if validation_loss is not None else None
    metadata = {"base_model_name_or_path": str(base), "version": 1, "training_steps": completed, "final_loss": round(last_loss, 6) if last_loss is not None else None, "objective": "assistant_tokens_only", "conversations": len(records), "train_conversations": len(train_conversations), "validation_conversations": len(val_conversations), "split_strategy": split_strategy, "dataset_errors": len(dataset_errors), "train_windows": len(train_windows), "validation_windows": len(val_windows), "validation_loss": round(validation_loss, 6) if validation_loss is not None else None, "perplexity": round(validation_perplexity, 6) if validation_perplexity is not None else None, "target_modules": targets, "sequence_length": seq, "rank": rank}
    (temp_target / "local-ai-studio-training.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_adapter_manifest(temp_target)
    temp_target.replace(target)
    return {"model_id": "adapter-" + target.name, "steps": completed, "final_loss": round(last_loss, 6), "validation_loss": metadata["validation_loss"], "perplexity": round(validation_perplexity, 6) if validation_perplexity is not None else None, "validation_available": bool(val_windows), "base_model": base.name, "objective": "assistant_tokens_only", "conversations": len(records), "split_strategy": split_strategy, "dataset_errors": len(dataset_errors)}
