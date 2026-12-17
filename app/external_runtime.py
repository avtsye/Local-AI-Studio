"""Offline-only Hugging Face Transformers runtime for local causal language models."""
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parent.parent
PRETRAINED = ROOT / "models" / "pretrained"
ADAPTERS = ROOT / "models" / "adapters"
CACHE = {}
LOCK = threading.Lock()

def dependencies():
    try:
        import torch
        import transformers
        return {"available": True, "torch": torch.__version__, "transformers": transformers.__version__}
    except Exception as exc:
        return {"available": False, "error": str(exc)}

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
    ADAPTERS.mkdir(parents=True, exist_ok=True)
    for folder in sorted(ADAPTERS.iterdir()):
        if folder.is_dir() and (folder / "adapter_config.json").is_file():
            items.append({"model_id": "adapter-" + folder.name, "base_model": "LoRA adapter", "architecture": "Transformers-LoRA", "language": "unknown", "training_steps": 0, "final_loss": None, "config": {}})
    return items

def _folder(model_id):
    name = model_id.removeprefix("external-")
    folder = (PRETRAINED / name).resolve()
    if folder.parent != PRETRAINED.resolve() or not (folder / "config.json").is_file():
        raise RuntimeError("המודל החיצוני לא נמצא תחת models/pretrained או שחסר config.json.")
    return folder

def generate(model_id, prompt, max_tokens=160, temperature=0.8, top_p=0.9):
    adapter_mode = str(model_id).startswith("adapter-")
    if adapter_mode:
        adapter_name = str(model_id).removeprefix("adapter-")
        folder = (ADAPTERS / adapter_name).resolve()
        if folder.parent != ADAPTERS.resolve() or not (folder / "adapter_config.json").is_file():
            raise RuntimeError("מתאם LoRA לא נמצא או אינו תקין.")
        import json
        adapter_info = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        base_folder = Path(adapter_info.get("base_model_name_or_path", "")).resolve()
        if base_folder.parent != PRETRAINED.resolve() or not (base_folder / "config.json").is_file():
            raise RuntimeError("מודל הבסיס של מתאם LoRA אינו נמצא בתיקיית models/pretrained.")
    else:
        folder = _folder(model_id)
        base_folder = folder
    key = str(folder)
    with LOCK:
        cached = CACHE.get(key)
    if cached is None:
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
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=min(max(int(max_tokens), 1), 256),
            do_sample=True, temperature=min(max(float(temperature), 0.1), 2.0),
            top_p=min(max(float(top_p), 0.05), 1.0),
            pad_token_id=tokenizer.eos_token_id
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)

from pathlib import Path

def train_lora(model_id, corpus_path, adapter_name, steps=100, sequence_length=96, rank=4, stop_event=None, progress_callback=None):
    """Train a small LoRA adapter using local-only Transformers and PEFT."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, TaskType, get_peft_model
    except Exception as exc:
        raise RuntimeError("נדרשות חבילות torch, transformers ו-peft: " + str(exc))
    base = _folder(model_id)
    text = Path(corpus_path).read_text(encoding="utf-8", errors="replace")
    if len(text) < 100:
        raise RuntimeError("מאגר האימון קצר מדי.")
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(str(base), local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True, torch_dtype=torch.float32)
    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "c_attn", "c_proj", "query_key_value", "dense"}
    targets = sorted({name.rsplit(".", 1)[-1] for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear) and name.rsplit(".", 1)[-1] in suffixes})
    if not targets:
        raise RuntimeError("לא זוהו שכבות Linear מוכרות ל-LoRA בארכיטקטורה זו.")
    rank = min(max(int(rank), 2), 16)
    config = LoraConfig(r=rank, lora_alpha=rank*2, target_modules=targets, lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, config)
    model.train()
    encoded = tokenizer(text[:2000000], return_tensors="pt", truncation=True, max_length=200000)["input_ids"][0]
    seq = min(max(int(sequence_length), 32), 128)
    if len(encoded) <= seq + 2:
        raise RuntimeError("לא נותרו מספיק tokens לאחר tokenization.")
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    last_loss = None
    total_steps = min(max(int(steps), 10), 500)
    for step in range(1, total_steps + 1):
        if stop_event is not None and stop_event.is_set():
            break
        start = int(torch.randint(0, len(encoded) - seq - 1, (1,)).item())
        batch = encoded[start:start+seq].unsqueeze(0)
        loss = model(input_ids=batch, labels=batch).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        last_loss = float(loss.item())
        if progress_callback is not None and (step == 1 or step % 5 == 0 or step == total_steps):
            progress_callback(step, total_steps, last_loss)
    if last_loss is None:
        raise RuntimeError("האימון נעצר לפני שבוצע צעד.")
    ADAPTERS.mkdir(parents=True, exist_ok=True)
    safe = "".join(c for c in adapter_name if c.isalnum() or c in "-_")[:48] or "hebrew-lora"
    target = (ADAPTERS / safe).resolve()
    if target.parent != ADAPTERS.resolve():
        raise RuntimeError("שם מתאם לא תקין.")
    target.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(str(target))
    tokenizer.save_pretrained(str(target))
    return {"model_id": "adapter-" + target.name, "steps": step, "final_loss": round(last_loss, 6), "base_model": base.name, "target_modules": targets}
