"""Offline-only Hugging Face Transformers runtime for local causal language models."""
from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parent.parent
PRETRAINED = ROOT / "models" / "pretrained"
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
    return items

def _folder(model_id):
    name = model_id.removeprefix("external-")
    folder = (PRETRAINED / name).resolve()
    if folder.parent != PRETRAINED.resolve() or not (folder / "config.json").is_file():
        raise RuntimeError("המודל החיצוני לא נמצא תחת models/pretrained או שחסר config.json.")
    return folder

def generate(model_id, prompt, max_tokens=160, temperature=0.8, top_p=0.9):
    folder = _folder(model_id)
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
            tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(
                str(folder), local_files_only=True, trust_remote_code=False,
                low_cpu_mem_usage=True, torch_dtype=torch.float32
            )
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
