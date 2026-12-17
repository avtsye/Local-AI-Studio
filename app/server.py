from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import json, urllib.parse, datetime, sys, threading, csv, io, re, traceback, random, zipfile, math, hashlib, shutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import tokenizer as bpe
import external_runtime
import diagnostics
import evaluation
import crawler
import dataset_tools
DATASETS = ROOT / "data" / "datasets"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
CHATS = ROOT / "chats"
EVALUATIONS = ROOT / "evaluations"
for folder in (DATASETS, PROCESSED, MODELS, LOGS, CHATS, EVALUATIONS):
    folder.mkdir(parents=True, exist_ok=True)
HOST, PORT = "127.0.0.1", 8765
INDEX = ROOT / "app" / "index.html"
MAX_UPLOAD = 12 * 1024 * 1024
TRAIN_LOCK = threading.Lock()
STOP_EVENT = threading.Event()
TRAIN_STATE = {"running": False, "status": "idle", "message": "טרם הופעל אימון", "step": 0, "max_steps": 0, "loss": None, "validation_loss": None, "perplexity": None, "model_id": None}
MODEL_CACHE = {}
EVALUATION_LOCK = threading.Lock()
EVALUATION_STATE = {"running": False, "status": "idle", "message": "טרם הופעלה בדיקה", "report": None, "error": None, "model_id": None}
CRAWL_LOCK = threading.Lock()
CRAWL_STATE = {"running": False, "status": "idle", "message": "טרם הופעלה סריקה", "pages": 0, "max_pages": 0, "dataset": None, "error": None}

def dataset_files():
    return sorted(p for p in DATASETS.iterdir() if p.is_file() and p.suffix.lower() in (".txt", ".csv", ".jsonl"))

def model_dirs():
    return sorted(p for p in MODELS.iterdir() if p.is_dir())

def conversation_file(model_id, conversation_id):
    model_key = safe_name(model_id)
    conversation_key = "".join(ch for ch in str(conversation_id) if ch.isalnum() or ch in "-_")[:64]
    if not conversation_key:
        conversation_key = "default"
    folder = CHATS / model_key
    folder.mkdir(parents=True, exist_ok=True)
    return folder / (conversation_key + ".jsonl")


def legacy_chat_file(model_id):
    return CHATS / (safe_name(model_id) + ".jsonl")



def safe_name(value):
    value = "".join(c for c in str(value) if c.isalnum() or c in "-_ ").strip()
    return (value[:48] or "model").replace(" ", "-")

def extract_text(raw, fmt):
    if fmt == "csv":
        rows = csv.DictReader(io.StringIO(raw))
        out = []
        for row in rows:
            vals = [str(v).strip() for v in row.values() if v and str(v).strip()]
            if vals:
                out.append(" ".join(vals))
        return "\n".join(out)
    if fmt == "jsonl":
        out = []
        for line_no, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"שגיאת JSONL בשורה {line_no}: {exc.msg}")
            if isinstance(item, dict):
                messages = item.get("messages")
                if isinstance(messages, list):
                    turns = []
                    for message in messages:
                        if isinstance(message, dict):
                            role = str(message.get("role", "user")).strip().lower()
                            content = message.get("content", "")
                            if isinstance(content, str) and content.strip():
                                turns.append(f"{role}: {content.strip()}")
                    if turns:
                        out.append("\n".join(turns))
                        continue
                value = item.get("text", item.get("content", item.get("prompt", "")))
                if not value:
                    value = " ".join(str(v) for v in item.values() if isinstance(v, (str, int, float)))
                out.append(str(value))
            elif isinstance(item, str):
                out.append(item)
        return "\n".join(out)
    return raw

def write_model_manifest(folder):
    """Create a SHA-256 manifest for a native model bundle."""
    folder = Path(folder)
    files = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.name not in {"manifest.json", "manifest.json.saving"}:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            files[path.name] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
    manifest = {"schema_version": 1, "model_id": folder.name, "files": files}
    target = folder / "manifest.json"
    temporary = target.with_name(target.name + ".saving")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)
    return manifest


def verify_model_manifest(folder):
    """Verify file hashes when a manifest exists; keep legacy models loadable."""
    folder = Path(folder)
    path = folder / "manifest.json"
    if not path.is_file():
        return {"verified": False, "legacy": True}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name, expected in manifest.get("files", {}).items():
        candidate = (folder / name).resolve()
        if candidate.parent != folder.resolve() or not candidate.is_file():
            raise RuntimeError("קובץ חסר או נתיב לא תקין במניפסט המודל.")
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected.get("sha256") or candidate.stat().st_size != expected.get("bytes"):
            raise RuntimeError(f"אימות שלמות המודל נכשל בקובץ {name}.")
    return {"verified": True, "legacy": False}


def atomic_torch_save(torch, payload, target):
    """Write checkpoints through a sibling temporary file and atomic replace."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".saving")
    try:
        torch.save(payload, temporary)
        # Replacing within the same directory is atomic on supported local filesystems.
        # Avoid re-loading the checkpoint here: duplicating a model in RAM is unsafe
        # on the target 8GB machine.
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()


def get_torch():
    try:
        import torch
        return torch
    except Exception:
        return None

def status_payload():
    files = dataset_files()
    total_chars = sum(len(p.read_text(encoding="utf-8", errors="replace")) for p in files)
    torch = get_torch()
    hardware = diagnostics.collect(ROOT)
    memory = {
        "available_mb": hardware["memory_available_mb"],
        "total_mb": hardware["memory_total_mb"],
    }
    return {
        "app_version": "0.8.0", "python": sys.version.split()[0],
        "host": HOST, "port": PORT, "offline_mode": True,
        "dataset_files": len(files), "dataset_characters": total_chars,
        "torch": {"available": torch is not None, "version": getattr(torch, "__version__", None) if torch else None},
        "external_dependencies": external_runtime.dependencies(),
        "memory": memory, "hardware": hardware, "models": len(model_dirs()),
        "training": dict(TRAIN_STATE)
    }

def _dataset_records(path):
    """Yield (source identity, text) records without discarding crawler provenance."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        for line_no, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"שגיאת JSONL בשורה {line_no} בקובץ {path.name}: {exc.msg}")
            if isinstance(item, dict):
                source_value = item.get("source_id") or item.get("source_url") or path.name
                source = str(source_value)
                if item.get("source_url") and not item.get("source_id"):
                    parsed_source = urllib.parse.urlsplit(source)
                    if parsed_source.scheme and parsed_source.netloc:
                        source = parsed_source.scheme + "://" + parsed_source.netloc
                messages = item.get("messages")
                if isinstance(messages, list):
                    turns = []
                    for message in messages:
                        if isinstance(message, dict) and isinstance(message.get("content"), str) and message["content"].strip():
                            turns.append(str(message.get("role", "user")) + ": " + message["content"].strip())
                    text = "\n".join(turns)
                else:
                    text = item.get("text", item.get("content", item.get("prompt", "")))
                if text:
                    yield source, str(text)
            elif isinstance(item, str) and item.strip():
                yield path.name, item
    elif suffix == ".csv":
        rows = csv.DictReader(io.StringIO(raw))
        for row in rows:
            source = str(row.get("source_url") or row.get("source_id") or path.name)
            values = [str(value).strip() for key, value in row.items() if value and key not in {"source_url", "source_id"}]
            if values:
                yield source, " ".join(values)
    else:
        yield path.name, raw


def prepare_corpus():
    seen, records = set(), []
    for path in dataset_files():
        for source, raw_text in _dataset_records(path):
            for paragraph in re.split(r"\n\s*\n", raw_text):
                text = re.sub(r"\s+", " ", paragraph).strip()
                if len(text) < 2:
                    continue
                key = text.casefold()
                if key not in seen:
                    seen.add(key)
                    records.append({"source": source, "text": text})

    if not records:
        raise ValueError("לא נמצאו פסקאות טקסט תקינות במאגרי הנתונים.")
    sources = {item["source"] for item in records}
    if len(sources) > 1:
        split = dataset_tools.stable_source_split(records, validation_fraction=0.1, test_fraction=0.05 if len(sources) >= 3 else 0.0)
        train_records, validation_records, test_records = split["train"], split["validation"], split["test"]
    else:
        # Single-file fallback: deterministic paragraph hashing; this is not
        # source-isolated, and the metadata reports that distinction.
        ordered = sorted(records, key=lambda item: hashlib.sha256(item["text"].encode("utf-8")).hexdigest())
        validation_count = max(1, int(len(ordered) * 0.1)) if len(ordered) >= 2 else 0
        test_count = max(1, int(len(ordered) * 0.05)) if len(ordered) >= 20 else 0
        if validation_count + test_count >= len(ordered):
            test_count = 0
        train_end = len(ordered) - validation_count - test_count
        train_records = ordered[:train_end]
        validation_records = ordered[train_end:train_end + validation_count]
        test_records = ordered[train_end + validation_count:]
    if not train_records:
        train_records, validation_records = records, []
    split_strategy = "source" if len(sources) > 1 else "paragraph_hash_fallback"

    def write_text(name, items):
        target = PROCESSED / name
        temporary = target.with_name(target.name + ".saving")
        temporary.write_text("\n\n".join(item["text"] for item in items), encoding="utf-8")
        temporary.replace(target)
        return target

    train_path = write_text("corpus.txt", train_records)
    validation_path = write_text("corpus-validation.txt", validation_records)
    test_path = write_text("corpus-test.txt", test_records)
    summary = {
        "documents": len(dataset_files()), "unique_paragraphs": len(records),
        "train_paragraphs": len(train_records), "validation_paragraphs": len(validation_records),
        "test_paragraphs": len(test_records), "split_strategy": split_strategy,
        "characters": sum(len(item["text"]) for item in train_records),
        "bytes": train_path.stat().st_size,
        "corpus_path": str(train_path.relative_to(ROOT)),
        "validation_path": str(validation_path.relative_to(ROOT)),
        "test_path": str(test_path.relative_to(ROOT)),
    }
    split_meta = PROCESSED / "corpus-split.json"
    temporary_meta = split_meta.with_name(split_meta.name + ".saving")
    temporary_meta.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_meta.replace(split_meta)
    return summary

def train_worker(config):
    global TRAIN_STATE
    def stage(message):
        with TRAIN_LOCK:
            TRAIN_STATE.update({"message": message, "phase_updated": datetime.datetime.now().isoformat(timespec="seconds")})
        print("[Local AI Studio] " + message, flush=True)
    try:
        stage("שלב 1/6: טוען את מאגר האימון…")
        torch = get_torch()
        if torch is None:
            raise RuntimeError("PyTorch אינו מותקן. יש להתקין חבילת PyTorch מתאימה במצב לא מקוון.")
        torch.set_num_threads(max(1, min(4, (torch.get_num_threads() or 1))))
        corpus_path = PROCESSED / "corpus.txt"
        validation_path = PROCESSED / "corpus-validation.txt"
        if not corpus_path.exists() or not validation_path.exists():
            stage("שלב 2/6: יוצר מאגרי אימון ואימות לפי מקור…")
            prepare_corpus()
        text = corpus_path.read_text(encoding="utf-8")
        validation_text = validation_path.read_text(encoding="utf-8") if validation_path.exists() else ""
        split_meta_path = PROCESSED / "corpus-split.json"
        dataset_split = json.loads(split_meta_path.read_text(encoding="utf-8")) if split_meta_path.is_file() else {}
        if len(text) < 300:
            raise RuntimeError("נדרשים לפחות 300 תווים במאגר כדי להתחיל ניסוי אימון.")
        stage(f"שלב 3/6: בונה Tokenizer מתוך {len(text):,} תווים…")
        def tokenizer_progress(done, total):
            if done == total or done % 32 == 0:
                stage(f"שלב 3/6: בניית Tokenizer — {done}/{total} מיזוגים")
        tokenizer = bpe.train(text, int(config.get("vocab_size", 512)), tokenizer_progress)
        vocab = tokenizer["vocab"]
        stage("שלב 4/6: ממיר את הטקסט למספרים (Token IDs)…")
        def encode_progress(done, total):
            if done == total or done % 32 == 0:
                stage(f"שלב 4/6: המרת הטקסט — {done}/{total}")
        encoded = bpe.encode(text, tokenizer, encode_progress)
        validation_encoded = bpe.encode(validation_text, tokenizer) if len(validation_text) >= 2 else []
        stage("שלב 5/6: מכין את המודל והנתונים לאימון…")
        data = torch.tensor(encoded, dtype=torch.long)
        validation_data = torch.tensor(validation_encoded, dtype=torch.long) if validation_encoded else data
        block = min(int(config.get("block_size", 64)), 128, len(data) - 2)
        batch = min(int(config.get("batch_size", 8)), 16)
        steps = min(max(int(config.get("max_steps", 100)), 10), 2000)
        width = min(max(int(config.get("embedding_dim", 64)), 32), 128)
        heads = 4 if width % 4 == 0 else 2
        layers = min(max(int(config.get("layers", 2)), 1), 3)
        model_id = safe_name(config.get("model_name", "hebrew-scratch")) + "-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        outdir = MODELS / model_id
        outdir.mkdir(parents=True, exist_ok=False)
        history_path = outdir / "training-history.jsonl"
        class TinyGPT(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.token = torch.nn.Embedding(len(vocab), width)
                self.position = torch.nn.Embedding(block, width)
                layer = torch.nn.TransformerEncoderLayer(d_model=width, nhead=heads, dim_feedforward=width*4, batch_first=True, dropout=0.0, activation="gelu")
                self.blocks = torch.nn.TransformerEncoder(layer, num_layers=layers)
                self.norm = torch.nn.LayerNorm(width)
                self.head = torch.nn.Linear(width, len(vocab))
            def forward(self, idx, targets=None):
                b, t = idx.shape
                pos = torch.arange(t, device=idx.device)
                x = self.token(idx) + self.position(pos)[None, :, :]
                mask = torch.triu(torch.ones(t, t, device=idx.device, dtype=torch.bool), diagonal=1)
                x = self.blocks(x, mask=mask)
                logits = self.head(self.norm(x))
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, len(vocab)), targets.reshape(-1)) if targets is not None else None
                return logits, loss
        model = TinyGPT()
        stage("שלב 6/6: המודל מוכן; מתחיל אימון…")
        resume_id = config.get("resume_model")
        checkpoint = None
        if resume_id:
            resume_path = (MODELS / safe_name(resume_id) / "checkpoint.pt")
            if not resume_path.exists():
                raise RuntimeError("לא נמצא checkpoint למודל שנבחר להמשך אימון.")
            checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
            if checkpoint.get("tokenizer") != tokenizer or checkpoint.get("config", {}).get("embedding_dim") != width or checkpoint.get("config", {}).get("block_size") != block or checkpoint.get("config", {}).get("layers") != layers:
                raise RuntimeError("המשך אימון דורש מאגר תווים והגדרות ארכיטקטורה זהים למודל המקורי.")
            model.load_state_dict(checkpoint["state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 0.0005)))
        if checkpoint and checkpoint.get("optimizer_state"):
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_step = int(checkpoint.get("global_step", 0)) if checkpoint else 0
        train_data = data
        val_data = validation_data if len(validation_data) > block + 2 else train_data
        def sample(source):
            ix = torch.randint(0, len(source) - block - 1, (batch,))
            x = torch.stack([source[i:i+block] for i in ix])
            y = torch.stack([source[i+1:i+block+1] for i in ix])
            return x, y
        model.train()
        completed_steps = 0
        for step in range(1, steps + 1):
            if step == 1:
                stage(f"האימון התחיל: צעד 1 מתוך {steps}")
            if STOP_EVENT.is_set():
                break
            xb, yb = sample(train_data)
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            completed_steps = step
            global_step = start_step + step
            validation_loss = None
            if step % 10 == 0 or step == 1 or step == steps:
                model.eval()
                with torch.no_grad():
                    vx, vy = sample(val_data)
                    _, vloss = model(vx, vy)
                    validation_loss = round(float(vloss.item()), 4)
                    validation_perplexity = round(math.exp(min(float(vloss.item()), 20)), 4)
                model.train()
                metric = {"step": start_step + step, "train_loss": round(float(loss.item()), 6), "validation_loss": validation_loss, "perplexity": validation_perplexity, "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}
                with history_path.open("a", encoding="utf-8") as history_file:
                    history_file.write(json.dumps(metric, ensure_ascii=False) + "\n")
                with TRAIN_LOCK:
                    TRAIN_STATE.update({"step": step, "loss": metric["train_loss"], "validation_loss": validation_loss, "perplexity": validation_perplexity, "message": f"מאמן מודל זעיר: שלב {step} מתוך {steps}", "model_id": model_id})
            if step % 50 == 0 or step == steps or STOP_EVENT.is_set():
                atomic_torch_save(torch, {"state_dict": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                            "global_step": global_step, "tokenizer": tokenizer,
                            "config": {"embedding_dim": width, "block_size": block, "layers": layers, "heads": heads, "model_name": model_id},
                            "vocab_size": len(vocab)}, outdir / "checkpoint.pt")
        model.eval()
        if completed_steps == 0:
            raise RuntimeError("האימון נעצר לפני שבוצע צעד אימון כלשהו.")
        atomic_torch_save(torch, {"state_dict": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "global_step": start_step + completed_steps, "tokenizer": tokenizer,
                    "config": {"embedding_dim": width, "block_size": block, "layers": layers, "heads": heads, "model_name": model_id},
                    "vocab_size": len(vocab)}, outdir / "checkpoint.pt")
        bpe.save(tokenizer, outdir / "tokenizer.json")
        (outdir / "model.json").write_text(json.dumps({"model_id": model_id, "architecture": "TinyGPT-BPE", "language": "hebrew", "version": 1, "parent_model": resume_id, "created": datetime.datetime.now().isoformat(timespec="seconds"), "training_steps": start_step + completed_steps, "final_loss": float(loss.item()), "validation_loss": validation_loss, "perplexity": validation_perplexity, "dataset_split": dataset_split, "config": {"embedding_dim": width, "block_size": block, "layers": layers}, "warning": "Experimental tiny model; not a production assistant."}, ensure_ascii=False, indent=2), encoding="utf-8")
        write_model_manifest(outdir)
        stopped = STOP_EVENT.is_set()
        with TRAIN_LOCK:
            TRAIN_STATE.update({"running": False, "status": "stopped" if stopped else "completed", "message": "האימון נעצר ונשמר checkpoint שניתן להמשיך ממנו." if stopped else "האימון הסתיים ונשמר checkpoint.", "step": completed_steps, "model_id": model_id, "loss": round(float(loss.item()), 4), "validation_loss": validation_loss, "perplexity": validation_perplexity})
    except Exception as exc:
        with TRAIN_LOCK:
            TRAIN_STATE.update({"running": False, "status": "error", "message": str(exc)})
        (LOGS / "training-error.log").write_text(traceback.format_exc(), encoding="utf-8")

def crawl_worker(config):
    try:
        def progress(count, total, url):
            with CRAWL_LOCK:
                CRAWL_STATE.update({
                    "pages": count, "max_pages": total,
                    "message": f"נאספו {count} מתוך עד {total} עמודים: {url[:100]}"
                })
        result = crawler.crawl_site(
            config["url"], max_pages=config["max_pages"],
            max_depth=config["max_depth"], delay_seconds=config["delay_seconds"],
            timeout=config["timeout"], progress=progress
        )
        if not result["pages"]:
            raise RuntimeError("לא נאסף טקסט שמיש. בדוק robots.txt, עומק סריקה וכתובת האתר.")
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        import hashlib
        host_key = hashlib.sha256(result["start_url"].encode("utf-8")).hexdigest()[:10]
        filename = f"site-{host_key}-{stamp}.jsonl"
        target = DATASETS / filename
        temporary = target.with_name(target.name + ".saving")
        with temporary.open("w", encoding="utf-8") as handle:
            for page in result["pages"]:
                row = {
                    "text": page["text"], "source_url": page["url"],
                    "title": page["title"], "depth": page["depth"],
                    "collected_at": datetime.datetime.now().isoformat(timespec="seconds")
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(target)
        with CRAWL_LOCK:
            CRAWL_STATE.update({
                "running": False, "status": "completed",
                "message": f"הסריקה הסתיימה: {len(result['pages'])} עמודים נשמרו.",
                "pages": len(result["pages"]), "dataset": filename,
                "skipped": len(result["skipped"]), "error": None
            })
    except Exception as exc:
        with CRAWL_LOCK:
            CRAWL_STATE.update({"running": False, "status": "error", "message": str(exc), "error": str(exc), "model_id": None})


def evaluation_worker(config):
    global EVALUATION_STATE
    try:
        report = evaluation.run_evaluation(
            config["model_id"], config["records"], generate,
            max_tokens=config.get("max_tokens", 96),
            temperature=config.get("temperature", 0.2),
            top_p=config.get("top_p", 0.9),
        )
        report["summary"]["invalid_dataset_rows"] = len(config.get("dataset_errors", []))
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = safe_name(config["model_id"]) + "-" + stamp + ".json"
        target = EVALUATIONS / filename
        temporary = target.with_name(target.name + ".saving")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)
        with EVALUATION_LOCK:
            EVALUATION_STATE.update({
                "running": False, "status": "completed",
                "message": f"הבדיקה הסתיימה: {report['summary']['examples']} דוגמאות.",
                "report": filename, "summary": report["summary"], "error": None, "model_id": None,
            })
    except Exception as exc:
        with EVALUATION_LOCK:
            EVALUATION_STATE.update({"running": False, "status": "error", "message": str(exc), "error": str(exc), "model_id": None})


def lora_worker(config):
    try:
        corpus_path = PROCESSED / "corpus.txt"
        if not corpus_path.exists():
            prepare_corpus()
        def progress(step, total, loss, validation_loss, perplexity):
            with TRAIN_LOCK:
                TRAIN_STATE.update({
                    "step": step, "max_steps": total, "loss": round(loss, 6),
                    "validation_loss": round(validation_loss, 6) if validation_loss is not None else None,
                    "perplexity": perplexity,
                    "message": f"אימון שיחה SFT: צעד {step} מתוך {total}"
                })
        conversation_files = [str(path) for path in dataset_files() if path.suffix.lower() == ".jsonl"]
        result = external_runtime.train_lora_sft(
            str(config.get("base_model", "")), conversation_files,
            str(config.get("adapter_name", "hebrew-sft")),
            config.get("max_steps", 100), config.get("sequence_length", 96),
            config.get("rank", 4), STOP_EVENT, progress
        )
        with TRAIN_LOCK:
            stopped = STOP_EVENT.is_set()
            TRAIN_STATE.update({"running": False, "status": "stopped" if stopped else "completed", "message": "אימון SFT נעצר ונשמר מתאם." if stopped else "אימון שיחה SFT הסתיים ונשמר מתאם מקומי.", "step": result["steps"], "model_id": result["model_id"], "loss": result["final_loss"], "validation_loss": result["validation_loss"], "perplexity": result["perplexity"]})
    except Exception as exc:
        with TRAIN_LOCK:
            TRAIN_STATE.update({"running": False, "status": "error", "message": str(exc)})
        (LOGS / "lora-error.log").write_text(traceback.format_exc(), encoding="utf-8")

def load_model(model_id):
    torch = get_torch()
    if torch is None:
        raise RuntimeError("PyTorch אינו מותקן.")
    folder = MODELS / safe_name(model_id)
    checkpoint_path = folder / "checkpoint.pt"
    if not checkpoint_path.exists():
        raise RuntimeError("לא נמצא checkpoint למודל.")
    verify_model_manifest(folder)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = ckpt.get("tokenizer")
    legacy_chars = ckpt.get("chars")
    if tokenizer is None and legacy_chars is None:
        raise RuntimeError("קובץ המודל אינו מכיל tokenizer מוכר.")
    vocab = tokenizer["vocab"] if tokenizer else legacy_chars
    cfg = ckpt["config"]
    width, block, layers, heads = cfg["embedding_dim"], cfg["block_size"], cfg["layers"], cfg["heads"]
    class TinyGPT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.token = torch.nn.Embedding(len(vocab), width)
            self.position = torch.nn.Embedding(block, width)
            layer = torch.nn.TransformerEncoderLayer(d_model=width, nhead=heads, dim_feedforward=width*4, batch_first=True, dropout=0.0, activation="gelu")
            self.blocks = torch.nn.TransformerEncoder(layer, num_layers=layers)
            self.norm = torch.nn.LayerNorm(width)
            self.head = torch.nn.Linear(width, len(vocab))
        def forward(self, idx):
            b, t = idx.shape
            pos = torch.arange(t, device=idx.device)
            x = self.token(idx) + self.position(pos)[None, :, :]
            mask = torch.triu(torch.ones(t, t, device=idx.device, dtype=torch.bool), diagonal=1)
            return self.head(self.norm(self.blocks(x, mask=mask)))
    model = TinyGPT()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return torch, model, tokenizer, vocab, block

def generate(model_id, prompt, max_tokens=160, temperature=0.8, top_p=0.9, stop_sequences=None):
    if str(model_id).startswith(("external-", "adapter-")):
        return external_runtime.generate(model_id, prompt, max_tokens, temperature, top_p, stop_sequences=stop_sequences)
    torch, model, tokenizer, vocab, block = load_model(model_id)
    if tokenizer:
        ids = bpe.encode(prompt, tokenizer)
    else:
        stoi = {c:i for i,c in enumerate(vocab)}
        unknown = next(iter(stoi.values()))
        ids = [stoi.get(c, unknown) for c in prompt[-block:]]
    ids = ids[-block:] or [0]
    result = list(ids)
    with torch.no_grad():
        for _ in range(min(max(int(max_tokens), 1), 300)):
            idx = torch.tensor([result[-block:]], dtype=torch.long)
            logits = model(idx)
            temp = min(max(float(temperature), 0.1), 2.0)
            probs = torch.softmax(logits[0, -1, :] / temp, dim=-1)
            cutoff = min(max(float(top_p), 0.05), 1.0)
            sorted_probs, sorted_ids = torch.sort(probs, descending=True)
            remove = torch.cumsum(sorted_probs, dim=-1) - sorted_probs > cutoff
            probs[sorted_ids[remove]] = 0
            probs = probs / probs.sum()
            next_id = int(torch.multinomial(probs, num_samples=1).item())
            result.append(next_id)
    generated_ids = result[len(ids):]
    answer = bpe.decode(generated_ids, tokenizer) if tokenizer else "".join(vocab[i] for i in generated_ids)
    for stop_text in (stop_sequences or []):
        if stop_text and stop_text in answer:
            answer = answer.split(stop_text, 1)[0]
    return answer

class Handler(BaseHTTPRequestHandler):
    server_version = "LocalAIStudio/0.8"
    protocol_version = "HTTP/1.1"
    def log_message(self, fmt, *args):
        with (LOGS / "server.log").open("a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {fmt % args}\n")
    def send_bytes(self, code, payload, content_type="application/json; charset=utf-8", disposition=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
    def send_json(self, code, obj):
        self.send_bytes(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))
    def read_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD:
            raise ValueError("גודל הבקשה חייב להיות עד 12MB.")
        return json.loads(self.rfile.read(length).decode("utf-8"))
    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/":
            self.send_bytes(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/status":
            self.send_json(200, status_payload())
        elif path == "/api/dataset-report":
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            filename = Path(query.get("name", [""])[0]).name
            source = next((item for item in dataset_files() if item.name == filename), None)
            if source is None:
                self.send_json(404, {"error": "קובץ הנתונים לא נמצא."})
            elif source.suffix.lower() == ".jsonl":
                report = dataset_tools.inspect_jsonl(source)
                self.send_json(200, {"name": source.name, "format": "jsonl", **report})
            else:
                raw_text = source.read_text(encoding="utf-8", errors="replace")
                paragraphs = [re.sub(r"\s+", " ", part).strip() for part in re.split(r"\n\s*\n", raw_text)]
                nonempty = [part for part in paragraphs if part]
                unique = len(set(part.casefold() for part in nonempty))
                self.send_json(200, {"name": source.name, "format": source.suffix.lower().lstrip("."), "characters": len(raw_text), "paragraphs": len(nonempty), "duplicate_paragraphs": len(nonempty) - unique})
        elif path == "/api/datasets":
            items=[]
            for p in dataset_files():
                items.append({"name":p.name,"bytes":p.stat().st_size,"characters":len(p.read_text(encoding="utf-8",errors="replace"))})
            self.send_json(200, {"items":items})
        elif path == "/api/models":
            items=[]
            for p in model_dirs():
                meta=p/"model.json"
                if meta.exists():
                    try:
                        item = json.loads(meta.read_text(encoding="utf-8"))
                        item["integrity"] = "sha256" if (p / "manifest.json").is_file() else "legacy"
                        items.append(item)
                    except Exception: pass
            items.extend(external_runtime.list_models())
            self.send_json(200, {"items":items})
        elif path == "/api/export":
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            model_id = safe_name(query.get("model_id", [""])[0])
            folder = MODELS / model_id
            if not folder.is_dir() or not (folder / "checkpoint.pt").exists():
                self.send_json(404, {"error": "לא נמצא מודל לייצוא."})
                return
            buffer = io.BytesIO()
            if (folder / "manifest.json").is_file():
                verify_model_manifest(folder)
            else:
                write_model_manifest(folder)
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                for name in ("checkpoint.pt", "model.json", "tokenizer.json", "training-history.jsonl", "manifest.json"):
                    file_path = folder / name
                    if file_path.is_file():
                        archive.write(file_path, arcname=name)
            self.send_bytes(200, buffer.getvalue(), "application/zip", 'attachment; filename="' + model_id + '.zip"')
        elif path == "/api/external-status":
            self.send_json(200, {"dependencies": external_runtime.dependencies(), "models": external_runtime.list_models(), "directory": str(external_runtime.PRETRAINED.relative_to(ROOT))})
        elif path == "/api/training":
            self.send_json(200, dict(TRAIN_STATE))
        elif path == "/api/evaluation":
            reports = sorted((p.name for p in EVALUATIONS.glob("*.json")), reverse=True)
            payload = dict(EVALUATION_STATE)
            payload["reports"] = reports[:30]
            self.send_json(200, payload)
        elif path == "/api/evaluation-report":
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            filename = Path(query.get("name", [""])[0]).name
            target = EVALUATIONS / filename
            if target.suffix.lower() != ".json" or not target.is_file():
                self.send_json(404, {"error": "דוח הבדיקה לא נמצא."})
            else:
                self.send_json(200, json.loads(target.read_text(encoding="utf-8")))
        elif path == "/api/compare-evaluations":
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            first_name = Path(query.get("first", [""])[0]).name
            second_name = Path(query.get("second", [""])[0]).name
            first_path, second_path = EVALUATIONS / first_name, EVALUATIONS / second_name
            if any(path.suffix.lower() != ".json" or not path.is_file() for path in (first_path, second_path)):
                self.send_json(404, {"error": "יש לבחור שני דוחות בדיקה קיימים."})
            else:
                first = json.loads(first_path.read_text(encoding="utf-8"))
                second = json.loads(second_path.read_text(encoding="utf-8"))
                a, b = first.get("summary", {}), second.get("summary", {})
                same_prompts = [row.get("prompt") for row in first.get("results", [])] == [row.get("prompt") for row in second.get("results", [])]
                def delta(key):
                    left, right = a.get(key), b.get(key)
                    return round(right - left, 4) if isinstance(left, (int, float)) and isinstance(right, (int, float)) else None
                self.send_json(200, {"same_prompts": same_prompts, "first_model": a.get("model_id"), "second_model": b.get("model_id"), "first": a, "second": b, "delta": {"exact_match_rate": delta("exact_match_rate"), "average_character_f1": delta("average_character_f1"), "average_seconds": delta("average_seconds")}})
        elif path == "/api/crawl":
            self.send_json(200, dict(CRAWL_STATE))
        elif path == "/api/conversations":
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            model_id = query.get("model_id", [""])[0]
            folder = CHATS / safe_name(model_id)
            items = []
            if folder.is_dir():
                for item in sorted(folder.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
                    preview = ""
                    try:
                        first = next((json.loads(line) for line in item.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()), {})
                        preview = str(first.get("content", ""))[:80]
                    except Exception:
                        pass
                    items.append({"conversation_id": item.stem, "preview": preview, "updated": datetime.datetime.fromtimestamp(item.stat().st_mtime).isoformat(timespec="seconds")})
            self.send_json(200, {"items": items})
        elif path == "/api/chat-history":
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            model_id = query.get("model_id", [""])[0]
            conversation_id = query.get("conversation_id", ["default"])[0]
            history_file = conversation_file(model_id, conversation_id)
            if conversation_id == "default" and not history_file.exists():
                history_file = legacy_chat_file(model_id)
            items = []
            if history_file.exists():
                for line in history_file.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]:
                    try: items.append(json.loads(line))
                    except json.JSONDecodeError: pass
            self.send_json(200, {"items": items})
        elif path == "/api/training-history":
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            model_id = safe_name(query.get("model_id", [""])[0])
            if model_id.startswith("adapter-"):
                adapter_name = model_id.removeprefix("adapter-")
                history_path = external_runtime.ADAPTERS / (adapter_name + ".training-history.jsonl")
            else:
                history_path = MODELS / model_id / "training-history.jsonl"
            records = []
            if history_path.exists():
                for line in history_path.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            self.send_json(200, {"items": records})
        else:
            self.send_json(404, {"error":"Not found"})
    def do_POST(self):
        path=urllib.parse.urlparse(self.path).path
        try:
            body=self.read_body()
            if path == "/api/datasets":
                name=safe_name(body.get("name","text"))
                fmt=str(body.get("format","txt")).lower()
                if fmt not in ("txt","csv","jsonl"): raise ValueError("פורמט נתמך: TXT, CSV או JSONL.")
                raw_content = str(body.get("content", ""))
                extracted = extract_text(raw_content, fmt).strip()
                if not extracted: raise ValueError("לא נמצא טקסט לשמירה.")
                # Keep structured JSONL intact for supervised conversation training.
                content = raw_content.strip() if fmt == "jsonl" else extracted
                stamp=datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                target=DATASETS/f"{name}-{stamp}.{fmt}"
                target.write_text(content,encoding="utf-8")
                self.send_json(201,{"saved":target.name,"characters":len(content)})
            elif path == "/api/register-model":
                model_name = safe_name(body.get("name", ""))
                model_path = str(body.get("path", "")).strip()
                if not model_name or not model_path:
                    raise ValueError("הזן שם למודל ונתיב תיקייה מקומי.")
                model_id = external_runtime.register_model(model_name, model_path)
                self.send_json(200, {"success": True, "model_id": model_id})
            elif path == "/api/model-duplicate":
                source_id = str(body.get("model_id", "")).strip()
                new_id = safe_name(body.get("new_model_id", ""))
                source = (MODELS / safe_name(source_id)).resolve()
                target = (MODELS / new_id).resolve()
                if TRAIN_STATE.get("running") and TRAIN_STATE.get("model_id") == source_id:
                    raise ValueError("אי אפשר לשכפל מודל בזמן שהוא נמצא באימון.")
                if not source_id or source_id.startswith(("external-", "adapter-")) or not (source / "model.json").is_file():
                    raise ValueError("אפשר לשכפל כרגע רק מודל Scratch מקומי.")
                if target.parent != MODELS.resolve() or target.exists():
                    raise ValueError("שם המודל החדש אינו תקין או שכבר קיים.")
                required = sum(item.stat().st_size for item in source.rglob("*") if item.is_file())
                if shutil.disk_usage(MODELS).free < required * 1.1:
                    raise ValueError("אין מספיק מקום פנוי לשכפול המודל.")
                shutil.copytree(source, target)
                metadata_path = target / "model.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata.update({"model_id": new_id, "version": 1, "parent_model": source_id, "created": datetime.datetime.now().isoformat(timespec="seconds")})
                metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
                write_model_manifest(target)
                self.send_json(200, {"success": True, "model_id": new_id})
            elif path == "/api/model-delete":
                model_id = str(body.get("model_id", "")).strip()
                if TRAIN_STATE.get("running") and model_id in {TRAIN_STATE.get("model_id"), TRAIN_STATE.get("base_model_id"), TRAIN_STATE.get("adapter_id")}:
                    raise ValueError("אי אפשר למחוק מודל בזמן שהוא נמצא באימון.")
                if EVALUATION_STATE.get("running") and EVALUATION_STATE.get("model_id") == model_id:
                    raise ValueError("אי אפשר למחוק מודל בזמן שהוא נבדק במעבדת ההערכה.")
                if model_id.startswith("external-"):
                    external_runtime.unregister_model(model_id)
                elif model_id.startswith("adapter-"):
                    base = external_runtime.ADAPTERS.resolve()
                    target = (external_runtime.ADAPTERS / safe_name(model_id[len("adapter-"):])).resolve()
                    if target.parent != base or not (target / "adapter_config.json").is_file():
                        raise ValueError("מתאם LoRA לא נמצא.")
                    with external_runtime.LOCK:
                        external_runtime.CACHE.pop(str(target), None)
                    shutil.rmtree(target)
                elif model_id and not model_id.startswith("external-"):
                    base = MODELS.resolve()
                    target = (MODELS / safe_name(model_id)).resolve()
                    if target.parent != base or not (target / "model.json").is_file():
                        raise ValueError("מודל מקומי לא נמצא.")
                    shutil.rmtree(target)
                else:
                    raise ValueError("לא ניתן למחוק מודל בסיס חיצוני דרך הרשימה הזו.")
                self.send_json(200, {"success": True, "deleted": model_id})
            elif path == "/api/dataset-delete":
                filename = Path(str(body.get("name", ""))).name
                target = next((item for item in dataset_files() if item.name == filename), None)
                if target is None:
                    raise ValueError("קובץ הנתונים לא נמצא.")
                target.unlink()
                self.send_json(200, {"success": True, "deleted": filename})
            elif path == "/api/prepare":
                result=prepare_corpus()
                self.send_json(200,{"success":True,**result})
            elif path == "/api/train":
                if EVALUATION_STATE.get("running"):
                    raise ValueError("יש להמתין לסיום בדיקת המודל לפני התחלת אימון.")
                if get_torch() is None: raise ValueError("PyTorch אינו מותקן. הוסף את חבילות ההתקנה המתאימות לתיקיית offline_packages והתקן אותן מקומית.")
                estimate = diagnostics.estimate_scratch_memory_mb(
                    512, min(max(int(body.get("embedding_dim", 64)), 32), 128),
                    min(max(int(body.get("block_size", 64)), 16), 128),
                    min(max(int(body.get("layers", 2)), 1), 3),
                    min(max(int(body.get("batch_size", 4)), 1), 16)
                )
                available_memory = diagnostics.collect(ROOT)["memory_available_mb"]
                memory_warning = bool(available_memory is not None and estimate > available_memory * 0.75)
                with TRAIN_LOCK:
                    if TRAIN_STATE["running"]: raise ValueError("כבר מתבצע אימון.")
                    STOP_EVENT.clear()
                    TRAIN_STATE.update({"running":True,"status":"running","message":"מכין אימון…","step":0,"max_steps":min(max(int(body.get("max_steps",100)),10),2000),"loss":None,"validation_loss":None,"perplexity":None,"model_id":None,"memory_estimate_mb":estimate,"memory_warning":memory_warning,"base_model_id":None,"adapter_id":None})
                threading.Thread(target=train_worker,args=(body,),daemon=True).start()
                self.send_json(202,{"started":True,"message":"האימון התחיל ברקע."})
            elif path == "/api/crawl":
                url = str(body.get("url", "")).strip()
                if not url: raise ValueError("הזן כתובת אתר לסריקה.")
                config = {
                    "url": url,
                    "max_pages": min(max(int(body.get("max_pages", 30)), 1), 1000),
                    "max_depth": min(max(int(body.get("max_depth", 2)), 0), 10),
                    "delay_seconds": min(max(float(body.get("delay_seconds", 1.0)), 0.5), 5.0),
                    "timeout": min(max(int(body.get("timeout", 12)), 3), 30),
                }
                with CRAWL_LOCK:
                    if CRAWL_STATE["running"]: raise ValueError("כבר מתבצעת סריקה.")
                    CRAWL_STATE.update({"running": True, "status": "running", "message": "בודק robots.txt ומתחיל סריקה…", "pages": 0, "max_pages": config["max_pages"], "dataset": None, "error": None})
                threading.Thread(target=crawl_worker, args=(config,), daemon=True).start()
                self.send_json(202, {"started": True, "message": "הסריקה התחילה. החיבור לאתר מתבצע רק משום שביקשת להתחיל סריקה."})
            elif path == "/api/evaluate":
                if TRAIN_STATE.get("running"):
                    raise ValueError("יש להמתין לסיום האימון לפני הפעלת מעבדת בדיקות.")
                model_id = str(body.get("model_id", "")).strip()
                dataset_name = Path(str(body.get("dataset_name", ""))).name
                source = next((item for item in dataset_files() if item.name == dataset_name), None)
                if not model_id: raise ValueError("בחר מודל לבדיקה.")
                if source is None or source.suffix.lower() != ".jsonl":
                    raise ValueError("בחר קובץ JSONL קיים ממאגר הנתונים.")
                records, errors = evaluation.load_evaluation_records(source, limit=30)
                with EVALUATION_LOCK:
                    if EVALUATION_STATE["running"]: raise ValueError("כבר מתבצעת בדיקה.")
                    EVALUATION_STATE.update({"running": True, "status": "running", "message": "בדיקת המודל התחילה…", "report": None, "error": None, "model_id": model_id})
                config = {"model_id": model_id, "records": records, "dataset_errors": errors, "max_tokens": min(max(int(body.get("max_tokens", 96)), 16), 256), "temperature": min(max(float(body.get("temperature", 0.2)), 0.1), 2.0), "top_p": min(max(float(body.get("top_p", 0.9)), 0.05), 1.0)}
                threading.Thread(target=evaluation_worker, args=(config,), daemon=True).start()
                self.send_json(202, {"started": True, "records": len(records), "invalid_rows": len(errors)})
            elif path == "/api/train-lora":
                if EVALUATION_STATE.get("running"):
                    raise ValueError("יש להמתין לסיום בדיקת המודל לפני התחלת אימון LoRA.")
                with TRAIN_LOCK:
                    if TRAIN_STATE["running"]: raise ValueError("כבר מתבצע אימון.")
                    if get_torch() is None: raise ValueError("PyTorch אינו מותקן.")
                    STOP_EVENT.clear()
                    TRAIN_STATE.update({"running": True, "status": "running", "message": "מכין אימון LoRA מקומי…", "step": 0, "max_steps": min(max(int(body.get("max_steps", 100)), 10), 500), "loss": None, "validation_loss": None, "perplexity": None, "model_id": None, "base_model_id": str(body.get("base_model", "")), "adapter_id": "adapter-" + safe_name(body.get("adapter_name", "hebrew-sft"))})
                threading.Thread(target=lora_worker, args=(body,), daemon=True).start()
                self.send_json(202, {"started": True, "message": "אימון LoRA התחיל."})
            elif path == "/api/stop":
                with TRAIN_LOCK:
                    if not TRAIN_STATE["running"]:
                        raise ValueError("אין אימון פעיל לעצירה.")
                    STOP_EVENT.set()
                    TRAIN_STATE["message"] = "בקשת עצירה התקבלה; האימון יעצור בצורה מסודרת וישמור את התוצאה האפשרית."
                self.send_json(202, {"stopping": True, "message": "בקשת העצירה התקבלה."})
            elif path == "/api/chat-clear":
                model_id = str(body.get("model_id", ""))
                conversation_id = str(body.get("conversation_id", "default"))
                if not model_id: raise ValueError("בחר מודל לפני פתיחת שיחה חדשה.")
                history_file = conversation_file(model_id, conversation_id)
                if history_file.exists(): history_file.unlink()
                self.send_json(200, {"success": True, "message": "השיחה נמחקה."})
            elif path == "/api/chat-stream":
                if TRAIN_STATE.get("running") or EVALUATION_STATE.get("running"):
                    raise ValueError("יש להמתין לסיום האימון או בדיקת המודל לפני פתיחת שיחה, כדי למנוע מחסור בזיכרון.")
                model_id = str(body.get("model_id", "")).strip()
                prompt = str(body.get("message", "")).strip()
                conversation_id = str(body.get("conversation_id", "default"))
                if not model_id or not prompt:
                    raise ValueError("בחר מודל וכתוב הודעה.")
                history_file = conversation_file(model_id, conversation_id)
                if conversation_id == "default" and not history_file.exists():
                    history_file = legacy_chat_file(model_id)
                previous = []
                if history_file.exists():
                    for line in history_file.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]:
                        try:
                            item = json.loads(line)
                            if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str):
                                previous.append(item)
                        except (json.JSONDecodeError, AttributeError):
                            continue
                style = str(body.get("style", "default"))
                style_guidance = {
                    "simple": "ענה בעברית פשוטה וברורה, והסבר מונחים קשים.",
                    "steps": "ארגן את התשובה בשלבים ממוספרים כאשר הדבר מתאים.",
                    "bullets": "העדף נקודות קצרות ומסודרות כאשר הדבר מתאים.",
                    "formal": "ענה בסגנון רשמי, מדויק וענייני."
                }.get(style, "")
                model_prompt = (style_guidance + "\n\n" + prompt) if style_guidance else prompt
                system_prompt = str(body.get("system_prompt", "")).strip()[:2000]
                stop_sequences = [value.strip() for value in str(body.get("stop_sequences", "")).splitlines() if value.strip()][:8]
                messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + previous[-20:] + [{"role": "user", "content": model_prompt}]
                started = False
                def emit(event):
                    payload = ("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache, no-transform")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    started = True
                    if model_id.startswith(("external-", "adapter-")):
                        answer = external_runtime.generate(
                            model_id, model_prompt, body.get("max_tokens", 160),
                            body.get("temperature", 0.8), body.get("top_p", 0.9),
                            messages=messages, stream_callback=lambda chunk: emit({"chunk": chunk}),
                            stop_sequences=stop_sequences
                        )
                    else:
                        transcript = "\n".join(("הנחיות מערכת: " if item["role"] == "system" else "משתמש: " if item["role"] == "user" else "עוזר: ") + item["content"] for item in messages)
                        answer = generate(model_id, transcript + "\nעוזר:", body.get("max_tokens", 160), body.get("temperature", 0.8), body.get("top_p", 0.9), stop_sequences=stop_sequences)
                        for offset in range(0, len(answer), 24):
                            emit({"chunk": answer[offset:offset + 24]})
                    stamp = datetime.datetime.now().isoformat(timespec="seconds")
                    with history_file.open("a", encoding="utf-8") as chat_file:
                        chat_file.write(json.dumps({"role": "user", "content": prompt, "timestamp": stamp}, ensure_ascii=False) + "\n")
                        chat_file.write(json.dumps({"role": "assistant", "content": answer, "timestamp": stamp}, ensure_ascii=False) + "\n")
                    emit({"done": True, "notice": "התשובה הוזרמה ונשמרה בשיחה המקומית."})
                except Exception as exc:
                    if started:
                        try:
                            emit({"error": str(exc)})
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            pass
                    else:
                        raise
                self.close_connection = True
            elif path == "/api/chat":
                if TRAIN_STATE.get("running") or EVALUATION_STATE.get("running"):
                    raise ValueError("יש להמתין לסיום האימון או בדיקת המודל לפני פתיחת שיחה, כדי למנוע מחסור בזיכרון.")
                model_id = str(body.get("model_id", ""))
                prompt = str(body.get("message", "")).strip()
                if not prompt: raise ValueError("יש לכתוב הודעה.")
                conversation_id = str(body.get("conversation_id", "default"))
                history_file = conversation_file(model_id, conversation_id)
                if conversation_id == "default" and not history_file.exists():
                    history_file = legacy_chat_file(model_id)
                previous = []
                if history_file.exists():
                    for line in history_file.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]:
                        try:
                            item = json.loads(line)
                            if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str):
                                previous.append(item)
                        except (json.JSONDecodeError, AttributeError):
                            continue
                style = str(body.get("style", "default"))
                style_guidance = {
                    "simple": "ענה בעברית פשוטה וברורה, והסבר מונחים קשים.",
                    "steps": "ארגן את התשובה בשלבים ממוספרים כאשר הדבר מתאים.",
                    "bullets": "העדף נקודות קצרות ומסודרות כאשר הדבר מתאים.",
                    "formal": "ענה בסגנון רשמי, מדויק וענייני."
                }.get(style, "")
                model_prompt = (style_guidance + "\n\n" + prompt) if style_guidance else prompt
                system_prompt = str(body.get("system_prompt", "")).strip()[:2000]
                stop_sequences = [value.strip() for value in str(body.get("stop_sequences", "")).splitlines() if value.strip()][:8]
                messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + previous[-20:] + [{"role": "user", "content": model_prompt}]
                if model_id.startswith(("external-", "adapter-")):
                    answer = external_runtime.generate(model_id, model_prompt, body.get("max_tokens",160), body.get("temperature",0.8), body.get("top_p",0.9), messages=messages, stop_sequences=stop_sequences)
                else:
                    transcript = "\n".join(("הנחיות מערכת: " if x["role"] == "system" else "משתמש: " if x["role"] == "user" else "עוזר: ") + x["content"] for x in messages)
                    answer = generate(model_id, transcript + "\nעוזר:", body.get("max_tokens",160), body.get("temperature",0.8), body.get("top_p",0.9), stop_sequences=stop_sequences)
                stamp = datetime.datetime.now().isoformat(timespec="seconds")
                with history_file.open("a", encoding="utf-8") as chat_file:
                    chat_file.write(json.dumps({"role":"user","content":prompt,"timestamp":stamp}, ensure_ascii=False) + "\n")
                    chat_file.write(json.dumps({"role":"assistant","content":answer,"timestamp":stamp}, ensure_ascii=False) + "\n")
                self.send_json(200,{"answer":answer,"notice":"ההקשר האחרון של השיחה מועבר למודל ונשמר מקומית. איכות התשובה תלויה במודל שנבחר."})
            else:
                self.send_json(404,{"error":"Not found"})
        except Exception as exc:
            self.send_json(400,{"error":str(exc)})

if __name__ == "__main__":
    print("Local AI Studio 0.8.0")
    print(f"Open http://{HOST}:{PORT}")
    server = None
    try:
        server = ThreadingHTTPServer((HOST, PORT), Handler)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\nLocal AI Studio stopped.")
    except OSError as exc:
        print(f"Could not start server: {exc}")
        input("Press Enter to close...")
    finally:
        if server is not None:
            server.server_close()
