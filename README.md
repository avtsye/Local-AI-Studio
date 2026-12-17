# Local AI Studio 0.8.0 – development roadmap

Local-first Hebrew language-model experimentation for Windows. The browser UI and model runtime are local. Network access is not used during normal operation; the optional website crawler connects only when the user explicitly starts a crawl for a supplied public URL.

## Current capabilities in the development branch
- Hebrew RTL browser UI and Python standard-library server bound to 127.0.0.1.
- Import TXT, CSV, and JSONL datasets; paste text directly; prepare a deduplicated corpus with source-aware train/validation/test files.
- Unicode BPE tokenizer with validation, deterministic training, and Hebrew/English/diacritics tests.
- Scratch training of a tiny causal Transformer; periodic atomic checkpoints and optimizer-state restoration when resuming.
- Local Hugging Face Transformers inference and experimental PEFT/LoRA supervised fine-tuning from structured conversations.
- SFT validation of JSONL conversations, assistant-only loss masking, model chat-template support where the tokenizer exposes assistant masks, and source-aware train/validation splitting.
- Separate local conversations per model, model chat-template support, token-budgeted context truncation, streamed responses for local Transformers models, optional system prompts, and stop sequences.
- Native TinyGPT model manifests with SHA-256 file integrity checks, ZIP export, duplication, and safe deletion; register existing local Transformers model folders without copying their weights.
- Optional opt-in website crawling with robots.txt checks, same-origin restrictions, public-address checks, depth/page limits, throttling, and local JSONL storage.
- Local evaluation runs against JSONL prompt sets, with saved reports and basic exact-match/character-overlap diagnostics.
- Local hardware diagnostics for RAM, disk, Python, and platform.

## Setup
- Windows 11 x64 and **Python 3.13 x64** for the supplied batch scripts.
- Run install_scratch.bat once while connected to the internet. It creates .venv with --system-site-packages and installs CPU-only PyTorch only when a compatible installation is missing.
- Then run run.bat and open http://127.0.0.1:8765.
- Scratch training requires PyTorch. Local Transformers inference additionally requires Transformers and Accelerate; LoRA/SFT additionally requires PEFT.
- To prepare the wheelhouse on an online Windows/Python 3.13 x64 computer, run prepare_offline_packages.bat. The preparation script also writes SHA256SUMS.txt. Copy the full offline_packages folder with the project to the offline computer; install_offline.bat verifies every wheel hash before installation. Wheels are not bundled in this repository.

## Data formats
- Training text: TXT, CSV, or JSONL.
- Conversation SFT: one JSON object per line with a messages array containing role/content objects. Roles supported: system, user, assistant. An assistant answer and a user message are required.
- Evaluation: one JSON object per line with a non-empty prompt and optional expected string. Keep the evaluation set separate from training data.

## Local storage
- Datasets: data/datasets/
- Processed corpus: data/processed/
- Native Scratch models: models/<model_id>/ (checkpoint, tokenizer, metadata, history, manifest)
- External local models: models/pretrained/<model_name>/
- LoRA adapters: models/adapters/<adapter_name>/
- Conversations: chats/<model_id>/<conversation_id>.jsonl
- Evaluation reports: evaluations/
- Runtime logs: logs/

Runtime data and model artifacts are excluded from Git.

## Honest limitations
- TinyGPT-BPE is a tiny experimental architecture, not a capable general-purpose assistant. Scratch training is next-token continuation training, not a substitute for a pretrained foundation model.
- The target computer has 8GB RAM, an Intel Core i3-1215U, integrated graphics, and a 256GB SSD. Use small settings. Large-model training from scratch is not practical on this hardware.
- LoRA compatibility depends on model architecture and available PEFT target layers. Crash-resume for LoRA is not implemented.
- SFT uses the model chat template and assistant masks when available; otherwise it uses a simple role-prefix fallback. Quality depends heavily on dataset quality and size.
- The source-level split is used when multiple source IDs/URLs or JSONL files are available. A deterministic conversation-hash fallback is used when all records come from one source file; that fallback is not source-isolated.
- Streaming is supported for local Transformers models. TinyGPT output is displayed in chunks after its generation finishes.
- The crawler is optional and requires internet access only after an explicit user action. It respects robots.txt and usage restrictions; it does not bypass access controls. It collects public HTML text only and is limited to one origin.
- Exact Match and Character F1 are rough diagnostics, not a substitute for human evaluation.
- TinyGPT-BPE is not directly GGUF-compatible. GGUF export must remain disabled unless a tested conversion path exists for a specific architecture.
- Offline installation requires a prepared wheelhouse; the repository does not include large Python wheels or pretrained models.

## Roadmap and audit
- Hebrew roadmap: [ROADMAP_THREE_STAGES_HE.md](ROADMAP_THREE_STAGES_HE.md)
- English roadmap: [ROADMAP_THREE_STAGES_EN.md](ROADMAP_THREE_STAGES_EN.md)
- Current audit: [PROJECT_AUDIT_HE.md](PROJECT_AUDIT_HE.md)
- Hebrew setup guide: [README_HE.md](README_HE.md)

The three-stage implementation is merged into main. It remains a development build until end-to-end checks, offline installation, and hardware validation pass.

## HTTPS certificate configuration

The website crawler keeps normal Python TLS certificate verification enabled. If a managed network or security product uses its own CA certificate, export the **public CA certificate only** as a PEM/CRT file and set these variables in PowerShell before starting the app:

```powershell
$env:SSL_CERT_FILE = "C:\Certificates\organization-ca.pem"
$env:PIP_CERT = "C:\Certificates\organization-ca.pem"
.\run.bat
```

`SSL_CERT_FILE` lets Python and the crawler use the trusted CA bundle; `PIP_CERT` configures pip. Export the public CA certificate from the Windows certificate manager or obtain it from the system administrator. **Never export a private key or disable certificate verification.** If the CA is already in Windows' trusted certificate store, no extra setting may be needed.
