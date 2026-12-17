# Local AI Studio 0.8.0

Local-first Hebrew language-model experimentation on Windows. The application runs on loopback only and does not call external services.

## Current capabilities
- Local RTL browser UI and Python standard-library server.
- Import TXT, CSV and JSONL datasets; paste text directly.
- Prepare a deduplicated plain-text corpus.
- Optional PyTorch-based scratch training of a tiny causal Transformer using a basic Unicode BPE tokenizer.
- Continue training checkpoints produced by this application, with the same vocabulary and architecture.
- Generate a short continuation from a locally trained checkpoint.
- Per-model local chat history and adjustable temperature/top-p sampling controls.
- Discover and run local Hugging Face Transformers models from models/pretrained (local_files_only; no network access).
- Export native TinyGPT models as portable ZIP bundles.
- Local model metadata and training progress.
- Train/validation loss reporting, periodic checkpoints (every 50 steps), optimizer-state restoration on resume, and graceful stop with a saved checkpoint.

## Setup
- Windows 11 x64 and **Python 3.13 x64**. Python 3.11 or another version is not used by the supplied Windows scripts.
- Run install_scratch.bat once while connected to the internet. It creates .venv with --system-site-packages, allowing it to reuse compatible packages already installed in global Python 3.13. It installs CPU-only PyTorch only if a compatible version is missing. It does not install another Python version or automatically upgrade pip.
- Then run run.bat and open http://127.0.0.1:8765.
- Scratch training requires PyTorch. Local Transformers inference additionally requires Transformers and Accelerate; experimental LoRA additionally requires PEFT. For offline installation, prepare Python 3.13 x64-compatible wheels for missing packages and their dependencies in offline_packages, then run install_offline.bat. Compatible packages already available globally are reused. Wheels are not bundled in this repository.

## Honest limitations
This is an experimental tiny model, not a capable general-purpose assistant. A sudden shutdown may lose up to 49 steps since the last periodic checkpoint. External local Transformers inference is supported when dependencies are installed and the model folder is copied to models/pretrained. Experimental LoRA/PEFT fine-tuning is available for local Transformers models with recognized linear projection names. It records train/validation loss and perplexity when the corpus is large enough for a held-out validation split. Compatibility is architecture-dependent and crash-resume is not supported. Chat histories are stored locally in chats/ and excluded from Git. TinyGPT uses a basic BPE tokenizer and can be exported as ZIP; this custom architecture is not directly GGUF-compatible. Hardware with 8GB RAM and an integrated GPU is suitable only for small experiments.

Native model checkpoints are stored in models/<model_id>/, pretrained local models in models/pretrained/<model_name>/, LoRA adapters in models/adapters/<adapter_name>/, and chat history in chats/<model_id>.jsonl. These local artifacts are excluded from Git.

See README_HE.md and PROJECT_PLAN_HE.md.
