# Local AI Studio 0.4.0

Local-first Hebrew language-model experimentation on Windows. The application runs on loopback only and does not call external services.

## Current capabilities
- Local RTL browser UI and Python standard-library server.
- Import TXT, CSV and JSONL datasets; paste text directly.
- Prepare a deduplicated plain-text corpus.
- Optional PyTorch-based scratch training of a tiny character-level causal Transformer.
- Continue training checkpoints produced by this application, with the same vocabulary and architecture.
- Generate a short continuation from a locally trained checkpoint.
- Local model metadata and training progress.
- Train/validation loss reporting, periodic checkpoints (every 50 steps), optimizer-state restoration on resume, and graceful stop with a saved checkpoint.

## Setup
- Windows 11 x64 and Python 3.11+.
- Run run.bat, then open http://127.0.0.1:8765.
- Training requires a compatible CPU-only PyTorch wheel set in offline_packages; run install_offline.bat. Installation is offline (pip --no-index).

## Honest limitations
This is an experimental tiny model, not a capable general-purpose assistant. A sudden shutdown may lose up to 49 steps since the last periodic checkpoint. Third-party pretrained model loading, general-purpose fine-tuning, advanced tokenizers, GGUF export, and production-grade inference are not implemented. Hardware with 8GB RAM and an integrated GPU is suitable only for small experiments.

See README_HE.md and PROJECT_PLAN_HE.md.
