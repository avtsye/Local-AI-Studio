# Official Three-Stage Roadmap – Local AI Studio

This document defines the completion plan in three development stages. The target is an offline-first local application with a Hebrew RTL interface, local model training and inference, and clear documentation.

## Non-negotiable principles

- No model, package, or dataset downloads during normal application use. Initial installation may require connectivity; operation is local afterward.
- The server binds to 127.0.0.1 only.
- Training artifacts, datasets, and chats remain on the user's computer.
- Do not promise useful from-scratch training of large models on an 8GB RAM CPU-only computer.
- Do not expose an export option as supported until it has been tested for the relevant architecture.
- A stage is complete only after automated tests and documentation of remaining limitations.

## Stage 1 – Foundation, data, and reliability

1. Improve the Hebrew tokenizer and Unicode handling, including niqqud, punctuation, numbers, and mixed-script text.
2. Add tokenizer round-trip, save/load, empty-input, mixed-text, and corrupt-file tests.
3. Validate structured JSONL conversation/instruction records and report malformed line numbers.
4. Split train/validation/test by source to reduce leakage.
5. Save checkpoints atomically through a temporary file and replacement, without loading a second copy into RAM.
6. Add local Python, RAM, disk, platform, and baseline diagnostics.
7. Extend CI to cover the new modules.

### Changes added to the working branch
- app/tokenizer.py: tokenizer structure validation, Counter-based pair counting, bounds checks, and explicit errors.
- app/dataset_tools.py: conversation validation, JSONL error reporting, deterministic source-level splitting, and dataset summaries.
- app/diagnostics.py: local hardware diagnostics and a rough Scratch memory estimate.
- app/server.py: atomic checkpoint replacement and hardware details in the status API.
- New tests under tests/.
- CI compiles the new modules and runs the full unit-test suite.

### Acceptance criteria
- All unit tests pass on Windows with Python 3.13.
- Tokenizer round-trips known Hebrew/English/numeric/diacritized text exactly.
- Corrupt tokenizer files fail clearly.
- Checkpoint replacement is atomic and does not load a duplicate model into memory.
- Malformed conversation records report their line number.
- Source-level splitting is deterministic and keeps a source group in one split.

## Stage 2 – Training, chat, and inference

1. Improve Scratch training with document-aware data splits, metrics, safe stopping, resume, and checkpoint persistence.
2. Implement supervised conversation fine-tuning with correct assistant-only label masking.
3. Improve LoRA/PEFT compatibility checks, memory handling, save/reload, and resume where supported.
4. Add separate conversations using conversation IDs, create/delete operations, token-count context windows, and each model's chat template.
5. Add streaming, stop sequences, error handling, and reliable history persistence.
6. Add a model/version registry with metadata, SHA-256 manifests, registration of existing local Transformers folders, native Scratch ZIP export, duplication, and safe deletion. Full backup/restore remains future work.
7. Support GGUF only for models and architectures with a verified conversion path. TinyGPT-BPE is not directly GGUF-convertible.

## Stage 3 – Evaluation, data acquisition, and product completion

1. Build an evaluation lab with a fixed Hebrew test set excluded from training.
2. Test instruction following, corpus knowledge, consistency, multi-turn chat, and text quality.
3. Compare model versions and show loss/perplexity alongside quality results; never rely on loss alone.
4. Add website crawling with robots.txt, page/depth limits, request throttling, timeouts, deduplication, and source records.
5. Add source management: add, recrawl, delete, inspect documents, provenance, and usage-policy records.
6. Consolidate the RTL management interface for data, training, models, chats, evaluation, diagnostics, and settings.
7. Complete offline installation with a Python/Windows-compatible wheelhouse, hash verification, and preparation instructions.
8. Run Windows 11 end-to-end tests for a small training run, stop/resume, reload, chat, export, and recovery.
9. Complete Hebrew and English documentation for setup, operation, formats, hardware limits, troubleshooting, and folder layout.

## Hardware target

The documented target is Lenovo 82TS, Intel Core i3-1215U, 8GB RAM, integrated Intel UHD graphics, and a 256GB SSD. Design CPU-first, present memory estimates as estimates rather than guarantees, use conservative defaults, avoid duplicate model loads, and warn before expensive operations. Training a large general-purpose chat model from scratch is not a practical target on this machine.

## Status

Work is being performed on branch roadmap/three-stage-upgrade. Creating this branch does not change main. Do not use branch artifacts as a release or declare the application ready before CI and acceptance checks pass.
