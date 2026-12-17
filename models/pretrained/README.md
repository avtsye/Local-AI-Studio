# Local pretrained models

Copy each complete Hugging Face Transformers model directory into this folder. A valid directory must contain `config.json`, tokenizer files, and model weight files. The app discovers these folders automatically and loads them with `local_files_only=True`; it never downloads model files. Keep model weights out of Git. On this computer, use small CPU-friendly models because available RAM is limited.
