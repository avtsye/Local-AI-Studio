Offline installation folder

To enable the experimental training engine:
1. On a separate trusted computer, obtain Windows x64 wheel files for the exact Python version installed on the target PC.
2. Include PyTorch and every required dependency wheel in this folder.
3. Transfer the wheel files using approved offline media.
4. On the target PC, run install_offline.bat.
5. The script uses pip --no-index and will not contact package indexes.

Do not mix Python versions, CPU/CUDA builds, or incompatible wheel tags. For the target Lenovo with Intel integrated graphics, choose a CPU-only PyTorch build. This folder intentionally contains no third-party binaries in Git.
