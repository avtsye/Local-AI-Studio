Offline installation folder

To enable scratch training and the optional local Transformers inference runtime:
1. On a separate trusted computer, obtain Windows x64 wheel files for the exact Python version installed on the target PC.
2. Include all wheels listed in requirements-offline.txt and their transitive dependencies in this folder. Use wheels matching the exact installed Python version, Windows x64 and CPU-only PyTorch.
3. Transfer the wheel files using approved offline media.
4. On the target PC, run install_offline.bat.
5. The script uses pip --no-index and will not contact package indexes.

Do not mix Python versions, CPU/CUDA builds, or incompatible wheel tags. For the target Lenovo with Intel integrated graphics, choose a CPU-only PyTorch build. This folder intentionally contains no third-party binaries in Git.
