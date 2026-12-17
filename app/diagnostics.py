"""Local hardware and project health diagnostics; standard-library only."""
import os
import platform
import shutil
import sys
from pathlib import Path


def _memory_status_mb():
    """Return (available, total) physical RAM in MB, or (None, None)."""
    if os.name == "nt":
        try:
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_phys", ctypes.c_ulonglong),
                    ("avail_phys", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("avail_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_extended_virtual", ctypes.c_ulonglong),
                ]
            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return (round(status.avail_phys / (1024 * 1024)), round(status.total_phys / (1024 * 1024)))
        except Exception:
            return (None, None)
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        total_pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return (round(pages * page_size / (1024 * 1024)), round(total_pages * page_size / (1024 * 1024)))
    except (AttributeError, OSError, ValueError):
        return (None, None)


def collect(root, required_free_mb=1024):
    """Collect conservative local diagnostics without making network requests."""
    root = Path(root).resolve()
    usage = shutil.disk_usage(root)
    free_mb = round(usage.free / (1024 * 1024))
    available_mb, total_memory_mb = _memory_status_mb()
    checks = {
        "python_supported": sys.version_info >= (3, 11),
        "project_directory_writable": os.access(root, os.W_OK),
        "disk_space_recommended": free_mb >= required_free_mb,
        "memory_information_available": available_mb is not None,
    }
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "processor": platform.processor() or "unknown",
        "memory_available_mb": available_mb,
        "memory_total_mb": total_memory_mb,
        "disk_free_mb": free_mb,
        "disk_total_mb": round(usage.total / (1024 * 1024)),
        "checks": checks,
        "warnings": [
            "Available memory is an estimate and can change while training runs."
        ] if available_mb is not None else [
            "Physical memory could not be measured on this system."
        ],
    }


def estimate_scratch_memory_mb(vocab_size, embedding_dim, block_size, layers, batch_size):
    """A conservative rough estimate, not a guarantee of training fit."""
    values = [int(vocab_size), int(embedding_dim), int(block_size), int(layers), int(batch_size)]
    if any(value <= 0 for value in values):
        raise ValueError("All model dimensions must be positive.")
    vocab, width, block, depth, batch = values
    # Parameters and gradients are only a lower-bound component. Activations,
    # optimizer state, Python, and PyTorch add overhead.
    parameters = vocab * width * 3 + block * width + depth * (12 * width * width)
    # Weights, gradients, and two Adam moments; plus activations and logits.
    parameter_bytes = parameters * 16
    activation_bytes = batch * block * width * (depth * 16 + 16) * 4
    logits_bytes = batch * block * vocab * 4
    # Python/PyTorch runtime overhead is substantial relative to a tiny model.
    return round(512 + (parameter_bytes + activation_bytes + logits_bytes) * 1.5 / (1024 * 1024), 1)
