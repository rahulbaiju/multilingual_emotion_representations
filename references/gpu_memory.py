"""Small, explicit memory diagnostics and cleanup helpers for GPU notebooks.

Supports CUDA PyTorch on Windows and Linux/RunPod. Safe to import without
loading PyTorch, allocating a CUDA context, installing packages or downloading
model files. PyTorch and psutil are imported only if a function is called.

Important: `cleanup_gpu()` does NOT delete notebook variables, tensors or
models, stop *other* Jupyter kernels, clear Hugging Face disk downloads, or
free memory referenced by live objects. Delete your model/batches/outputs in
the notebook first, then call this helper. Restart/shut down previous kernels
when moving between notebooks on a shared GPU.
"""
from __future__ import annotations

import gc
import os
from typing import Any

_MIB = 1024 ** 2


def gpu_memory_report(label: str = "", *, device: int = 0,
                      verbose: bool = True) -> dict[str, Any]:
    """Report this process's RAM and PyTorch GPU usage plus device-wide free VRAM.

    `allocated_mib` represents tensors owned by THIS process's PyTorch allocator.
    `reserved_mib` includes the allocator's idle cache. `device_free_mib`
    reflects all CUDA users on this device (including other Jupyter kernels).
    Process RAM is omitted if psutil isn't installed. No cache is cleared.
    """
    report: dict[str, Any] = {
        "label": label, "pid": os.getpid(), "process_ram_mib": None,
        "cuda_available": False, "device": device,
    }
    try:
        import psutil  # optional: commonly supplied by JupyterLab
    except ImportError:
        pass
    else:
        report["process_ram_mib"] = round(
            psutil.Process(os.getpid()).memory_info().rss / _MIB, 1
        )

    try:
        import torch
    except ImportError:
        report["cuda_note"] = "PyTorch is not installed"
    else:
        if torch.cuda.is_available():
            if device < 0 or device >= torch.cuda.device_count():
                raise ValueError(f"CUDA device {device} does not exist")
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
            report.update({
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(device),
                "device_total_mib": round(total_bytes / _MIB, 1),
                "device_free_mib": round(free_bytes / _MIB, 1),
                "allocated_mib": round(allocated / _MIB, 1),
                "reserved_mib": round(reserved / _MIB, 1),
                "unused_cache_mib": round(max(0, reserved - allocated) / _MIB, 1),
                "peak_allocated_mib": round(
                    torch.cuda.max_memory_allocated(device) / _MIB, 1
                ),
            })
        else:
            report["cuda_note"] = "CUDA is unavailable in this process"

    if verbose:
        prefix = f"[{label}] " if label else ""
        msg = f"{prefix}PID={report['pid']}"
        if report["process_ram_mib"] is not None:
            msg += f" | process RAM={report['process_ram_mib']:,.1f} MiB"
        if report["cuda_available"]:
            msg += (
                f" | CUDA allocated={report['allocated_mib']:,.1f} MiB"
                f" reserved={report['reserved_mib']:,.1f} MiB"
                f" free(device-wide)={report['device_free_mib']:,.1f} MiB"
                f" peak={report['peak_allocated_mib']:,.1f} MiB"
            )
        else:
            msg += f" | {report.get('cuda_note', 'CUDA unavailable')}"
        print(msg)
    return report


def cleanup_gpu(*, device: int = 0, verbose: bool = True,
                collect_ipc: bool = False) -> dict[str, Any]:
    """Collect orphaned Python objects and release *unused* PyTorch GPU cache.

    Call AFTER `del model, inputs, outputs, ...` and after saving data to disk.
    Only affects the calling Python process. If allocated memory remains high,
    other references may still exist (including Jupyter's output history).

    `collect_ipc=False` is deliberate: torch.cuda.ipc_collect() is not needed
    for ordinary single-process inference; enable only when explicitly using
    CUDA inter-process sharing, and only if supported on this platform.
    """
    before = gpu_memory_report("before cleanup", device=device, verbose=False)
    collected = gc.collect()
    try:
        import torch
    except ImportError:
        pass
    else:
        if torch.cuda.is_initialized() and torch.cuda.is_available():
            if device < 0 or device >= torch.cuda.device_count():
                raise ValueError(f"CUDA device {device} does not exist")
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            if collect_ipc:
                torch.cuda.ipc_collect()
    after = gpu_memory_report("after cleanup", device=device, verbose=False)
    if verbose:
        print(f"Collected {collected} unreachable Python objects.")
        if after["cuda_available"]:
            print(
                f"CUDA allocated: {before.get('allocated_mib', 0):,.1f} -> "
                f"{after['allocated_mib']:,.1f} MiB | "
                f"reserved: {before.get('reserved_mib', 0):,.1f} -> "
                f"{after['reserved_mib']:,.1f} MiB"
            )
            if after["allocated_mib"] > 256:
                print(
                    "NOTE: Some CUDA tensors may still be referenced. "
                    "Delete notebook variables/outputs or shut down the old kernel."
                )
        else:
            print(after.get("cuda_note", "No CUDA allocator is active."))
    return {"collected_objects": collected, "before": before, "after": after}


# Familiar alias for older notebooks. Does not delete any live objects.
clear_gpu_cache = cleanup_gpu
