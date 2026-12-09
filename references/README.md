# `references/` — shared code, not an environment installer

The V5 cleanup keeps these helpers intentionally small. Importing these
modules never installs packages, loads language models, downloads checkpoints,
logs into Hugging Face, creates result folders or touches your disk cache.

| File | Role |
|---|---|
| `cloud_env_setup.py` | **Read-only** checks for the currently activated Conda environment; legacy `install_profile`/`install_custom` calls now explain how to migrate instead of running pip inside notebooks. |
| `util.py` | Reproducible project paths, unchanged historical source URLs/names, V5 checkpoint/language defaults, opt-in `.env` loading. |
| `gpu_memory.py` | Process-RAM/VRAM reporting and **explicit, non-destructive** CUDA cache cleanup. |

## First: install once, in a terminal (not in notebooks)

Use the repository-root `environment-cpu.yml`, `environment-gpu.yml` and
`requirements-gpu-inference.txt` and the GPU wheel installation commands in
`cloud_env_setup.print_setup_commands('gpu')`. Existing compatible environments
should **not** be reinstalled merely for running another notebook.

```bash
# From the repository root, with the right Conda env activated:
python references/cloud_env_setup.py --profile gpu --strict
# If you only want installed-package versions, no CUDA initialization:
python references/cloud_env_setup.py --profile gpu --skip-cuda
```

`check_environment('cpu')` is safe in analysis-only notebooks (it does not
import torch). The GPU preflight runs a tiny CUDA operation, not an LLM.

## Notebook import (from `notebooks/` or the repo root)

```python
from pathlib import Path
import sys

repo = Path.cwd().resolve()
if repo.name == "notebooks":
    repo = repo.parent
sys.path.insert(0, str(repo / "references"))

import util
import cloud_env_setup
from gpu_memory import gpu_memory_report, cleanup_gpu

# Optional environment check (does not install anything):
cloud_env_setup.check_environment("gpu", check_cuda=False)
print("Project:", util.PROJECT_ROOT)
```

`util.PROJECT_ROOT` is anchored to `references/util.py`, not to the notebook's
working directory. Legacy `Sources_dict` / `NRC_VAD_source` remain available.

For gated checkpoint access, call `util.load_project_env()` explicitly if you
store `HF_KEY` in the repo-root `.env` file. Existing `HF_TOKEN` has precedence.
**Never print the token or commit `.env`.** The import itself does not log in.

## RunPod: prevent memory accumulation across notebooks

There are **three distinct resource pools**:

1. **GPU VRAM**: model weights, activation tensors, KV caches. Tracked using
   PyTorch `allocated` and `reserved` memory and `nvidia-smi`.
2. **System RAM**: Python model copies, lists of activation arrays, Pandas
   tables, Jupyter variables/output history. RSS is reported when `psutil` is
   installed; otherwise the report omits it without error.
3. **Disk/storage**: model checkpoints in the Hugging Face cache, CSVs and
   saved activations. `cleanup_gpu()` deliberately does **not** remove files.

**Recommended lifecycle in an expensive model notebook:**

```python
# At start (optional):
gpu_memory_report("before")

# ... load model, perform batched inference / extract activations ...
# Save needed results to versioned files BEFORE deleting the model.

# At the end of the model stage (adjust these names to your actual variables):
# del outputs, inputs, model, tokenizer, processor, generated
# Only delete variables that actually exist in your notebook.
cleanup_gpu()
gpu_memory_report("after")
```

For a safer cleanup cell when some variable names are optional:

```python
# Use this in a Jupyter cell after all outputs have been saved.
# Replace with the exact heavy globals used by that notebook.
for name in ("model", "tokenizer", "processor", "batch", "inputs", "generated"):
    globals().pop(name, None)
cleanup_gpu()
```

This optional `globals().pop` example is **explicit**, unlike the old helper
which attempted to delete every variable in its caller frame. Do not delete
objects you still need. For large activation loops, write each chunk to disk,
retain IDs/manifests and discard the in-memory chunk before proceeding.

**When switching to the next notebook:** Save outputs, then **shut down the
previous notebook's kernel in JupyterLab's Running Kernels/Sessions panel**.
Simply closing the browser tab or opening a new notebook does not guarantee
that the old kernel releases CUDA memory. Restarting the notebook's own kernel
is a stronger reset than `empty_cache()`. Avoid shutting down other people's
kernels on a shared RunPod host.

To distinguish VRAM, RAM and storage pressure on RunPod:

```bash
nvidia-smi                            # GPU memory and active GPU processes
free -h                               # system RAM
df -h                                # persistent / temporary disk usage
 du -sh ~/.cache/huggingface/hub      # on-disk HF model cache, if present
```

If your RunPod has a persistent mounted volume, consider setting `HF_HOME`
to a directory on that volume **before starting Python**, so downloaded models
are reused across sessions (for example `export HF_HOME=/workspace/hf-cache`
when `/workspace` is persistent). Do not move caches while a download runs.

Do **not** routinely delete `~/.cache/huggingface`: cached downloads prevent
multi-gigabyte checkpoint re-downloads. Do **not** automatically invoke pip,
`torch.cuda.empty_cache()` on every batch, or CUDA allocator environment tweaks.
Release caches once after a model/language extraction stage. `empty_cache()`
can free unused reserved blocks but **cannot** free tensors still referenced
by live objects or another Jupyter process.

## Scope and safety

- Analysis-only notebooks must load saved results without importing Torch,
  downloading models or checking HF credentials.
- Actual translation or activation extraction must remain **opt-in** and
  record checkpoint, precision/quantization, dataset version and hooks.
- **Quantized laptop smoke tests are not equivalent to full-precision V5
  activation extraction.** Keep the RunPod experimental precision documented.
- No blanket notebook `Run All` that implicitly reinstalls environments or
  reproduces expensive translation/LLM inference.
