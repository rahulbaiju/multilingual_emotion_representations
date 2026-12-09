# EmoLang CPU/GPU environment setup

This repository uses two environment files in the project root:

- `environment-cpu.yml` — CPU analysis, probing, and manuscript visualisation (Linux/WSL2).
- `environment-gpu.yml` — GPU translation and model activation extraction (compatible NVIDIA CUDA host).

Create environments from a **terminal**, not from a running notebook. The environment names are defined inside the YAML files. Commands below match the current uploaded configurations; package installation still depends on the host and Conda solver.

## A. Linux/WSL2 CPU (`emolang-cpu_23Nov2026_V6`)

Open a WSL/Ubuntu terminal, go to the repository root, and run (replace `/path/to/` with the actual parent directory):

```bash
cd /path/to/multilingual_emotion_representations
conda config --set channel_priority strict
conda env create -f environment-cpu.yml
conda activate emolang-cpu_23Nov2026_V6
python -m ipykernel install --user \
  --name emolang-cpu_23Nov2026_V6 \
  --display-name "Python (EmoLang CPU V6)"
python check_cpu_ovr.py
```

The CPU YAML uses `conda-forge` and OpenBLAS. It includes NumPy, SciPy, scikit-learn, Matplotlib, Jupyter, and `colorspacious` for the accessibility previews in Notebook 007.

**Select `Python (EmoLang CPU V6)`** as the Jupyter or VS Code notebook kernel. The supplied CPU YAML is written for Linux/WSL2; native Windows installation is not covered by these instructions.

If Conda cannot solve the environment, save the error message and check the pinned package versions. Do not remove the OpenBLAS restriction or set `KMP_DUPLICATE_LIB_OK=TRUE` merely to hide an error. The CPU smoke test checks numerical-library imports and parallel linear-probe behaviour; a pass does not replace running the actual notebooks.

## B. GPU (`emolang-gpu_26Oct2026_V1`)

Use a terminal on a compatible NVIDIA GPU machine (for example, a Linux CUDA host or a suitably configured Windows system). Make sure Conda is available. First check the GPU and driver:

```bash
nvidia-smi
```

Then, from the repository root:

```bash
cd /path/to/multilingual_emotion_representations
conda config --set channel_priority strict
conda env create -f environment-gpu.yml
conda activate emolang-gpu_26Oct2026_V1

# Install CUDA PyTorch before the model-inference requirements.
python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu-inference.txt
python -m pip check

python -m ipykernel install --user \
  --name emolang-gpu_26Oct2026_V1 \
  --display-name "Python (EmoLang GPU V1)"
python check_gpu.py
```

The CUDA 12.8 PyTorch wheels shown here follow the current `requirements-gpu-inference.txt` instructions. Confirm that the host's GPU, driver, operating system, and wheel support this choice before installing; different hosts may need a compatible alternative. The GPU YAML alone **does not install PyTorch**.

The requirements file supplies the model-inference stack, including Transformers, Accelerate, and bitsandbytes. Use the GPU kernel for translation and activation extraction, and the CPU kernel for subsequent analysis and visualisation when appropriate. Do not install or upgrade packages inside a running notebook.

## C. Environment checks and notebook kernels

The repository's `references/cloud_env_setup.py` supports optional environment checks. Use the YAML files and terminal commands above for installation, rather than automatically calling `cloud_env_setup.install_profile(...)` from notebooks.

In any notebook, verify the selected interpreter:

```python
import sys
print(sys.executable)
```

Its path should contain the expected environment name. If an import is missing despite installation, restart the notebook kernel and check the selected kernel again.

## D. Reproducibility checks

1. Run `python check_cpu_ovr.py` or `python check_gpu.py` from the **repository root** in the corresponding environment.
2. Check the environment with `conda list` and, for GPU, `python -m pip check`.
3. Run notebooks in numerical order and confirm that their input files exist. Results under `data/results/` are **not distributed with the repository**; generate them using the preceding notebooks.
4. For Notebook 007, verify that the required saved results are present before rendering or exporting figures to `reports/figures/V1/007/`.
5. Keep the original YAML and requirements files for reproducibility. To record a resolved installation, use `conda env export` or `conda list --explicit` on the machine where it was created.

These checks do not themselves generate or change research results.
