# Multilingual Emotion Representations (EmoLang)

## Description

This repository studies how emotion information is represented and transferred across languages in frozen language models. Jupyter notebooks prepare multilingual text data, extract model activations, evaluate linear probes and control experiments, and produce figures and tables for the manuscript. The experiments use Llama, Qwen, and Gemma checkpoints and the MELD, Bhaav, KEmoFact, and CPED datasets.

## Getting Started

### Prerequisites

- Conda or Miniforge installed.
- Linux/WSL2 for the supplied CPU environment; a compatible NVIDIA CUDA system for GPU work.
- Access to the required datasets and model checkpoints. Large data, generated results, and model weights may need to be obtained or created separately.

### Installation & Environment Setup

Use the **two environment files in the repository root**. Run these commands in a terminal from the repository root (after cloning or opening your local checkout). Replace `/path/to/` with the actual parent directory on your machine.

**1. Open the repository**

```bash
cd /path/to/multilingual_emotion_representations
```

**2. Create the CPU environment (Linux/WSL2)**

```bash
conda env create -f environment-cpu.yml
conda activate emolang-cpu_23Nov2026_V6
python -m ipykernel install --user \
  --name emolang-cpu_23Nov2026_V6 \
  --display-name "Python (EmoLang CPU V6)"
```

**3. Create the GPU environment (only if you need GPU processing)**

```bash
conda env create -f environment-gpu.yml
conda activate emolang-gpu_26Oct2026_V1
python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu-inference.txt
python -m pip check
python -m ipykernel install --user \
  --name emolang-gpu_26Oct2026_V1 \
  --display-name "Python (EmoLang GPU V1)"
```

The GPU installation requires a compatible NVIDIA driver and CUDA wheel. Choose the matching CPU or GPU kernel in Jupyter/VS Code. For smoke tests, troubleshooting, and platform-specific instructions, see [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md).

**4. Run the notebooks**

Open JupyterLab or VS Code at the repository root and follow the notebooks in numerical order. The workflow is organised as follows:

| Notebooks | Purpose |
| --- | --- |
| `001a`–`001e` | Data collection, preparation, emotion mapping, balancing, and translations |
| `002a`–`002b` | Preliminary zero-shot tests and results |
| `003a`–`003c` | Model activation extraction (GPU) |
| `004a`–`004d` | Activation and linear-probing analyses |
| `005a`–`005d` | Controls, cross-model analyses, corpus robustness, and text-version sensitivity |
| `006a`–`006f` | Analysis visualisations and checks |
| `007` | Final manuscript figures, supplementary figures, and notebook tables |

**Important:** `data/results/` is not included in the shared repository. The later notebooks, especially `007`, require saved outputs from earlier notebooks. Run the necessary upstream steps first; do not expect a fresh checkout to render all publication figures immediately.

## Project Organization

```text
multilingual_emotion_representations/
├── README.md                         # Project overview
├── ENVIRONMENT_SETUP.md              # CPU/GPU setup and checks
├── LICENSE
├── environment-cpu.yml              # Canonical CPU Conda environment
├── environment-gpu.yml              # Canonical GPU Conda environment
├── requirements-gpu-inference.txt    # Additional GPU Python packages
├── check_cpu_ovr.py                  # CPU numerical/parallelism smoke test
├── check_gpu.py                      # GPU smoke test
├── data/
│   ├── raw/                         # Source inputs
│   ├── external/                    # Third-party inputs
│   ├── interim/                     # Intermediate preparation outputs
│   ├── processed/                   # Prepared datasets and matched text
│   └── results/                     # Generated analysis outputs (not shared)
├── notebooks/
│   ├── 001a–001e                     # Data preparation and translation
│   ├── 002a–002b                     # Preliminary tests
│   ├── 003a–003c                     # Activation extraction
│   ├── 004a–004d                     # Analysis
│   ├── 005a–005d                     # Controls and robustness
│   ├── 006a–006f                     # Visualisation notebooks
│   └── 007                          # Publication visualisations
├── references/
│   ├── cloud_env_setup.py            # Optional environment checking
│   ├── gpu_memory.py                 # GPU memory utilities
│   ├── util.py                       # Shared research utilities
│   └── visualisation_utils.py        # Shared plotting and result utilities
└── reports/
    └── figures/
        └── V1/
            └── 007/                # Latest Notebook 007 figure outputs
```

The numbered notebook ranges above describe the notebook **families**, not literal filenames. Generated results must be recreated using the notebooks; existing figures under `reports/figures/V1/007/` are the publication assets from the latest Notebook 007 run.
