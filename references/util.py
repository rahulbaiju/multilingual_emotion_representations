"""Small shared paths, source references and configuration for EmoLangRep.

Compatibility with existing notebooks is intentional:
    PROJECT_ROOT, DATA_DIR, Sources_dict, NRC_VAD_source

Importing this module never installs packages, loads models, downloads data, logs
into Hugging Face, or creates directories. Run notebooks from either the project
root or notebooks/: paths remain anchored to this file's location.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


# Anchor paths to the repository rather than Path.cwd().parent. This supports
# VS Code, JupyterLab, standalone scripts, Windows and RunPod alike.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REFERENCES_DIR = PROJECT_ROOT / "references"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
RESULTS_DIR = DATA_DIR / "results"

# Proposed primary V5 dataset label. This is a namespace/default, NOT a claim
# that the dataset has been regenerated or that source identities are fixed.
DATASET_VERSION = "nllb_direct_v1"
RESULTS_V5_DIR = RESULTS_DIR / f"v5_{DATASET_VERSION}"

# Preserve the source URLs and public names from the existing util.py. Some
# GitHub URLs are HTML/blob links; download notebook 001a already handles their
# raw-file conversion. The sources have not been re-verified here.

Sources_dict = {
    "meld": [
        "https://github.com/declare-lab/MELD/blob/master/data/MELD/dev_sent_emo.csv",
        "https://github.com/declare-lab/MELD/blob/master/data/MELD/test_sent_emo.csv",
        "https://github.com/declare-lab/MELD/blob/master/data/MELD/train_sent_emo.csv",
    ],
    "cped": [
        "https://github.com/scutcyr/CPED/blob/main/data/CPED/speakers.txt",
        "https://github.com/scutcyr/CPED/blob/main/data/CPED/test_split.csv",
        "https://github.com/scutcyr/CPED/blob/main/data/CPED/train_split.csv",
        "https://github.com/scutcyr/CPED/blob/main/data/CPED/valid_split.csv",
    ],
    "kemofact": [
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-023-45386-8/MediaObjects/41598_2023_45386_MOESM1_ESM.csv",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-023-45386-8/MediaObjects/41598_2023_45386_MOESM2_ESM.csv",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-023-45386-8/MediaObjects/41598_2023_45386_MOESM3_ESM.csv",
    ],
    "bhaav": [
        "https://zenodo.org/records/3457467/files/Datasets-20190922T151602Z-001.zip?download=1"
    ],
}

# Optional conventional alias; old notebooks still use Sources_dict.
SOURCES = Sources_dict
NRC_VAD_source = "https://github.com/Priya22/EmotionDynamics/blob/master/code/uedLib/lexicons/NRC-VAD-Lexicon.csv"

# Centralise only known checkpoint IDs; experiment-dependent choices (capture
# hook, layer, quantisation, pooling, class schema) stay in the notebooks and
# must be recorded in each output's run manifest.
MODEL_IDS = {
    "llama": "meta-llama/Llama-3.2-3B-Instruct",
    "nllb": "facebook/nllb-200-distilled-1.3B",
    "qwen": "Qwen/Qwen3-4B-Instruct-2507",
    "gemma": "google/gemma-3-4b-it",
}
NLLB_ALTERNATIVE_CHECKPOINT = "facebook/nllb-200-1.3B"

# 'zho_Hans' presumes Simplified Chinese CPED input: confirm script before
# making final dataset translations, as required by the V5 plan.
NLLB_LANGUAGE_CODES = {
    "english": "eng_Latn",
    "hindi": "hin_Deva",
    "korean": "kor_Hang",
    "chinese_simplified": "zho_Hans",
}


def project_path(*parts: str | os.PathLike[str]) -> Path:
    """Build a project-root-relative path without accessing the filesystem."""
    return PROJECT_ROOT.joinpath(*parts)


def data_path(*parts: str | os.PathLike[str]) -> Path:
    """Build a data-root-relative path without creating directories."""
    return DATA_DIR.joinpath(*parts)


def results_path(
    *parts: str | os.PathLike[str], dataset_version: str = DATASET_VERSION
) -> Path:
    """Build a V5 result path, e.g. results_path('activations', 'llama')."""
    if not dataset_version or "/" in dataset_version or "\\" in dataset_version:
        raise ValueError("dataset_version must be a nonempty single directory name")
    return RESULTS_DIR.joinpath(f"v5_{dataset_version}", *parts)


def load_project_env(*, override: bool = False) -> bool:
    """Load the repository's .env, if present, without exposing its contents.

    Supports the legacy HF_KEY used by older notebooks and standard HF_TOKEN
    used by Hugging Face. An already-set HF_TOKEN takes precedence. This is an
    explicit opt-in function; merely importing util.py never loads credentials.

    Returns True if a .env file was present and loaded, else False.
    Requires python-dotenv, included in both Conda environments.
    """
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError("Install python-dotenv in your Conda environment") from exc

    env_file = PROJECT_ROOT / ".env"
    loaded = bool(env_file.is_file() and load_dotenv(env_file, override=override))
    if not os.environ.get("HF_TOKEN") and os.environ.get("HF_KEY"):
        os.environ["HF_TOKEN"] = os.environ["HF_KEY"]
    return loaded


def get_hf_token(*, required: bool = False) -> Optional[str]:
    """Read (but never print) an already-loaded token from the environment.

    Call load_project_env() first if credentials are stored in .env. A token
    does not itself grant access to gated models without accepted licence terms.
    """
    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_KEY")
    if required and not token:
        raise RuntimeError(
            "No Hugging Face token found. Set HF_TOKEN or legacy HF_KEY in "
            "the repository .env, then call util.load_project_env()."
        )
    return token
