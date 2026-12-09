"""GPU and model-load smoke tests for EmoLangRep (Windows / RunPod Linux).

Default: only check CUDA and installed dependencies; DO NOT download models.
Explicitly request models, e.g.:
    python scripts/check_gpu.py --models llama nllb qwen gemma
    python scripts/check_gpu.py --all-models
    python scripts/check_gpu.py --models nllb --nllb-checkpoint facebook/nllb-200-1.3B
    python scripts/check_gpu.py --all-models --quantization none  # cloud: enough VRAM needed

Each model is loaded, tested and released BEFORE the next model loads. On an
8-GB RTX 5060 the default 'auto' mode uses NF4 4-bit for Llama, Qwen, Gemma,
while keeping NLLB in FP16. Quantized inference is ONLY a hardware smoke test;
research translations/activations must use the chosen experimental precision.

One-time prerequisites:
    conda env create -f environment-gpu.yml
    conda activate emolang-gpu
    python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -r requirements-gpu-inference.txt
    hf auth login  # needed if accessing gated Llama/Gemma checkpoints

Run from the repository root, or use an absolute path to this file.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Locate the repository .env file
PROJECT_ROOT = Path(__file__).resolve().parent

if not (PROJECT_ROOT / ".env").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

load_dotenv(PROJECT_ROOT / ".env")

# Support existing notebook convention (HF_KEY)
# and standard Hugging Face authentication (HF_TOKEN).
if not os.getenv("HF_TOKEN") and os.getenv("HF_KEY"):
    os.environ["HF_TOKEN"] = os.environ["HF_KEY"]


import argparse
import gc
import platform
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version

MODEL_IDS = {
    "llama": "meta-llama/Llama-3.2-3B-Instruct",
    "nllb": "facebook/nllb-200-distilled-1.3B",
    "qwen": "Qwen/Qwen3-4B-Instruct-2507",
    "gemma": "google/gemma-3-4b-it",
}
NLLB_OPTIONS = (
    "facebook/nllb-200-distilled-1.3B",
    "facebook/nllb-200-1.3B",
)


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "NOT INSTALLED"


def mib(nbytes: int) -> str:
    return f"{nbytes / (1024**2):,.0f} MiB"


def gpu_mem(torch, stage: str) -> None:
    free, total = torch.cuda.mem_get_info(0)
    print(
        f"[{stage}] GPU total={mib(total)}, free={mib(free)}, "
        f"allocated={mib(torch.cuda.memory_allocated(0))}, "
        f"reserved={mib(torch.cuda.memory_reserved(0))}",
        flush=True,
    )


def preflight(torch) -> None:
    import transformers
    import accelerate
    import bitsandbytes  # noqa: F401  # Verify optional 4-bit backend is importable.

    print("Python:", sys.version.split()[0], "at", sys.executable)
    print("OS:", platform.platform())
    for pkg in (
        "torch",
        "torchvision",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "huggingface-hub",
        "sentencepiece",
        "safetensors",
        "protobuf",
    ):
        print(f"  {pkg}: {package_version(pkg)}")
    print("PyTorch CUDA wheel version:", torch.version.cuda)
    print("Transformers import:", transformers.__version__)
    print("Accelerate import:", accelerate.__version__)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Verify NVIDIA driver, activated Conda environment "
            "and installed CUDA-enabled torch wheel. CPU fallback is intentionally disabled."
        )
    print("GPU count:", torch.cuda.device_count())
    print("GPU 0:", torch.cuda.get_device_name(0))
    print("Compute capability:", torch.cuda.get_device_capability(0))
    print("PyTorch built-in architectures:", torch.cuda.get_arch_list())
    capability = torch.cuda.get_device_capability(0)
    if capability >= (12, 0) and "sm_120" not in torch.cuda.get_arch_list():
        print(
            "WARNING: Blackwell sm_120 not listed. Test actual CUDA kernels carefully."
        )
    # Isomorphic to real compute, not just a CUDA availability check. This
    # detects some RTX 50-series setups that can allocate but cannot run kernels.
    a = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
    b = a @ a
    torch.cuda.synchronize()
    assert torch.isfinite(b).all().item()
    assert b[0, 0].item() == 56.0, b[0, 0].item()
    del a, b
    torch.cuda.empty_cache()
    gpu_mem(torch, "CUDA kernels passed")


def dtype_for_gpu(torch):
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def quant_config(torch, enabled: bool):
    if not enabled:
        return None
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype_for_gpu(torch),
    )


def count_quant_layers(model) -> int:
    from bitsandbytes.nn import Linear4bit

    return sum(isinstance(module, Linear4bit) for module in model.modules())


def model_test(
    model_key: str,
    torch,
    *,
    nllb_checkpoint: str,
    quantization: str,
    quantize_nllb: bool,
    max_new_tokens: int,
    local_files_only: bool,
) -> None:
    """Keep references in this function so they disappear before the next test."""
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        AutoModelForSeq2SeqLM,
        AutoProcessor,
        Gemma3ForConditionalGeneration,
    )

    model_id = nllb_checkpoint if model_key == "nllb" else MODEL_IDS[model_key]
    vram_total_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if model_key == "nllb":
        use_4bit = quantize_nllb
    elif quantization == "4bit":
        use_4bit = True
    elif quantization == "none":
        use_4bit = False
    else:
        use_4bit = vram_total_gib <= 12.0

    dtype = torch.float16 if model_key == "nllb" else dtype_for_gpu(torch)
    quant = quant_config(torch, use_4bit)
    kwargs = {
        "dtype": dtype,
        "device_map": {"": 0},  # GPU only; do not silently offload to CPU or disk.
        "local_files_only": local_files_only,
        "low_cpu_mem_usage": True,
    }
    if quant is not None:
        kwargs["quantization_config"] = quant

    model = None
    tokenizer = None
    processor = None
    batch = None
    generated = None
    print(f"\n--- {model_key.upper()}: {model_id} ---", flush=True)
    print(
        f"Mode: {'4-bit NF4' if use_4bit else 'FP16/BF16'}, "
        f"dtype={dtype}, GPU memory={vram_total_gib:.1f} GiB",
        flush=True,
    )
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        gpu_mem(torch, "before load")

        if model_key == "nllb":
            # Native Hindi -> English, consistent with explicit NLLB language codes.
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                src_lang="hin_Deva",
                local_files_only=local_files_only,
            )
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **kwargs)
            model.eval()
            batch = tokenizer(
                "मुझे आज बहुत खुशी हो रही है।",
                return_tensors="pt",
                truncation=False,
            ).to("cuda:0")
            target_id = tokenizer.convert_tokens_to_ids("eng_Latn")
            if target_id is None or target_id == tokenizer.unk_token_id:
                raise RuntimeError("NLLB target eng_Latn is absent from tokenizer.")
            with torch.inference_mode():
                generated = model.generate(
                    **batch,
                    forced_bos_token_id=target_id,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            response = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        else:
            if model_key == "gemma":
                # Gemma 3 4B is a multimodal architecture; use the actual
                # conditional-generation class + processor in text-only mode.
                processor = AutoProcessor.from_pretrained(
                    model_id,
                    local_files_only=local_files_only,
                )
                model = Gemma3ForConditionalGeneration.from_pretrained(
                    model_id, **kwargs
                )
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Reply with one short greeting."}
                        ],
                    }
                ]
                batch = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to("cuda:0")
                decode = processor.decode
            else:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_id,
                    local_files_only=local_files_only,
                )
                model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
                messages = [
                    {"role": "user", "content": "Reply with one short greeting."}
                ]
                # Qwen3-2507 is already a non-thinking instruct model;
                # do not add enable_thinking=False.
                batch = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to("cuda:0")
                decode = tokenizer.decode
            model.eval()
            prompt_len = batch["input_ids"].shape[-1]
            with torch.inference_mode():
                generated = model.generate(
                    **batch,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            response = decode(generated[0][prompt_len:], skip_special_tokens=True)

        torch.cuda.synchronize()
        if use_4bit:
            n_linear4 = count_quant_layers(model)
            print("Quantized Linear4bit layers:", n_linear4)
            if n_linear4 == 0:
                raise RuntimeError(
                    "Requested 4-bit load, but no 4-bit linear layers detected."
                )
        print("Generated output:", repr(response.strip()[:400]))
        if not response.strip():
            raise RuntimeError(
                "Model produced empty output; review template and generation settings."
            )
        print("Peak PyTorch CUDA allocation:", mib(torch.cuda.max_memory_allocated(0)))
        gpu_mem(torch, "after inference")
        print(f"PASS: {model_key} loaded and generated.", flush=True)
    finally:
        # No model references survive into the next test. Model downloading is
        # cached ON DISK by Hugging Face; GPU memory is explicitly released.
        del generated, batch, model, processor, tokenizer, quant
        gc.collect()
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except RuntimeError:
            pass
        gpu_mem(torch, f"after {model_key} cleanup")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--models",
        nargs="+",
        choices=tuple(MODEL_IDS),
        help="Explicit models to download, load, test and unload.",
    )
    selection.add_argument(
        "--all-models",
        action="store_true",
        help="Run all four model smoke tests sequentially.",
    )
    parser.add_argument(
        "--quantization",
        choices=("auto", "4bit", "none"),
        default="auto",
        help="Decoder-only models: auto uses NF4 <=12 GiB; 'none' uses FP16/BF16.",
    )
    parser.add_argument(
        "--quantize-nllb",
        action="store_true",
        help="Optional 4-bit NLLB smoke test ONLY, not research translation default.",
    )
    parser.add_argument(
        "--nllb-checkpoint", choices=NLLB_OPTIONS, default=NLLB_OPTIONS[0]
    )
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not download; load models only from local HF cache.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_new_tokens < 1 or args.max_new_tokens > 128:
        raise ValueError("--max-new-tokens must be between 1 and 128.")
    import torch

    preflight(torch)
    chosen = list(MODEL_IDS) if args.all_models else list(args.models or [])
    if not chosen:
        print(
            "PASS: CUDA preflight only (no models downloaded). Use --all-models to test them."
        )
        return 0

    statuses = {}
    for key in dict.fromkeys(chosen):
        try:
            model_test(
                key,
                torch,
                nllb_checkpoint=args.nllb_checkpoint,
                quantization=args.quantization,
                quantize_nllb=args.quantize_nllb,
                max_new_tokens=args.max_new_tokens,
                local_files_only=args.local_files_only,
            )
            statuses[key] = "PASS"
        except Exception as exc:
            statuses[key] = f"FAIL ({type(exc).__name__}: {exc})"
            print(f"\nERROR testing {key}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc(limit=4)
            print(
                "If gated (Llama/Gemma), accept the model licence and use `hf auth login`."
            )
            print(
                "If CUDA OOM: close GPU apps, try --models individually, or use a larger GPU."
            )
            print(
                "Do not silently enable CPU offload or change quantization for research results."
            )
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    print("\n=== MODEL TEST SUMMARY ===")
    for key, status in statuses.items():
        print(f"{key:>6}: {status}")
    return 0 if all(s == "PASS" for s in statuses.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
