"""Set up or check EmoLang Conda environments and Jupyter kernels.

Run the one-time setup from a JupyterLab TERMINAL (not a notebook cell):
    python references/cloud_env_setup.py --profile gpu --ensure
    python references/cloud_env_setup.py --profile cpu --ensure

Re-running --ensure does not reinstall an existing environment: it verifies
that environment and refreshes the Jupyter kernel registration. Installation
happens only when an environment does not exist.

Inside an already-selected notebook kernel, use read-only checks:
    import cloud_env_setup
    cloud_env_setup.check_environment("gpu")

Without --ensure, this script only checks the CURRENT Python interpreter:
    python references/cloud_env_setup.py --profile gpu --strict

Uses the repository's version-controlled environment-*.yml files and GPU
requirements rather than installing packages from within running notebooks.
Conda/Miniforge must already be installed and available on PATH.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Profile definitions are kept in the repository root.
ENVIRONMENT_FILES = {
    "cpu": "environment-cpu.yml",
    "gpu": "environment-gpu.yml",
}
KERNEL_DISPLAY_NAMES = {
    "cpu": "Python (EmoLang CPU)",
    "gpu": "Python (EmoLang GPU)",
}
CUDA_PYTORCH_PACKAGES = ("torch==2.11.0", "torchvision==0.26.0")
CUDA_WHEEL_INDEX = "https://download.pytorch.org/whl/cu128"

# Distribution (pip/Conda) names, not necessarily module-import names.
# Checking metadata avoids importing a large GPU model or even PyTorch on CPU.
REQUIRED_PACKAGES: dict[str, tuple[str, ...]] = {
    "cpu": (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "joblib",
        "threadpoolctl",
        "pacmap",
        "umap-learn",
        "matplotlib",
        "python-dotenv",
    ),
    "gpu": (
        "torch",
        "torchvision",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "huggingface-hub",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "python-dotenv",
    ),
}

# Baseline actually tested on the user's RTX 5060, not an assertion that no
# other compatible versions exist. Cloud CUDA hosts may use another wheel.
TESTED_GPU_VERSIONS = {
    "torch": "2.11.0",
    "torchvision": "0.26.0",
    "transformers": "4.57.6",
    "accelerate": "1.15.0",
    "bitsandbytes": "0.49.2",
}


def _canonical_profile(profile: str) -> str:
    if profile == "gpu_modern":  # Legacy notebook spelling.
        return "gpu"
    if profile not in REQUIRED_PACKAGES:
        raise ValueError(
            f"Unsupported profile {profile!r}; use 'cpu' or 'gpu'. "
            "The retired 'gpu_legacy' CUDA 11.8 installer is not maintained."
        )
    return profile


def package_version(distribution: str) -> str | None:
    """Read installed distribution metadata without importing the package."""
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def check_environment(
    profile: str = "cpu",
    *,
    check_cuda: bool | None = None,
    strict: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Report dependencies and optionally check CUDA without changing packages.

    GPU mode defaults to a quick real CUDA computation; CPU mode never imports
    torch. This is a preflight, not a replacement for scripts/check_gpu.py or
    the representative CPU OVR test. strict=True raises for missing packages,
    non-working CUDA, or a requested Python major/minor other than 3.11.
    A drift from known GPU version baselines is reported, not forcibly fixed.
    """
    profile = _canonical_profile(profile)
    if check_cuda is None:
        check_cuda = profile == "gpu"
    if check_cuda and profile != "gpu":
        raise ValueError("check_cuda=True is only supported for profile='gpu'")

    packages = {name: package_version(name) for name in REQUIRED_PACKAGES[profile]}
    missing = [name for name, detected in packages.items() if detected is None]
    mismatches = {
        name: {"tested": baseline, "installed": packages[name]}
        for name, baseline in TESTED_GPU_VERSIONS.items()
        if profile == "gpu"
        and packages.get(name) is not None
        and packages[name].split("+", 1)[0] != baseline
    }
    python_ok = sys.version_info[:2] == (3, 11)
    cuda_result: dict[str, Any] | None = None

    if check_cuda:
        cuda_result = {"available": False}
        if packages.get("torch") is not None:
            try:
                import torch  # Lazy: NEVER imported by CPU checks.

                cuda_result["torch_cuda_wheel"] = torch.version.cuda
                cuda_result["available"] = bool(torch.cuda.is_available())
                if cuda_result["available"]:
                    device = torch.cuda.current_device()
                    cuda_result["device"] = torch.cuda.get_device_name(device)
                    cuda_result["compute_capability"] = list(
                        torch.cuda.get_device_capability(device)
                    )
                    # Test an actual kernel, not merely torch.cuda.is_available.
                    x = torch.arange(16, dtype=torch.float32, device="cuda").reshape(
                        4, 4
                    )
                    y = x @ x
                    torch.cuda.synchronize()
                    if not (torch.isfinite(y).all().item() and y[0, 0].item() == 56.0):
                        raise RuntimeError(
                            "CUDA matrix multiplication returned unexpected output"
                        )
                    del x, y
                    cuda_result["kernel_test"] = "passed"
            except Exception as exc:
                cuda_result["available"] = False
                cuda_result["error"] = f"{type(exc).__name__}: {exc}"
        else:
            cuda_result["error"] = "PyTorch not installed"

    ok = (
        not missing and python_ok and (not check_cuda or bool(cuda_result["available"]))
    )
    report = {
        "profile": profile,
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "missing": missing,
        "tested_version_differences": mismatches,
        "cuda": cuda_result,
        "ok": ok,
    }
    if verbose:
        print(f"Environment: {profile.upper()} | Python: {report['python']}")
        print("Executable:", report["python_executable"])
        print("Platform:", report["platform"])
        for name, detected in packages.items():
            print(f"  {name:<20} {detected or 'MISSING'}")
        if not python_ok:
            print("WARNING: Project baseline uses Python 3.11.")
        if mismatches:
            print("NOTE: Versions differ from the tested RTX 5060 baseline:")
            for name, values in mismatches.items():
                print(
                    f"  {name}: installed {values['installed']}; tested {values['tested']}"
                )
        if cuda_result is not None:
            print("CUDA:", cuda_result)
        print(
            "PASS: dependencies and requested device checks"
            if ok
            else "CHECK FAILED: review missing dependencies/Python/CUDA above"
        )

    if strict and not ok:
        raise RuntimeError(
            "Environment check failed. See report above; install/repair packages "
            "from the version-controlled environment files outside Jupyter."
        )
    return report


def print_setup_commands(profile: str = "cpu") -> None:
    """Print explicit one-time setup commands. Does not execute them."""
    profile = _canonical_profile(profile)

    name = _environment_name(PROJECT_ROOT / ENVIRONMENT_FILES[profile])

    if profile == "cpu":
        print("conda env create -f environment-cpu.yml")
        # print("conda activate emolang-cpu_26Oct2026_V1")
    else:
        print("conda env create -f environment-gpu.yml")
        # print("conda activate emolang-gpu_26Oct2026_V1")

    if profile == "gpu":
        print(
            "python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128"
        )
        print("python -m pip install -r requirements-gpu-inference.txt")
    # name = _environment_name(PROJECT_ROOT / ENVIRONMENT_FILES[profile])

    print(
        f'python -m ipykernel install --user --name {name} --display-name "{KERNEL_DISPLAY_NAMES[profile]}"'
    )
    print(
        "Or run this script with --ensure to create if missing and register the kernel."
    )
    print(f"Run from repository root: {PROJECT_ROOT}")


def _environment_name(yaml_file: Path) -> str:
    """Read the top-level Conda environment name without a YAML dependency."""
    if not yaml_file.is_file():
        raise FileNotFoundError(f"Missing environment specification: {yaml_file}")
    for line in yaml_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("name:"):
            name = line.partition(":")[2].strip().strip("\"'")
            if name:
                return name
    raise ValueError(f"No 'name:' field in {yaml_file}")


def _run_command(command: list[str]) -> None:
    """Execute an explicit setup command, propagating failures."""
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def ensure_environment(profile: str = "gpu", *, check_cuda: bool = True) -> str:
    """Create a missing Conda environment, register its kernel, and check it.

    Invoke explicitly from a terminal. Existing environments are NEVER
    updated, repaired, overwritten, or silently replaced with CPU packages.
    This function will not execute inside a running Jupyter kernel.

    Returns the environment name as defined in its version-controlled YAML.
    """
    profile = _canonical_profile(profile)
    if "ipykernel" in sys.modules:
        raise RuntimeError(
            "Environment installation is disabled inside a live Jupyter kernel. "
            "Open a JupyterLab terminal and run this script with --ensure."
        )

    conda = shutil.which("conda")
    if not conda:
        raise RuntimeError(
            "Conda was not found on PATH. Install Miniforge/Conda first, "
            "then run this command in a JupyterLab terminal."
        )

    yaml_file = PROJECT_ROOT / ENVIRONMENT_FILES[profile]
    name = _environment_name(yaml_file)
    # conda env list --json provides environment paths reliably on Linux/Windows.
    response = subprocess.run(
        [conda, "env", "list", "--json"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    known_paths = json.loads(response.stdout).get("envs", [])
    exists = any(Path(path).name == name for path in known_paths)

    if not exists:
        print(f"Creating {name!r} from {yaml_file.name} ...", flush=True)
        _run_command([conda, "env", "create", "-f", str(yaml_file), "-y"])
        if profile == "gpu":
            requirements = PROJECT_ROOT / "requirements-gpu-inference.txt"
            if not requirements.is_file():
                raise FileNotFoundError(
                    f"Missing GPU requirements file: {requirements}"
                )
            _run_command(
                [
                    conda,
                    "run",
                    "-n",
                    name,
                    "python",
                    "-m",
                    "pip",
                    "install",
                    *CUDA_PYTORCH_PACKAGES,
                    "--index-url",
                    CUDA_WHEEL_INDEX,
                ]
            )
            _run_command(
                [
                    conda,
                    "run",
                    "-n",
                    name,
                    "python",
                    "-m",
                    "pip",
                    "install",
                    "-r",
                    str(requirements),
                ]
            )
            _run_command(
                [
                    conda,
                    "run",
                    "-n",
                    name,
                    "python",
                    "-m",
                    "pip",
                    "check",
                ]
            )
    else:
        print(
            f"Environment {name!r} already exists; skipping installation.", flush=True
        )

    # Check in the TARGET environment, not the interpreter running this script.
    check_command = [
        conda,
        "run",
        "-n",
        name,
        "python",
        str(Path(__file__).resolve()),
        "--profile",
        profile,
        "--strict",
    ]
    if profile == "gpu" and not check_cuda:
        check_command.append("--skip-cuda")
    _run_command(check_command)

    # User kernelspecs may be ephemeral even if the Conda env persists on a
    # RunPod volume. Refresh this small registration on every explicit --ensure.
    _run_command(
        [
            conda,
            "run",
            "-n",
            name,
            "python",
            "-m",
            "ipykernel",
            "install",
            "--user",
            "--name",
            name,
            "--display-name",
            KERNEL_DISPLAY_NAMES[profile],
        ]
    )
    print(f"Ready: select '{KERNEL_DISPLAY_NAMES[profile]}' in JupyterLab.")
    return name


def install_profile(profile: str = "gpu_modern", fallback_to_cpu: bool = False) -> None:
    """Retired legacy API: deliberately refuses notebook-side installation."""
    raise RuntimeError(
        "cloud_env_setup.install_profile() is retired: it would mutate a tested "
        "environment. Create/activate the Conda environment from the root YAML, "
        "then call cloud_env_setup.check_environment('cpu' or 'gpu'). "
        "The old fallback_to_cpu behaviour is intentionally disabled."
    )


def install_custom(*args: Any, **kwargs: Any) -> None:
    """Retired legacy API; kept only to give an actionable migration error."""
    raise RuntimeError(
        "cloud_env_setup.install_custom() is retired. Do not run pip upgrades "
        "inside notebooks; maintain YAML/requirements and install from a terminal."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=("cpu", "gpu", "gpu_modern"), default="cpu"
    )
    parser.add_argument(
        "--ensure",
        action="store_true",
        help="Create environment if missing, register Jupyter kernel, check target environment",
    )
    parser.add_argument(
        "--skip-cuda",
        action="store_true",
        help="Report package versions only; do not initialise the GPU",
    )
    parser.add_argument(
        "--strict", action="store_true", help="Exit nonzero on failed checks"
    )
    parser.add_argument(
        "--setup-commands",
        action="store_true",
        help="Print installation commands, then exit without installing",
    )
    args = parser.parse_args()
    if args.setup_commands:
        print_setup_commands(args.profile)
        return 0
    if args.ensure:
        try:
            ensure_environment(args.profile, check_cuda=not args.skip_cuda)
        except (
            RuntimeError,
            FileNotFoundError,
            ValueError,
            subprocess.CalledProcessError,
        ) as exc:
            print("SETUP FAILED:", exc, file=sys.stderr)
            return 1
        return 0
    try:
        report = check_environment(
            args.profile,
            check_cuda=False if args.skip_cuda else None,
            strict=args.strict,
        )
    except RuntimeError as exc:
        print("ERROR:", exc, file=sys.stderr)
        return 1
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
