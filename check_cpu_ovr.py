"""Check CPU dependencies, native OpenMP libraries, and actual OVR n_jobs=4.

Run in a FRESH terminal Python process, never after importing other native tools
in an existing Jupyter kernel. Does not touch project datasets or fit research probes.
"""

from __future__ import annotations

import os
import sys
import platform

# Reject an existing duplicate-OpenMP override.
if os.environ.get("KMP_DUPLICATE_LIB_OK", "").strip().upper() in ("1", "TRUE"):
    raise RuntimeError(
        "KMP_DUPLICATE_LIB_OK is enabled externally. "
        "Remove the override before testing."
    )

# Prevent threadpoolctl from enabling the override on import.
os.environ["KMP_DUPLICATE_LIB_OK"] = "FALSE"

# Set thread caps before importing NumPy / SciPy / scikit-learn / PaCMAP.
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


def report_libraries(stage: str) -> None:
    libs = threadpool_info()
    print(f"\n--- Native libraries: {stage} ---", flush=True)
    for item in libs:
        print(
            {
                key: item.get(key)
                for key in ("prefix", "internal_api", "filepath", "num_threads")
            },
            flush=True,
        )
    prefixes = {str(item.get("prefix", "")).lower() for item in libs}
    if "libomp" in prefixes and "libiomp" in prefixes:
        raise RuntimeError(
            "Intel libiomp and LLVM libomp are loaded together. "
            "Do NOT silence this via KMP_DUPLICATE_LIB_OK."
        )
    if any(item.get("internal_api") == "mkl" for item in libs):
        print(
            "WARNING: MKL is loaded despite the intended OpenBLAS profile.", flush=True
        )


def main() -> None:
    print("Python:", sys.executable)
    print("System:", platform.platform())
    print(
        "Threads:",
        {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS",
            )
        },
    )

    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import StandardScaler
    import pacmap  # noqa: F401  # Recreate typical geometry-tool import side effects.
    import umap  # noqa: F401

    report_libraries("after the actual scientific imports")
    x, y = make_classification(
        n_samples=2000,
        n_features=80,
        n_informative=35,
        n_redundant=10,
        n_classes=5,
        n_clusters_per_class=1,
        random_state=123,
    )
    x = StandardScaler().fit_transform(x)

    def fit_and_predict(n_jobs: int):
        model = OneVsRestClassifier(
            LogisticRegression(
                solver="liblinear",
                l1_ratio=0,
                # penalty="l2",
                C=1.0,
                max_iter=1000,
                tol=1e-4,
                random_state=123,
            ),
            n_jobs=n_jobs,
        )
        with threadpool_limits(limits=1):
            model.fit(x, y)
            return model.predict(x)

    print("\nFitting 5-class OVR with n_jobs=1 ...", flush=True)
    pred_serial = fit_and_predict(1)
    print("Fitting 5-class OVR with n_jobs=4 ...", flush=True)
    pred_parallel = fit_and_predict(4)
    report_libraries("after both classifier fits")
    disagreements = int(np.count_nonzero(pred_serial != pred_parallel))
    print("Prediction disagreements (n_jobs=1 vs 4):", disagreements)
    if disagreements:
        raise RuntimeError(
            "Different predictions: inspect numerical consistency before use."
        )
    print("PASS: this environment completed the representative four-worker OVR test.")
    print(
        "This does not yet validate the complete research notebook or guarantee all workloads are stable."
    )


if __name__ == "__main__":
    main()
