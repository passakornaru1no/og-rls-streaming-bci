"""Full Reproducibility Runner for Optical-Gated RLS EEG Research Pipeline.

Orchestrates deterministic execution and JSON validation across:
  - Experiment 1 (``research/exp1_benchmark.py`` -> ``results/exp1_metrics.json``)
  - Experiment 2 (``research/exp2_rate_ablation.py`` -> ``results/exp2_metrics.json``)
  - Experiment 3 (``research/exp3_ubm_fidelity.py`` -> ``results/exp3_metrics.json``)
  - IEEE 300-DPI Figures (``research/generate_figures_m3.py`` + ``research/generate_figures_m4.py``)

Usage examples:
  .venv/bin/python run_all_experiments.py --exp 1 2 3 --figures --skip-download
  .venv/bin/python run_all_experiments.py --exp 3 --quick --skip-download
  .venv/bin/python run_all_experiments.py --validate-only
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
DATA_EEGEYENET_DIR = REPO_ROOT / "data" / "eegeyenet"
MODEL_DIR = REPO_ROOT / "data" / "models" / "universal-brain-base"


def _assert_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite_json(v, f"{path}[{i}]")


def validate_existing_json_artifacts(exp_ids: List[int]) -> Dict[str, Any]:
    """Validate existence, JSON integrity, zero NaNs, and core OG-RLS invariants."""
    report: Dict[str, Any] = {}
    file_map = {
        1: RESULTS_DIR / "exp1_metrics.json",
        2: RESULTS_DIR / "exp2_metrics.json",
        3: RESULTS_DIR / "exp3_metrics.json",
    }
    for eid in exp_ids:
        fpath = file_map[eid]
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing verified JSON artifact for Exp {eid}: {fpath}")
        data = json.loads(fpath.read_text(encoding="utf-8"))
        _assert_finite_json(data, f"exp{eid}")
        if not data.get("zero_nan_verified", False):
            raise ValueError(f"zero_nan_verified not True in {fpath}")
        if eid == 3:
            og_semi = data["semi_synthetic"]["methods"]["optical_gated_rls"]
            if og_semi["fixation_cos_sim_vs_raw_cond"]["min"] != 1.0:
                raise ValueError("Exp 3 OG-RLS semi-synthetic fixation cosine similarity != 1.0")
        report[f"exp{eid}"] = {
            "path": str(fpath),
            "size_bytes": int(fpath.stat().st_size),
            "zero_nan_verified": True,
        }
    return report


def _ensure_prerequisites(*, exp_ids: List[int], skip_download: bool) -> None:
    if not skip_download:
        if any(e in (1, 2, 3) for e in exp_ids):
            mat_files = list(DATA_EEGEYENET_DIR.glob("*.mat")) if DATA_EEGEYENET_DIR.is_dir() else []
            if len(mat_files) < 25:
                from research.eegeyenet_loader import download_eegeyenet_subset

                print("[Runner] Downloading open-access EEGEyeNet subset...", flush=True)
                download_eegeyenet_subset(output_dir=DATA_EEGEYENET_DIR)
    else:
        if any(e in (1, 2, 3) for e in exp_ids):
            if not DATA_EEGEYENET_DIR.is_dir() or not list(DATA_EEGEYENET_DIR.glob("*.mat")):
                raise FileNotFoundError(
                    f"--skip-download set, but no EEGEyeNet .mat files found in {DATA_EEGEYENET_DIR}"
                )
        if 3 in exp_ids and not (MODEL_DIR / "model.safetensors").is_file():
            print(
                f"[Runner] Note: {MODEL_DIR / 'model.safetensors'} not found locally; "
                "Exp 3 will attempt load or documented fallback.",
                flush=True,
            )


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic End-to-End Reproducibility Runner (Exp 1, Exp 2, Exp 3 & IEEE Figures)."
    )
    parser.add_argument(
        "--exp",
        type=int,
        nargs="*",
        choices=(1, 2, 3),
        default=[1, 2, 3],
        help="Experiment IDs to execute (default: 1 2 3).",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Regenerate all 300-DPI IEEE publication figures (Fig. 1, Fig. 2, Fig. 3).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast deterministic smoke subset for Exp 3 (and write to --exp3-output if set).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Do not attempt remote EEGEyeNet dataset downloads; require local files.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Skip execution and only validate existing results JSON artifacts.",
    )
    parser.add_argument(
        "--exp3-output",
        type=Path,
        default=RESULTS_DIR / "exp3_metrics.json",
        help="Optional custom output path for Exp 3 JSON (useful with --quick).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    exp_ids = sorted(set(args.exp or []))
    t0 = time.perf_counter()

    if args.validate_only:
        summary = validate_existing_json_artifacts(exp_ids or [1, 2, 3])
        print(json.dumps({"status": "validated", "artifacts": summary}, indent=2))
        return 0

    _ensure_prerequisites(exp_ids=exp_ids, skip_download=args.skip_download)
    executed: Dict[str, Any] = {}

    if 1 in exp_ids:
        from research.exp1_benchmark import run_experiment_1

        print("[Runner] Executing Experiment 1...", flush=True)
        run_experiment_1()
        executed["exp1"] = str(RESULTS_DIR / "exp1_metrics.json")
        gc.collect()

    if 2 in exp_ids:
        from research.exp2_rate_ablation import run_experiment_2

        print("[Runner] Executing Experiment 2...", flush=True)
        run_experiment_2()
        executed["exp2"] = str(RESULTS_DIR / "exp2_metrics.json")
        gc.collect()

    if 3 in exp_ids:
        from research.exp3_ubm_fidelity import run_exp3

        print(f"[Runner] Executing Experiment 3 (quick={args.quick})...", flush=True)
        run_exp3(output_path=args.exp3_output, quick=args.quick)
        executed["exp3"] = str(args.exp3_output)
        gc.collect()

    if args.figures:
        from research.generate_figures_m3 import generate_all_m3_figures
        from research.generate_figures_m4 import generate_fig3_exp3_embedding_drift

        print("[Runner] Generating IEEE 300-DPI Figures 1, 2, and 3...", flush=True)
        m3_figs = generate_all_m3_figures()
        f3_pdf, f3_png = generate_fig3_exp3_embedding_drift()
        executed["figures"] = {
            **m3_figs,
            "fig3_pdf": str(f3_pdf),
            "fig3_png": str(f3_png),
        }

    # Validate any standard experiment JSONs produced/requested (skip custom --exp3-output mismatch)
    std_validate = [e for e in exp_ids if not (e == 3 and args.exp3_output != RESULTS_DIR / "exp3_metrics.json")]
    validation = validate_existing_json_artifacts(std_validate) if std_validate else {}
    if 3 in exp_ids and args.exp3_output != RESULTS_DIR / "exp3_metrics.json":
        custom_data = json.loads(args.exp3_output.read_text(encoding="utf-8"))
        _assert_finite_json(custom_data, "exp3_custom")
        validation["exp3_custom"] = {"path": str(args.exp3_output), "zero_nan_verified": True}

    print(
        json.dumps(
            {
                "status": "ok",
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "executed": executed,
                "validation": validation,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
