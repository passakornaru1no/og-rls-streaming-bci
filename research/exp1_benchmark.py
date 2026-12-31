"""Experiment 1: Four-Way Comparative Benchmark (Semi-Synthetic Ground Truth & Real EEGEyeNet).

Evaluates five causal pipelines sharing an identical ``SharedEEGFrontEnd``
(50 Hz IIR notch + 0.5-45 Hz 4th-order Butterworth bandpass):
  1. ``raw_control``       : Shared front-end passthrough control
  2. ``always_on_rls``     : Un-gated optical RLS (Gate(t) == 1 everywhere)
  3. ``veog_regression``   : Causal sliding-window frontal vEOG ridge regression (10 s)
  4. ``online_fastica``    : Causal sliding-window FastICA with automated ocular rejection
  5. ``optical_gated_rls`` : Proposed Stateful Optical-Gated RLS (Algorithm 1, +-80 ms gate)

Executed across:
  A. Deterministic Semi-Synthetic Ground Truth (N = 20 seeds, 64-ch @ 500 Hz, 45 s/trial)
  B. Real Open-Access EEGEyeNet Subset (N = 24 unique physiological subjects for fixation;
     N = 23 blink-bearing subjects for blink metrics; upstream duplicate AH1 excluded;
     zero-blink AE8 retained for fixation verification and excluded from blink averages).

Writes verified deterministic results to ``results/exp1_metrics.json``.
"""

from __future__ import annotations

import gc
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.signal import welch

from research.eegeyenet_loader import EEGEyeNetRecording, load_eegeyenet_recording
from research.multimodal_sync import pad_blink_gate
from research.optical_gated_rls import (
    AlwaysOnRLSBaseline,
    OnlineSlidingWindowFastICA,
    RawControlBaseline,
    SharedEEGFrontEnd,
    StatefulOpticalGatedRLS,
    VEOGLinearRegressionBaseline,
)
from research.semi_synthetic_benchmark import (
    MONTAGE_64_10_10,
    generate_semi_synthetic_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "eegeyenet"
PROVENANCE_PATH = REPO_ROOT / "results" / "eegeyenet_provenance.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "exp1_metrics.json"

# Canonical channel groups resolved dynamically from MONTAGE_64_10_10
FRONTAL_NAMES: Tuple[str, ...] = ("Fp1", "Fp2", "AF7", "AF8", "F3", "Fz", "F4")
OCCIPITAL_NAMES: Tuple[str, ...] = ("O1", "Oz", "O2")

CHANNEL_GROUPS: Dict[str, Tuple[int, ...]] = {
    "all_64": tuple(range(len(MONTAGE_64_10_10))),
    "frontal": tuple(MONTAGE_64_10_10.index(ch) for ch in FRONTAL_NAMES),
    "occipital": tuple(MONTAGE_64_10_10.index(ch) for ch in OCCIPITAL_NAMES),
}

# Canonical EEG frequency bands (Hz)
CANONICAL_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

# Upstream EEGEyeNet duplicate identified during M2 independent audit (audit/m2_verdict.md):
# AG8_WI2_EEG.mat and AH1_WI2_EEG.mat contain identical sEEG.data arrays.
EXCLUDED_DUPLICATE_MAP: Dict[str, str] = {"AH1": "AG8"}

METHOD_NAMES: Tuple[str, ...] = (
    "raw_control",
    "always_on_rls",
    "veog_regression",
    "online_fastica",
    "optical_gated_rls",
)


# ---------------------------------------------------------------------------
# Cohort Loading & Deduplication Helpers
# ---------------------------------------------------------------------------


def get_deduplicated_eegeyenet_cohort(
    data_dir: Path = DATA_DIR,
    provenance_path: Path = PROVENANCE_PATH,
) -> Dict[str, Any]:
    """Build the audited deduplicated EEGEyeNet subject list (N=24 unique / N=23 blink-bearing)."""
    prov = json.loads(provenance_path.read_text(encoding="utf-8"))
    recordings = prov["recordings"]

    included_records: List[Dict[str, Any]] = []
    excluded_duplicates: List[Dict[str, Any]] = []
    zero_blink_subjects: List[str] = []
    blink_bearing_subjects: List[str] = []

    for rec in recordings:
        sid = str(rec["subject_id"])
        fpath = data_dir / rec["filename"]
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing EEGEyeNet recording: {fpath}")

        if sid in EXCLUDED_DUPLICATE_MAP:
            excluded_duplicates.append(
                {
                    "subject_id": sid,
                    "filename": rec["filename"],
                    "duplicate_of": EXCLUDED_DUPLICATE_MAP[sid],
                    "reason": "Identical sEEG.data EEG+EyeLink payload verified in M2 audit (audit/m2_verdict.md)",
                }
            )
            continue

        included_records.append(rec)
        if int(rec.get("n_eyelink_blinks", 0)) > 0:
            blink_bearing_subjects.append(sid)
        else:
            zero_blink_subjects.append(sid)

    return {
        "total_downloaded_files": len(recordings),
        "excluded_duplicates": excluded_duplicates,
        "excluded_duplicate_subject_ids": [d["subject_id"] for d in excluded_duplicates],
        "n_unique_subjects_fixation": len(included_records),
        "included_fixation_subject_ids": [str(r["subject_id"]) for r in included_records],
        "zero_blink_subject_ids": zero_blink_subjects,
        "n_blink_bearing_subjects": len(blink_bearing_subjects),
        "included_blink_subject_ids": blink_bearing_subjects,
        "records": included_records,
    }


# ---------------------------------------------------------------------------
# Signal & Spectral Metric Primitives
# ---------------------------------------------------------------------------


def find_contiguous_runs(mask: np.ndarray, min_len: int = 1) -> List[Tuple[int, int]]:
    """Return [start, end) intervals of contiguous True entries with length >= min_len."""
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if m.size == 0:
        return []
    padded = np.concatenate(([False], m, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def compute_segmented_welch_psd(
    signal: np.ndarray,
    mask: np.ndarray,
    fs: float,
    *,
    nperseg: int = 1024,
    nfft: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute length-weighted average Welch PSD over contiguous masked segments.

    Avoids artificial splice discontinuities at blink boundaries while remaining
    bit-for-bit identical when two compared signals match on ``mask``.
    """
    runs = find_contiguous_runs(mask, min_len=nperseg)
    if runs:
        psd_accum: np.ndarray | None = None
        total_weight = 0.0
        freqs_out: np.ndarray | None = None
        for s, e in runs:
            seg = signal[s:e]
            freqs, psd = welch(
                seg,
                fs=fs,
                window="hann",
                nperseg=nperseg,
                noverlap=nperseg // 2,
                nfft=nfft,
                axis=0,
            )
            weight = float(e - s)
            if psd_accum is None:
                psd_accum = psd * weight
                freqs_out = freqs
            else:
                psd_accum += psd * weight
            total_weight += weight
        assert psd_accum is not None and freqs_out is not None
        return freqs_out, psd_accum / max(total_weight, 1.0)

    # Fallback for short segments (e.g., short blink epochs): use longest available runs >= 64
    short_runs = find_contiguous_runs(mask, min_len=64)
    if short_runs:
        eff_nperseg = min(nperseg, min(e - s for s, e in short_runs))
        eff_nfft = max(eff_nperseg, nfft or 512)
        psd_accum = None
        total_weight = 0.0
        freqs_out = None
        for s, e in short_runs:
            seg = signal[s:e]
            freqs, psd = welch(
                seg,
                fs=fs,
                window="hann",
                nperseg=eff_nperseg,
                noverlap=eff_nperseg // 2,
                nfft=eff_nfft,
                axis=0,
            )
            weight = float(e - s)
            if psd_accum is None:
                psd_accum = psd * weight
                freqs_out = freqs
            else:
                psd_accum += psd * weight
            total_weight += weight
        assert psd_accum is not None and freqs_out is not None
        return freqs_out, psd_accum / max(total_weight, 1.0)

    # Final fallback: masked array directly
    sub = signal[mask]
    eff_nperseg = min(nperseg, sub.shape[0])
    eff_nfft = max(eff_nperseg, nfft or 512)
    return welch(sub, fs=fs, window="hann", nperseg=eff_nperseg, nfft=eff_nfft, axis=0)


def compute_band_powers(freqs: np.ndarray, psd: np.ndarray) -> Dict[str, np.ndarray]:
    """Integrate Welch PSD across canonical EEG frequency bands via trapezoidal rule."""
    out: Dict[str, np.ndarray] = {}
    for band_name, (f_lo, f_hi) in CANONICAL_BANDS.items():
        bmask = (freqs >= f_lo) & (freqs <= f_hi)
        if np.sum(bmask) < 2:
            # Handle coarse frequency grids cleanly by taking nearest bin
            idx = int(np.argmin(np.abs(freqs - 0.5 * (f_lo + f_hi))))
            out[band_name] = psd[idx].copy()
        else:
            out[band_name] = np.trapezoid(psd[bmask], freqs[bmask], axis=0)
    return out


def compute_fixation_metrics(
    cleaned: np.ndarray,
    reference: np.ndarray,
    fix_mask: np.ndarray,
    fs: float,
    ch_indices: Sequence[int],
) -> Dict[str, Any]:
    """Compute fixation-zone RMSE, max abs error, Pearson rho, and spectral distortion."""
    idx = list(ch_indices)
    c_fix = cleaned[fix_mask][:, idx]
    r_fix = reference[fix_mask][:, idx]

    diff = c_fix - r_fix
    max_abs_err = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))

    # Channel-wise Pearson correlation (exact 1.0 if bit-for-bit equal)
    rhos: List[float] = []
    for j in range(len(idx)):
        cj = c_fix[:, j]
        rj = r_fix[:, j]
        if np.array_equal(cj, rj):
            rhos.append(1.0)
        else:
            sc = float(np.std(cj))
            sr = float(np.std(rj))
            if sc < 1e-15 or sr < 1e-15:
                rhos.append(0.0)
            else:
                val = float(np.corrcoef(cj, rj)[0, 1])
                rhos.append(val if np.isfinite(val) else 0.0)
    pearson_rho = float(np.mean(rhos))

    # Contiguous-segment Welch PSD band-power distortion (%)
    freqs, psd_c = compute_segmented_welch_psd(cleaned[:, idx], fix_mask, fs=fs, nperseg=1024)
    _, psd_r = compute_segmented_welch_psd(reference[:, idx], fix_mask, fs=fs, nperseg=1024)
    bp_c = compute_band_powers(freqs, psd_c)
    bp_r = compute_band_powers(freqs, psd_r)

    per_band_pct: Dict[str, float] = {}
    for band in CANONICAL_BANDS:
        if max_abs_err == 0.0:
            per_band_pct[band] = 0.0
        else:
            rel = 100.0 * np.abs(bp_c[band] - bp_r[band]) / np.maximum(bp_r[band], 1e-18)
            per_band_pct[band] = float(np.mean(rel))
    mean_band_dist = float(np.mean(list(per_band_pct.values())))

    return {
        "fixation_rmse_uv": rmse,
        "fixation_max_abs_err_uv": max_abs_err,
        "fixation_pearson_rho": pearson_rho,
        "fixation_band_distortion_pct": mean_band_dist,
        "fixation_per_band_distortion_pct": per_band_pct,
    }


def compute_occipital_alpha_during_blinks(
    cleaned: np.ndarray,
    reference: np.ndarray,
    blink_mask: np.ndarray,
    fs: float,
) -> Dict[str, float]:
    """Measure occipital (O1, Oz, O2) 8-13 Hz alpha preservation during blinks (semi-synthetic ground truth only)."""
    occ_idx = list(CHANNEL_GROUPS["occipital"])
    freqs, psd_c = compute_segmented_welch_psd(
        cleaned[:, occ_idx],
        blink_mask,
        fs=fs,
        nperseg=256,
        nfft=512,
    )
    _, psd_r = compute_segmented_welch_psd(
        reference[:, occ_idx],
        blink_mask,
        fs=fs,
        nperseg=256,
        nfft=512,
    )
    bmask = (freqs >= 8.0) & (freqs <= 13.0)
    p_c = np.trapezoid(psd_c[bmask], freqs[bmask], axis=0)
    p_r = np.trapezoid(psd_r[bmask], freqs[bmask], axis=0)

    ratio = float(np.mean(p_c / np.maximum(p_r, 1e-18)))
    dist_pct = float(np.mean(100.0 * np.abs(p_c - p_r) / np.maximum(p_r, 1e-18)))
    preservation_pct = float(max(0.0, 100.0 - dist_pct))
    return {
        "occipital_alpha_ratio": ratio,
        "occipital_alpha_distortion_pct": dist_pct,
        "occipital_alpha_preservation_pct": preservation_pct,
    }


def compute_real_occipital_alpha_vs_fixation(
    cleaned: np.ndarray,
    raw_cond: np.ndarray,
    blink_mask: np.ndarray,
    fix_mask: np.ndarray,
    fs: float,
    eps: float = 1e-18,
) -> Dict[str, float]:
    """Compare real-EEG blink-epoch occipital (O1, Oz, O2) 8-13 Hz power to physiological fixation baseline.

    On real human recordings without clean ground truth during blinks, raw occipital channels
    during Gate==1 suffer blink volume-conduction / referencing inflation (~6.4x in 8-13 Hz).
    Comparing ``cleaned[blink_mask]`` against the subject's own physiological fixation baseline
    ``raw_cond[fix_mask]`` yields physically grounded restoration metrics:
      - ``occipital_alpha_blink_to_fix_ratio``: ideal ~ 1.0
      - ``occipital_alpha_abs_log_dev_db``: |10 * log10((P_blink + eps) / (P_fix + eps))|,
        ideal = 0.0 dB (symmetrically penalizes both unattenuated blink inflation and over-suppression).
    """
    occ_idx = list(CHANNEL_GROUPS["occipital"])
    freqs_b, psd_blink = compute_segmented_welch_psd(
        cleaned[:, occ_idx],
        blink_mask,
        fs=fs,
        nperseg=256,
        nfft=512,
    )
    freqs_f, psd_fix = compute_segmented_welch_psd(
        raw_cond[:, occ_idx],
        fix_mask,
        fs=fs,
        nperseg=256,
        nfft=512,
    )
    bmask_b = (freqs_b >= 8.0) & (freqs_b <= 13.0)
    bmask_f = (freqs_f >= 8.0) & (freqs_f <= 13.0)
    p_blink = np.trapezoid(psd_blink[bmask_b], freqs_b[bmask_b], axis=0)
    p_fix = np.trapezoid(psd_fix[bmask_f], freqs_f[bmask_f], axis=0)

    ratio_ch = (p_blink + eps) / (p_fix + eps)
    abs_log_dev_db_ch = np.abs(10.0 * np.log10(ratio_ch))
    return {
        "occipital_alpha_blink_to_fix_ratio": float(np.mean(ratio_ch)),
        "occipital_alpha_abs_log_dev_db": float(np.mean(abs_log_dev_db_ch)),
    }


def build_steady_fixation_mask(gate: np.ndarray, fs: float, post_blink_guard_sec: float = 1.0) -> np.ndarray:
    """Return boolean mask of fixation samples at least ``post_blink_guard_sec`` after any Gate=1."""
    g = (np.asarray(gate).reshape(-1) != 0).astype(np.int8)
    guard_samples = int(round(post_blink_guard_sec * fs))
    if guard_samples <= 0:
        return g == 0
    # Causal forward expansion of gate by guard_samples to exclude post-blink IIR ringing tail
    n = g.size
    csum = np.empty(n + 1, dtype=np.int64)
    csum[0] = 0
    np.cumsum(g, out=csum[1:])
    idx = np.arange(n, dtype=np.int64)
    left = np.maximum(0, idx - guard_samples)
    in_tail = (csum[idx + 1] - csum[left]) > 0
    steady = (~in_tail) & (g == 0)
    # Fallback to plain fixation mask if recording is densely blinking
    return steady if int(np.sum(steady)) >= 1024 else (g == 0)


def summarize_values(values: Sequence[float]) -> Dict[str, float | int]:
    """Compute mean, std, median, min, max, and count for a list of finite floats."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot summarize empty metric array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected during aggregation: {arr}")
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(arr.size),
    }


def assert_all_finite_json(obj: Any, path: str = "root") -> None:
    """Recursively verify that every numeric entry is strictly finite (no NaN/Inf)."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_finite_json(v, f"{path}[{i}]")


# ---------------------------------------------------------------------------
# Pipeline Runner (Shared by Semi-Synthetic and Real EEGEyeNet)
# ---------------------------------------------------------------------------


def run_all_five_pipelines(
    raw_cond: np.ndarray,
    opt_cond: np.ndarray,
    gate: np.ndarray,
    *,
    fs: float = 500.0,
    rls_lambda: float = 0.995,
    rls_eps: float = 1e-2,
    veog_causal_window_samples: int = 5000,
    fastica_window_sec: float = 4.0,
    fastica_step_sec: float = 2.0,
    fastica_n_components: int = 16,
    fastica_random_state: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, Any]]:
    """Run all 5 pipelines on identical front-end-conditioned ``raw_cond``."""
    n_ch = raw_cond.shape[1]
    ref_dim = opt_cond.shape[1]
    outputs: Dict[str, np.ndarray] = {}
    runtimes: Dict[str, float] = {}
    diagnostics: Dict[str, Any] = {}

    # 1. Raw Control
    t0 = time.perf_counter()
    outputs["raw_control"] = RawControlBaseline().process(raw_cond)
    runtimes["raw_control"] = time.perf_counter() - t0

    # 2. Always-On Optical RLS (Gate == 1 everywhere)
    t0 = time.perf_counter()
    ao_rls = AlwaysOnRLSBaseline(
        n_channels=n_ch,
        ref_dim=ref_dim,
        lambda_factor=rls_lambda,
        eps=rls_eps,
    )
    outputs["always_on_rls"] = ao_rls.process(raw_cond, opt_cond)
    runtimes["always_on_rls"] = time.perf_counter() - t0

    # 3. Causal Sliding-Window Frontal vEOG Linear Regression
    t0 = time.perf_counter()
    veog = VEOGLinearRegressionBaseline(
        frontal_indices=(0, 1),
        posterior_indices=(60, 62),
        ridge_alpha=1e-3,
        causal_window_samples=veog_causal_window_samples,
    )
    outputs["veog_regression"] = veog.process(raw_cond)
    runtimes["veog_regression"] = time.perf_counter() - t0

    # 4. Causal Sliding-Window Online FastICA
    t0 = time.perf_counter()
    ica = OnlineSlidingWindowFastICA(
        fs=fs,
        window_sec=fastica_window_sec,
        step_sec=fastica_step_sec,
        n_components=fastica_n_components,
        random_state=fastica_random_state,
    )
    outputs["online_fastica"] = ica.process(raw_cond, gate)
    runtimes["online_fastica"] = time.perf_counter() - t0
    diagnostics["fastica_fallbacks"] = int(ica.fallback_count)

    # 5. Proposed Stateful Optical-Gated RLS
    t0 = time.perf_counter()
    og_rls = StatefulOpticalGatedRLS(
        n_channels=n_ch,
        ref_dim=ref_dim,
        lambda_factor=rls_lambda,
        eps=rls_eps,
    )
    outputs["optical_gated_rls"] = og_rls.process(raw_cond, opt_cond, gate)
    runtimes["optical_gated_rls"] = time.perf_counter() - t0

    p_sym_err = float(np.max(np.abs(og_rls.P - og_rls.P.T)))
    p_min_eig = float(np.min(np.linalg.eigvalsh(og_rls.P)))
    diagnostics["og_rls_p_sym_err"] = p_sym_err
    diagnostics["og_rls_p_min_eig"] = p_min_eig
    diagnostics["og_rls_active_updates"] = int(og_rls.active_updates)
    diagnostics["og_rls_frozen_steps"] = int(og_rls.frozen_steps)

    # Hard NaN/Inf verification on every pipeline output
    for name, arr in outputs.items():
        if arr.shape != raw_cond.shape:
            raise RuntimeError(f"Pipeline {name} shape mismatch: {arr.shape} vs {raw_cond.shape}")
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Pipeline {name} emitted NaN/Inf values")

    return outputs, runtimes, diagnostics


# ---------------------------------------------------------------------------
# Benchmark A: Deterministic Semi-Synthetic Ground Truth
# ---------------------------------------------------------------------------


def evaluate_semi_synthetic_benchmark(
    seeds: Sequence[int] = tuple(range(100, 120)),
    *,
    duration_sec: float = 45.0,
    fs: float = 500.0,
    pad_ms: float = 80.0,
    rls_lambda: float = 0.995,
    rls_eps: float = 1e-2,
    veog_causal_window_samples: int = 5000,
    fastica_window_sec: float = 4.0,
    fastica_step_sec: float = 2.0,
) -> Dict[str, Any]:
    """Run 5-way Exp 1 benchmark across N deterministic semi-synthetic ground-truth trials."""
    per_trial_records: List[Dict[str, Any]] = []
    method_runtime_totals: Dict[str, float] = {m: 0.0 for m in METHOD_NAMES}
    duty_cycles: List[float] = []
    total_blinks = 0

    for seed in seeds:
        ds = generate_semi_synthetic_benchmark(
            duration_sec=duration_sec,
            fs=fs,
            seed=int(seed),
            blink_rate_hz=0.30,
            include_saccades=True,
            include_line_noise_50hz=True,
        )
        fe_clean = SharedEEGFrontEnd(fs=fs)
        fe_raw = SharedEEGFrontEnd(fs=fs)
        clean_cond = fe_clean.process(ds.clean_eeg, reset=True)
        raw_cond = fe_raw.process(ds.contaminated_eeg, reset=True)
        opt_cond = fe_raw.condition_optical_reference(ds.opt_ref, include_raw=True, include_bias=True)
        gate, _ = pad_blink_gate(ds.gate_raw, pad_ms=pad_ms, fs_eeg=fs, mode="symmetric")

        blink_mask = gate == 1
        fix_mask = gate == 0
        steady_fix_mask = build_steady_fixation_mask(gate, fs=fs, post_blink_guard_sec=1.0)
        duty_cycles.append(float(100.0 * np.mean(blink_mask)))
        total_blinks += len(ds.blink_intervals)

        outputs, runtimes, diag = run_all_five_pipelines(
            raw_cond=raw_cond,
            opt_cond=opt_cond,
            gate=gate,
            fs=fs,
            rls_lambda=rls_lambda,
            rls_eps=rls_eps,
            veog_causal_window_samples=veog_causal_window_samples,
            fastica_window_sec=fastica_window_sec,
            fastica_step_sec=fastica_step_sec,
        )
        for m, dt in runtimes.items():
            method_runtime_totals[m] += dt

        # Reference raw blink RMSE vs clean ground truth per channel group
        raw_blink_rmse_by_group: Dict[str, float] = {}
        for grp, idx in CHANNEL_GROUPS.items():
            raw_blink_rmse_by_group[grp] = float(
                np.sqrt(np.mean((raw_cond[blink_mask][:, list(idx)] - clean_cond[blink_mask][:, list(idx)]) ** 2))
            )

        trial_metrics: Dict[str, Any] = {
            "seed": int(seed),
            "n_samples": int(raw_cond.shape[0]),
            "n_blinks": len(ds.blink_intervals),
            "gate_duty_cycle_pct": float(100.0 * np.mean(blink_mask)),
            "diagnostics": diag,
            "methods": {},
        }

        for m in METHOD_NAMES:
            out_m = outputs[m]
            occ_alpha = compute_occipital_alpha_during_blinks(out_m, clean_cond, blink_mask, fs=fs)
            grp_dict: Dict[str, Any] = {}
            for grp, idx in CHANNEL_GROUPS.items():
                idx_l = list(idx)
                b_rmse = float(
                    np.sqrt(np.mean((out_m[blink_mask][:, idx_l] - clean_cond[blink_mask][:, idx_l]) ** 2))
                )
                att_db = float(20.0 * np.log10(raw_blink_rmse_by_group[grp] / max(b_rmse, 1e-12)))

                # Fixation metrics vs front-end-conditioned raw(t) (pure algorithmic distortion)
                fix_vs_raw = compute_fixation_metrics(out_m, raw_cond, fix_mask, fs=fs, ch_indices=idx_l)
                # Fixation metrics vs clean_cond ground truth (includes front-end IIR ringing tail)
                fix_vs_gt = compute_fixation_metrics(out_m, clean_cond, fix_mask, fs=fs, ch_indices=idx_l)
                fix_steady_gt_rmse = float(
                    np.sqrt(np.mean((out_m[steady_fix_mask][:, idx_l] - clean_cond[steady_fix_mask][:, idx_l]) ** 2))
                )

                grp_dict[grp] = {
                    "blink_rmse_uv": b_rmse,
                    "blink_attenuation_db": att_db,
                    "fixation_rmse_uv": fix_vs_raw["fixation_rmse_uv"],
                    "fixation_max_abs_err_uv": fix_vs_raw["fixation_max_abs_err_uv"],
                    "fixation_pearson_rho": fix_vs_raw["fixation_pearson_rho"],
                    "fixation_band_distortion_pct": fix_vs_raw["fixation_band_distortion_pct"],
                    "fixation_per_band_distortion_pct": fix_vs_raw["fixation_per_band_distortion_pct"],
                    "fixation_vs_clean_gt_rmse_uv": fix_vs_gt["fixation_rmse_uv"],
                    "fixation_vs_clean_gt_band_distortion_pct": fix_vs_gt["fixation_band_distortion_pct"],
                    "fixation_steady_vs_clean_gt_rmse_uv": fix_steady_gt_rmse,
                }

            trial_metrics["methods"][m] = {
                "channel_groups": grp_dict,
                "occipital_alpha_during_blinks": occ_alpha,
            }

        per_trial_records.append(trial_metrics)
        del ds, clean_cond, raw_cond, opt_cond, outputs
        gc.collect()

    # Aggregate across all N seeds
    aggregated: Dict[str, Any] = {}
    scalar_keys = (
        "blink_rmse_uv",
        "blink_attenuation_db",
        "fixation_rmse_uv",
        "fixation_max_abs_err_uv",
        "fixation_pearson_rho",
        "fixation_band_distortion_pct",
        "fixation_vs_clean_gt_rmse_uv",
        "fixation_vs_clean_gt_band_distortion_pct",
        "fixation_steady_vs_clean_gt_rmse_uv",
    )
    for m in METHOD_NAMES:
        grp_agg: Dict[str, Any] = {}
        for grp in CHANNEL_GROUPS:
            entry: Dict[str, Any] = {}
            for sk in scalar_keys:
                vals = [t["methods"][m]["channel_groups"][grp][sk] for t in per_trial_records]
                entry[sk] = summarize_values(vals)
            per_band_agg: Dict[str, Any] = {}
            for band in CANONICAL_BANDS:
                bvals = [
                    t["methods"][m]["channel_groups"][grp]["fixation_per_band_distortion_pct"][band]
                    for t in per_trial_records
                ]
                per_band_agg[band] = summarize_values(bvals)
            entry["fixation_per_band_distortion_pct"] = per_band_agg
            grp_agg[grp] = entry

        occ_agg: Dict[str, Any] = {}
        for ok in ("occipital_alpha_ratio", "occipital_alpha_distortion_pct", "occipital_alpha_preservation_pct"):
            occ_agg[ok] = summarize_values(
                [t["methods"][m]["occipital_alpha_during_blinks"][ok] for t in per_trial_records]
            )

        aggregated[m] = {
            "channel_groups": grp_agg,
            "occipital_alpha_during_blinks": occ_agg,
            "total_runtime_sec": round(method_runtime_totals[m], 4),
            "mean_runtime_per_trial_sec": round(method_runtime_totals[m] / len(seeds), 4),
        }

    return {
        "data_tier": "deterministic_semi_synthetic_ground_truth",
        "n_trials": len(seeds),
        "seeds": [int(s) for s in seeds],
        "duration_sec_per_trial": float(duration_sec),
        "sampling_rate_hz": float(fs),
        "n_channels": 64,
        "total_blinks": int(total_blinks),
        "gate_duty_cycle_pct": summarize_values(duty_cycles),
        "aggregated_methods": aggregated,
        "per_trial_summary": [
            {
                "seed": t["seed"],
                "n_blinks": t["n_blinks"],
                "gate_duty_cycle_pct": round(t["gate_duty_cycle_pct"], 3),
                "og_rls_frontal_blink_attenuation_db": round(
                    t["methods"]["optical_gated_rls"]["channel_groups"]["frontal"]["blink_attenuation_db"], 4
                ),
                "og_rls_fixation_max_abs_err_uv": t["methods"]["optical_gated_rls"]["channel_groups"]["all_64"][
                    "fixation_max_abs_err_uv"
                ],
            }
            for t in per_trial_records
        ],
    }


# ---------------------------------------------------------------------------
# Benchmark B: Real Open-Access EEGEyeNet Subset (Deduplicated N=24 / N=23)
# ---------------------------------------------------------------------------


def evaluate_real_eegeyenet_benchmark(
    data_dir: Path = DATA_DIR,
    provenance_path: Path = PROVENANCE_PATH,
    *,
    pad_ms: float = 80.0,
    rls_lambda: float = 0.995,
    rls_eps: float = 1e-2,
    veog_causal_window_samples: int = 5000,
    fastica_window_sec: float = 4.0,
    fastica_step_sec: float = 2.0,
) -> Dict[str, Any]:
    """Run 5-way Exp 1 benchmark sequentially across deduplicated real EEGEyeNet subjects."""
    cohort = get_deduplicated_eegeyenet_cohort(data_dir=data_dir, provenance_path=provenance_path)
    per_subject_records: List[Dict[str, Any]] = []
    method_runtime_totals: Dict[str, float] = {m: 0.0 for m in METHOD_NAMES}
    duty_cycles: List[float] = []
    total_samples = 0
    total_blinks = 0

    for rec_info in cohort["records"]:
        sid = str(rec_info["subject_id"])
        fpath = data_dir / rec_info["filename"]
        rec: EEGEyeNetRecording = load_eegeyenet_recording(fpath, trim_to_valid_et_span=True)

        fe = SharedEEGFrontEnd(fs=rec.fs)
        raw_cond = fe.process(rec.eeg, reset=True)
        opt_cond = fe.condition_optical_reference(rec.opt_ref, include_raw=True, include_bias=True)
        gate, _ = pad_blink_gate(rec.gate_raw, pad_ms=pad_ms, fs_eeg=rec.fs, mode="symmetric")

        blink_mask = gate == 1
        fix_mask = gate == 0
        has_eyelink_blinks = len(rec.blink_events) > 0
        duty_pct = float(100.0 * np.mean(blink_mask))
        duty_cycles.append(duty_pct)
        total_samples += int(raw_cond.shape[0])
        total_blinks += len(rec.blink_events)

        outputs, runtimes, diag = run_all_five_pipelines(
            raw_cond=raw_cond,
            opt_cond=opt_cond,
            gate=gate,
            fs=rec.fs,
            rls_lambda=rls_lambda,
            rls_eps=rls_eps,
            veog_causal_window_samples=veog_causal_window_samples,
            fastica_window_sec=fastica_window_sec,
            fastica_step_sec=fastica_step_sec,
        )
        for m, dt in runtimes.items():
            method_runtime_totals[m] += dt

        # Reference raw RMS on blink & fixation zones per channel group
        raw_blink_rms_by_grp: Dict[str, float] = {}
        raw_fix_rms_by_grp: Dict[str, float] = {}
        for grp, idx in CHANNEL_GROUPS.items():
            idx_l = list(idx)
            raw_fix_rms_by_grp[grp] = float(np.sqrt(np.mean(raw_cond[fix_mask][:, idx_l] ** 2)))
            raw_blink_rms_by_grp[grp] = (
                float(np.sqrt(np.mean(raw_cond[blink_mask][:, idx_l] ** 2))) if np.any(blink_mask) else 0.0
            )

        subj_entry: Dict[str, Any] = {
            "subject_id": sid,
            "filename": rec.filename,
            "n_samples": int(raw_cond.shape[0]),
            "duration_sec": round(raw_cond.shape[0] / rec.fs, 3),
            "n_eyelink_blinks": len(rec.blink_events),
            "included_in_blink_metrics": bool(has_eyelink_blinks),
            "gate_duty_cycle_pct": duty_pct,
            "raw_frontal_blink_rms_uv": raw_blink_rms_by_grp["frontal"],
            "raw_frontal_fix_rms_uv": raw_fix_rms_by_grp["frontal"],
            "diagnostics": diag,
            "methods": {},
        }

        for m in METHOD_NAMES:
            out_m = outputs[m]
            occ_alpha = (
                compute_real_occipital_alpha_vs_fixation(
                    out_m, raw_cond, blink_mask, fix_mask, fs=rec.fs
                )
                if has_eyelink_blinks and np.any(blink_mask)
                else None
            )

            grp_dict: Dict[str, Any] = {}
            for grp, idx in CHANNEL_GROUPS.items():
                idx_l = list(idx)
                fix_m = compute_fixation_metrics(out_m, raw_cond, fix_mask, fs=rec.fs, ch_indices=idx_l)
                entry_g: Dict[str, Any] = dict(fix_m)

                if has_eyelink_blinks and np.any(blink_mask):
                    b_rms = float(np.sqrt(np.mean(out_m[blink_mask][:, idx_l] ** 2)))
                    rb_rms = raw_blink_rms_by_grp[grp]
                    rf_rms = raw_fix_rms_by_grp[grp]
                    rms_red_db = float(20.0 * np.log10(rb_rms / max(b_rms, 1e-12)))
                    b2f_ratio = float(b_rms / max(rf_rms, 1e-12))

                    entry_g["blink_rms_uv"] = b_rms
                    entry_g["blink_rms_reduction_db"] = rms_red_db
                    entry_g["blink_to_fix_rms_ratio"] = b2f_ratio
                    # Excess-energy suppression (defined when raw blink variance > raw fixation variance)
                    excess_raw = rb_rms**2 - rf_rms**2
                    if excess_raw > 1e-6:
                        res_dev = max(abs(b_rms**2 - rf_rms**2), 1e-6)
                        entry_g["blink_excess_energy_suppression_db"] = float(10.0 * np.log10(excess_raw / res_dev))
                    else:
                        entry_g["blink_excess_energy_suppression_db"] = None

                grp_dict[grp] = entry_g

            subj_entry["methods"][m] = {
                "channel_groups": grp_dict,
                "occipital_alpha_during_blinks": occ_alpha,
            }

        per_subject_records.append(subj_entry)
        # Strict Pi 5 RAM discipline: free every per-subject array immediately
        del rec, raw_cond, opt_cond, outputs, gate
        gc.collect()

    # Aggregate fixation metrics across all N=24 unique subjects; blink metrics across N=23 blink-bearing subjects
    blink_subjects = [s for s in per_subject_records if s["included_in_blink_metrics"]]
    aggregated: Dict[str, Any] = {}

    fix_scalar_keys = (
        "fixation_rmse_uv",
        "fixation_max_abs_err_uv",
        "fixation_pearson_rho",
        "fixation_band_distortion_pct",
    )
    blink_scalar_keys = (
        "blink_rms_uv",
        "blink_rms_reduction_db",
        "blink_to_fix_rms_ratio",
    )

    for m in METHOD_NAMES:
        grp_agg: Dict[str, Any] = {}
        for grp in CHANNEL_GROUPS:
            entry: Dict[str, Any] = {}
            for sk in fix_scalar_keys:
                vals = [s["methods"][m]["channel_groups"][grp][sk] for s in per_subject_records]
                entry[sk] = summarize_values(vals)

            per_band_agg: Dict[str, Any] = {}
            for band in CANONICAL_BANDS:
                bvals = [
                    s["methods"][m]["channel_groups"][grp]["fixation_per_band_distortion_pct"][band]
                    for s in per_subject_records
                ]
                per_band_agg[band] = summarize_values(bvals)
            entry["fixation_per_band_distortion_pct"] = per_band_agg

            for bk in blink_scalar_keys:
                bvals = [s["methods"][m]["channel_groups"][grp][bk] for s in blink_subjects]
                entry[bk] = summarize_values(bvals)

            excess_vals = [
                s["methods"][m]["channel_groups"][grp]["blink_excess_energy_suppression_db"]
                for s in blink_subjects
                if s["methods"][m]["channel_groups"][grp].get("blink_excess_energy_suppression_db") is not None
            ]
            if excess_vals:
                entry["blink_excess_energy_suppression_db"] = summarize_values(excess_vals)

            grp_agg[grp] = entry

        occ_agg: Dict[str, Any] = {}
        for ok in ("occipital_alpha_blink_to_fix_ratio", "occipital_alpha_abs_log_dev_db"):
            occ_agg[ok] = summarize_values(
                [s["methods"][m]["occipital_alpha_during_blinks"][ok] for s in blink_subjects]
            )

        aggregated[m] = {
            "channel_groups": grp_agg,
            "occipital_alpha_during_blinks": occ_agg,
            "total_runtime_sec": round(method_runtime_totals[m], 4),
            "mean_runtime_per_subject_sec": round(method_runtime_totals[m] / len(per_subject_records), 4),
        }

    return {
        "data_tier": "real_open_access_eegeyenet",
        "cohort_provenance": {
            "total_downloaded_files": cohort["total_downloaded_files"],
            "excluded_duplicates": cohort["excluded_duplicates"],
            "excluded_duplicate_subject_ids": cohort["excluded_duplicate_subject_ids"],
            "n_unique_subjects_fixation": cohort["n_unique_subjects_fixation"],
            "included_fixation_subject_ids": cohort["included_fixation_subject_ids"],
            "zero_blink_subject_ids": cohort["zero_blink_subject_ids"],
            "n_blink_bearing_subjects": cohort["n_blink_bearing_subjects"],
            "included_blink_subject_ids": cohort["included_blink_subject_ids"],
        },
        "sampling_rate_hz": 500.0,
        "n_channels": 64,
        "total_trimmed_samples_unique": int(total_samples),
        "total_duration_sec_unique": round(total_samples / 500.0, 2),
        "total_eyelink_blinks_unique": int(total_blinks),
        "gate_duty_cycle_pct": summarize_values(duty_cycles),
        "aggregated_methods": aggregated,
        "per_subject_summary": [
            {
                "subject_id": s["subject_id"],
                "filename": s["filename"],
                "duration_sec": s["duration_sec"],
                "n_eyelink_blinks": s["n_eyelink_blinks"],
                "included_in_blink_metrics": s["included_in_blink_metrics"],
                "gate_duty_cycle_pct": round(s["gate_duty_cycle_pct"], 3),
                "raw_frontal_blink_rms_uv": round(s["raw_frontal_blink_rms_uv"], 3),
                "raw_frontal_fix_rms_uv": round(s["raw_frontal_fix_rms_uv"], 3),
                "og_rls_frontal_blink_rms_reduction_db": (
                    round(
                        s["methods"]["optical_gated_rls"]["channel_groups"]["frontal"]["blink_rms_reduction_db"], 4
                    )
                    if s["included_in_blink_metrics"]
                    else None
                ),
                "og_rls_frontal_blink_to_fix_ratio": (
                    round(
                        s["methods"]["optical_gated_rls"]["channel_groups"]["frontal"]["blink_to_fix_rms_ratio"], 4
                    )
                    if s["included_in_blink_metrics"]
                    else None
                ),
                "og_rls_fixation_max_abs_err_uv": s["methods"]["optical_gated_rls"]["channel_groups"]["all_64"][
                    "fixation_max_abs_err_uv"
                ],
                "og_rls_fixation_band_distortion_pct": s["methods"]["optical_gated_rls"]["channel_groups"]["all_64"][
                    "fixation_band_distortion_pct"
                ],
            }
            for s in per_subject_records
        ],
    }


def run_experiment_1(output_path: Path = DEFAULT_OUTPUT_PATH) -> Dict[str, Any]:
    """Execute full Experiment 1 benchmark and save verified JSON to ``output_path``."""
    t_start = time.perf_counter()

    hyperparams = {
        "shared_frontend": {
            "notch_freq_hz": 50.0,
            "notch_q": 30.0,
            "bandpass_hz": [0.5, 45.0],
            "bandpass_order": 4,
            "causal": True,
        },
        "blink_gate": {
            "pad_ms": 80.0,
            "padding_mode": "symmetric",
        },
        "optical_gated_rls": {
            "lambda_factor": 0.995,
            "eps": 1e-2,
            "optical_reference_conditioned": True,
            "include_raw_optical": True,
            "include_bias": True,
        },
        "always_on_rls": {
            "lambda_factor": 0.995,
            "eps": 1e-2,
            "gate_always_on": True,
            "optical_reference_conditioned": True,
        },
        "veog_regression": {
            "frontal_indices": [0, 1],
            "posterior_indices": [60, 62],
            "ridge_alpha": 1e-3,
            "causal_window_samples": 5000,
            "causal_window_sec": 10.0,
        },
        "online_fastica": {
            "window_sec": 4.0,
            "step_sec": 2.0,
            "n_components": 16,
            "random_state": 42,
        },
    }

    print("[Exp 1] Running Part A: Deterministic Semi-Synthetic Ground Truth (N=20 seeds, 45 s @ 500 Hz)...")
    t_semi = time.perf_counter()
    semi_res = evaluate_semi_synthetic_benchmark(
        seeds=tuple(range(100, 120)),
        duration_sec=45.0,
        fs=500.0,
        pad_ms=80.0,
        rls_lambda=0.995,
        rls_eps=1e-2,
        veog_causal_window_samples=5000,
        fastica_window_sec=4.0,
        fastica_step_sec=2.0,
    )
    semi_elapsed = time.perf_counter() - t_semi
    print(f"[Exp 1] Part A complete in {semi_elapsed:.1f}s.")

    print("[Exp 1] Running Part B: Real Open-Access EEGEyeNet Subset (N=24 unique / N=23 blink-bearing)...")
    t_real = time.perf_counter()
    real_res = evaluate_real_eegeyenet_benchmark(
        data_dir=DATA_DIR,
        provenance_path=PROVENANCE_PATH,
        pad_ms=80.0,
        rls_lambda=0.995,
        rls_eps=1e-2,
        veog_causal_window_samples=5000,
        fastica_window_sec=4.0,
        fastica_step_sec=2.0,
    )
    real_elapsed = time.perf_counter() - t_real
    print(f"[Exp 1] Part B complete in {real_elapsed:.1f}s.")

    total_elapsed = time.perf_counter() - t_start

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "experiment": "exp1_four_way_comparative_benchmark",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": {
            "machine": platform.machine(),
            "system": platform.system(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "data_honesty_statement": (
            "Empirical metrics come strictly from deterministic execution on (A) deterministic semi-synthetic "
            "ground truth (N=20 seeds) and (B) real open-access human EEG + EyeLink optical eye-tracking "
            "from EEGEyeNet (OSF ktv7m, N=24 unique deduplicated subjects / N=23 blink-bearing). "
            "Zero real human scalp EEG has been recorded on the laboratory ANT Neuro EE-225 cap."
        ),
        "channel_groups": {
            "all_64": {"indices": list(CHANNEL_GROUPS["all_64"]), "count": 64},
            "frontal": {"names": list(FRONTAL_NAMES), "indices": list(CHANNEL_GROUPS["frontal"]), "count": len(FRONTAL_NAMES)},
            "occipital": {"names": list(OCCIPITAL_NAMES), "indices": list(CHANNEL_GROUPS["occipital"]), "count": len(OCCIPITAL_NAMES)},
        },
        "canonical_bands_hz": {k: list(v) for k, v in CANONICAL_BANDS.items()},
        "hyperparameters": hyperparams,
        "metric_formulas": {
            "semi_synthetic_blink_rmse_uv": "sqrt(mean((cleaned[Gate==1] - clean_cond[Gate==1])^2))",
            "semi_synthetic_blink_attenuation_db": "20 * log10(rmse_raw_blink / rmse_cleaned_blink); positive = stronger suppression",
            "real_blink_rms_reduction_db": "20 * log10(rms_raw_blink / rms_cleaned_blink); positive = energy reduction during blinks",
            "real_blink_to_fix_rms_ratio": "rms_cleaned_blink / rms_raw_fix; ideal cortical restoration ~ 1.0, < 0.7 indicates cortical over-suppression",
            "real_blink_excess_energy_suppression_db": "10 * log10((rms_raw_blink^2 - rms_raw_fix^2) / |rms_cleaned_blink^2 - rms_raw_fix^2|); rewards restoring blink variance to physiological fixation floor without over-crushing",
            "fixation_rmse_uv": "sqrt(mean((cleaned[Gate==0] - raw_cond[Gate==0])^2)); exact 0.0 for optical_gated_rls",
            "fixation_max_abs_err_uv": "max(|cleaned[Gate==0] - raw_cond[Gate==0]|); exact 0.0 for optical_gated_rls",
            "fixation_pearson_rho": "mean_c corr(cleaned[Gate==0, c], raw_cond[Gate==0, c]); exact 1.0 for optical_gated_rls",
            "fixation_band_distortion_pct": "mean over {delta, theta, alpha, beta, gamma} of mean_c 100 * |P_cleaned - P_raw| / P_raw via contiguous-segment Welch PSD (nperseg=1024); exact 0.0% for optical_gated_rls",
            "semi_synthetic_occipital_alpha_preservation": (
                "Semi-synthetic only: ratio and relative distortion of 8-13 Hz Welch power on [O1, Oz, O2] "
                "during Gate==1 compared against uncontaminated ground-truth clean_cond[Gate==1] (nperseg=256, nfft=512)"
            ),
            "real_occipital_alpha_blink_to_fix_ratio": (
                "Real EEGEyeNet: mean_ch((P_alpha(cleaned[Gate==1]) + eps) / (P_alpha(raw_cond[Gate==0]) + eps)) "
                "on [O1, Oz, O2] (8-13 Hz Welch PSD, nperseg=256, nfft=512, eps=1e-18); ideal physiological restoration ~ 1.0"
            ),
            "real_occipital_alpha_abs_log_dev_db": (
                "Real EEGEyeNet: mean_ch(|10 * log10((P_alpha(cleaned[Gate==1]) + eps) / (P_alpha(raw_cond[Gate==0]) + eps))|) "
                "in dB on [O1, Oz, O2] (8-13 Hz Welch PSD, nperseg=256, nfft=512, eps=1e-18); ideal = 0.0 dB "
                "(symmetrically penalizes unattenuated blink inflation >1x and cortical over-suppression <1x)"
            ),
        },
        "wall_clock_sec": {
            "total": round(total_elapsed, 3),
            "semi_synthetic": round(semi_elapsed, 3),
            "real_eegeyenet": round(real_elapsed, 3),
        },
        "zero_nan_verified": True,
        "semi_synthetic": semi_res,
        "real_eegeyenet": real_res,
    }

    assert_all_finite_json(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Exp 1] Wrote verified metrics to {output_path} (total {total_elapsed:.1f}s).")
    return payload


if __name__ == "__main__":
    run_experiment_1()
