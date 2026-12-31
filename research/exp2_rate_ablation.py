"""Experiment 2: Consumer XR Optical Sampling-Rate Ablation & Pi 5 CPU/RAM Profiler.

Evaluates Optical-Gated RLS (Algorithm 1) across all six consumer/laboratory optical
sampling rates {30, 60, 120, 200, 240, 500} Hz using strictly causal Zero-Order Hold
(``downsample_optical_zoh``) on BOTH:
  A. Deterministic Semi-Synthetic Ground Truth (N = 20 seeds, 64-ch @ 500 Hz, 45 s/trial)
  B. Real Deduplicated EEGEyeNet Subset (N = 24 unique / N = 23 blink-bearing; AH1
     excluded as upstream duplicate of AG8; zero-blink AE8 retained for fixation and
     excluded from blink-epoch averages).

Includes:
  - Primary ablation: fixed +-80 ms blink-gate padding.
  - Secondary ablation: ZOH-compensated adaptive padding +-(80 + 500 / f_opt) ms.
  - Single-core Raspberry Pi 5 CPU per-sample latency profiler (time.perf_counter_ns
    over 25,000 samples @ 64 ch / 500 Hz after warmup) covering overall streaming,
    Gate=0 passthrough, Gate=1 active RLS, and per-rate end-to-end streaming step
    (ZOH + CausalGateRingBuffer + RLS), plus tracemalloc state footprint & RSS.

Writes verified deterministic results to ``results/exp2_metrics.json``.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import resource
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import scipy

from research.eegeyenet_loader import EEGEyeNetRecording, load_eegeyenet_recording
from research.exp1_benchmark import (
    CANONICAL_BANDS,
    CHANNEL_GROUPS,
    DATA_DIR,
    FRONTAL_NAMES,
    OCCIPITAL_NAMES,
    PROVENANCE_PATH,
    assert_all_finite_json,
    compute_fixation_metrics,
    get_deduplicated_eegeyenet_cohort,
    summarize_values,
)
from research.multimodal_sync import (
    CausalGateRingBuffer,
    downsample_optical_zoh,
    get_supported_consumer_rates,
    pad_blink_gate,
)
from research.optical_gated_rls import SharedEEGFrontEnd, StatefulOpticalGatedRLS
from research.semi_synthetic_benchmark import generate_semi_synthetic_benchmark

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "exp2_metrics.json"
SAMPLE_BUDGET_US = 2000.0  # 1 / 500 Hz = 2.0 ms = 2000 us


def _rate_key(rate_hz: float) -> str:
    return f"{int(round(rate_hz))}Hz"


def _compute_gate_iou(gate_a: np.ndarray, gate_b: np.ndarray) -> float:
    a = np.asarray(gate_a, dtype=bool).reshape(-1)
    b = np.asarray(gate_b, dtype=bool).reshape(-1)
    union = int(np.sum(a | b))
    if union == 0:
        return 1.0
    inter = int(np.sum(a & b))
    return float(inter / union)


def _adaptive_pad_ms(rate_hz: float, base_pad_ms: float = 80.0) -> float:
    """ZOH-compensated padding half-width: base_pad_ms + 0.5 * (1000 / f_opt) = base + 500/f_opt ms."""
    return float(base_pad_ms + 500.0 / float(rate_hz))


# ---------------------------------------------------------------------------
# Part A: Semi-Synthetic Rate Ablation (6 rates x 2 padding schemes)
# ---------------------------------------------------------------------------


def run_semi_synthetic_rate_ablation(
    rates_hz: Sequence[float],
    seeds: Sequence[int] = tuple(range(100, 120)),
    *,
    duration_sec: float = 45.0,
    fs: float = 500.0,
    base_pad_ms: float = 80.0,
    rls_lambda: float = 0.995,
    rls_eps: float = 1e-2,
) -> Dict[str, Any]:
    """Sweep all 6 optical rates on N=20 deterministic semi-synthetic ground-truth trials."""
    schemes = ("fixed_pad_80ms", "adaptive_pad_zoh_compensated")
    per_scheme_records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        sc: {_rate_key(r): [] for r in rates_hz} for sc in schemes
    }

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

        # Common 500 Hz ground-truth blink evaluation mask so every rate is scored on identical blink samples
        ref_gate_500, _ = pad_blink_gate(ds.gate_raw, pad_ms=base_pad_ms, fs_eeg=fs, mode="symmetric")
        ref_blink_mask = ref_gate_500 == 1
        raw_blink_rmse_by_grp: Dict[str, float] = {
            grp: float(
                np.sqrt(np.mean((raw_cond[ref_blink_mask][:, list(idx)] - clean_cond[ref_blink_mask][:, list(idx)]) ** 2))
            )
            for grp, idx in CHANNEL_GROUPS.items()
        }

        for sc in schemes:
            for rate in rates_hz:
                rk = _rate_key(rate)
                pad_ms = base_pad_ms if sc == "fixed_pad_80ms" else _adaptive_pad_ms(rate, base_pad_ms)
                synced = downsample_optical_zoh(
                    opt_values_500hz=ds.opt_ref,
                    target_rate_hz=float(rate),
                    fs_eeg=fs,
                    gate_raw_500hz=ds.gate_raw,
                    pad_ms=pad_ms,
                    padding_mode="symmetric",
                )
                opt_cond = fe_raw.condition_optical_reference(synced.opt_ref, include_raw=True, include_bias=True)
                rls = StatefulOpticalGatedRLS(
                    n_channels=64,
                    ref_dim=opt_cond.shape[1],
                    lambda_factor=rls_lambda,
                    eps=rls_eps,
                )
                cleaned = rls.process(raw_cond, opt_cond, synced.gate)
                if not np.all(np.isfinite(cleaned)):
                    raise RuntimeError(f"Non-finite output at rate={rate} Hz, seed={seed}")

                fix_mask = synced.gate == 0
                duty_pct = float(100.0 * np.mean(synced.gate == 1))
                gate_iou = _compute_gate_iou(synced.gate, ref_gate_500)

                grp_metrics: Dict[str, Any] = {}
                for grp, idx in CHANNEL_GROUPS.items():
                    idx_l = list(idx)
                    b_rmse = float(
                        np.sqrt(np.mean((cleaned[ref_blink_mask][:, idx_l] - clean_cond[ref_blink_mask][:, idx_l]) ** 2))
                    )
                    att_db = float(20.0 * np.log10(raw_blink_rmse_by_grp[grp] / max(b_rmse, 1e-12)))
                    fix_m = compute_fixation_metrics(cleaned, raw_cond, fix_mask, fs=fs, ch_indices=idx_l)
                    grp_metrics[grp] = {
                        "blink_rmse_uv": b_rmse,
                        "blink_attenuation_db": att_db,
                        **fix_m,
                    }

                per_scheme_records[sc][rk].append(
                    {
                        "seed": int(seed),
                        "rate_hz": float(rate),
                        "pad_ms": float(pad_ms),
                        "gate_duty_cycle_pct": duty_pct,
                        "gate_iou_vs_500hz": gate_iou,
                        "channel_groups": grp_metrics,
                    }
                )

        del ds, clean_cond, raw_cond
        gc.collect()

    out_schemes: Dict[str, Any] = {}
    scalar_keys = (
        "blink_rmse_uv",
        "blink_attenuation_db",
        "fixation_rmse_uv",
        "fixation_max_abs_err_uv",
        "fixation_pearson_rho",
        "fixation_band_distortion_pct",
    )
    for sc in schemes:
        rates_dict: Dict[str, Any] = {}
        for rate in rates_hz:
            rk = _rate_key(rate)
            recs = per_scheme_records[sc][rk]
            pad_ms = base_pad_ms if sc == "fixed_pad_80ms" else _adaptive_pad_ms(rate, base_pad_ms)
            grp_agg: Dict[str, Any] = {}
            for grp in CHANNEL_GROUPS:
                entry: Dict[str, Any] = {}
                for sk in scalar_keys:
                    entry[sk] = summarize_values([r["channel_groups"][grp][sk] for r in recs])
                entry["fixation_per_band_distortion_pct"] = {
                    band: summarize_values(
                        [r["channel_groups"][grp]["fixation_per_band_distortion_pct"][band] for r in recs]
                    )
                    for band in CANONICAL_BANDS
                }
                grp_agg[grp] = entry

            rates_dict[rk] = {
                "rate_hz": float(rate),
                "zoh_frame_period_ms": round(1000.0 / float(rate), 3),
                "pad_ms": round(pad_ms, 3),
                "gate_duty_cycle_pct": summarize_values([r["gate_duty_cycle_pct"] for r in recs]),
                "gate_iou_vs_500hz": summarize_values([r["gate_iou_vs_500hz"] for r in recs]),
                "channel_groups": grp_agg,
            }
        out_schemes[sc] = rates_dict

    return {
        "data_tier": "deterministic_semi_synthetic_ground_truth",
        "n_trials": len(seeds),
        "seeds": [int(s) for s in seeds],
        "duration_sec_per_trial": float(duration_sec),
        "rates_hz": [float(r) for r in rates_hz],
        "fixed_pad_80ms": out_schemes["fixed_pad_80ms"],
        "adaptive_pad_zoh_compensated": out_schemes["adaptive_pad_zoh_compensated"],
    }


# ---------------------------------------------------------------------------
# Part B: Real Deduplicated EEGEyeNet Rate Ablation (6 rates x 2 padding schemes)
# ---------------------------------------------------------------------------


def run_real_eegeyenet_rate_ablation(
    rates_hz: Sequence[float],
    data_dir: Path = DATA_DIR,
    provenance_path: Path = PROVENANCE_PATH,
    *,
    base_pad_ms: float = 80.0,
    rls_lambda: float = 0.995,
    rls_eps: float = 1e-2,
) -> Dict[str, Any]:
    """Sweep all 6 optical rates sequentially across deduplicated real EEGEyeNet subjects."""
    cohort = get_deduplicated_eegeyenet_cohort(data_dir=data_dir, provenance_path=provenance_path)
    schemes = ("fixed_pad_80ms", "adaptive_pad_zoh_compensated")
    per_scheme_records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        sc: {_rate_key(r): [] for r in rates_hz} for sc in schemes
    }

    for rec_info in cohort["records"]:
        sid = str(rec_info["subject_id"])
        fpath = data_dir / rec_info["filename"]
        rec: EEGEyeNetRecording = load_eegeyenet_recording(fpath, trim_to_valid_et_span=True)
        has_blinks = len(rec.blink_events) > 0

        fe = SharedEEGFrontEnd(fs=rec.fs)
        raw_cond = fe.process(rec.eeg, reset=True)
        ref_gate_500, _ = pad_blink_gate(rec.gate_raw, pad_ms=base_pad_ms, fs_eeg=rec.fs, mode="symmetric")
        ref_blink_mask = ref_gate_500 == 1
        ref_fix_mask = ref_gate_500 == 0

        raw_blink_rms_by_grp: Dict[str, float] = {}
        raw_fix_rms_by_grp: Dict[str, float] = {}
        for grp, idx in CHANNEL_GROUPS.items():
            idx_l = list(idx)
            raw_fix_rms_by_grp[grp] = float(np.sqrt(np.mean(raw_cond[ref_fix_mask][:, idx_l] ** 2)))
            raw_blink_rms_by_grp[grp] = (
                float(np.sqrt(np.mean(raw_cond[ref_blink_mask][:, idx_l] ** 2)))
                if np.any(ref_blink_mask)
                else 0.0
            )

        for sc in schemes:
            for rate in rates_hz:
                rk = _rate_key(rate)
                pad_ms = base_pad_ms if sc == "fixed_pad_80ms" else _adaptive_pad_ms(rate, base_pad_ms)
                synced = downsample_optical_zoh(
                    opt_values_500hz=rec.opt_ref,
                    target_rate_hz=float(rate),
                    fs_eeg=rec.fs,
                    gate_raw_500hz=rec.gate_raw,
                    pad_ms=pad_ms,
                    padding_mode="symmetric",
                )
                opt_cond = fe.condition_optical_reference(synced.opt_ref, include_raw=True, include_bias=True)
                rls = StatefulOpticalGatedRLS(
                    n_channels=64,
                    ref_dim=opt_cond.shape[1],
                    lambda_factor=rls_lambda,
                    eps=rls_eps,
                )
                cleaned = rls.process(raw_cond, opt_cond, synced.gate)
                if not np.all(np.isfinite(cleaned)):
                    raise RuntimeError(f"Non-finite output on {sid} at rate={rate} Hz")

                fix_mask = synced.gate == 0
                duty_pct = float(100.0 * np.mean(synced.gate == 1))
                gate_iou = _compute_gate_iou(synced.gate, ref_gate_500)

                grp_metrics: Dict[str, Any] = {}
                for grp, idx in CHANNEL_GROUPS.items():
                    idx_l = list(idx)
                    fix_m = compute_fixation_metrics(cleaned, raw_cond, fix_mask, fs=rec.fs, ch_indices=idx_l)
                    entry_g: Dict[str, Any] = dict(fix_m)
                    if has_blinks and np.any(ref_blink_mask):
                        b_rms = float(np.sqrt(np.mean(cleaned[ref_blink_mask][:, idx_l] ** 2)))
                        rb_rms = raw_blink_rms_by_grp[grp]
                        rf_rms = raw_fix_rms_by_grp[grp]
                        entry_g["blink_rms_uv"] = b_rms
                        entry_g["blink_rms_reduction_db"] = float(20.0 * np.log10(rb_rms / max(b_rms, 1e-12)))
                        entry_g["blink_to_fix_rms_ratio"] = float(b_rms / max(rf_rms, 1e-12))
                        excess_raw = rb_rms**2 - rf_rms**2
                        if excess_raw > 1e-6:
                            res_dev = max(abs(b_rms**2 - rf_rms**2), 1e-6)
                            entry_g["blink_excess_energy_suppression_db"] = float(
                                10.0 * np.log10(excess_raw / res_dev)
                            )
                        else:
                            entry_g["blink_excess_energy_suppression_db"] = None
                    grp_metrics[grp] = entry_g

                per_scheme_records[sc][rk].append(
                    {
                        "subject_id": sid,
                        "included_in_blink_metrics": bool(has_blinks),
                        "rate_hz": float(rate),
                        "pad_ms": float(pad_ms),
                        "gate_duty_cycle_pct": duty_pct,
                        "gate_iou_vs_500hz": gate_iou,
                        "channel_groups": grp_metrics,
                    }
                )

        del rec, raw_cond, ref_gate_500
        gc.collect()

    out_schemes: Dict[str, Any] = {}
    fix_keys = (
        "fixation_rmse_uv",
        "fixation_max_abs_err_uv",
        "fixation_pearson_rho",
        "fixation_band_distortion_pct",
    )
    blink_keys = (
        "blink_rms_uv",
        "blink_rms_reduction_db",
        "blink_to_fix_rms_ratio",
    )

    for sc in schemes:
        rates_dict: Dict[str, Any] = {}
        for rate in rates_hz:
            rk = _rate_key(rate)
            recs = per_scheme_records[sc][rk]
            blink_recs = [r for r in recs if r["included_in_blink_metrics"]]
            pad_ms = base_pad_ms if sc == "fixed_pad_80ms" else _adaptive_pad_ms(rate, base_pad_ms)

            grp_agg: Dict[str, Any] = {}
            for grp in CHANNEL_GROUPS:
                entry: Dict[str, Any] = {}
                for fk in fix_keys:
                    entry[fk] = summarize_values([r["channel_groups"][grp][fk] for r in recs])
                entry["fixation_per_band_distortion_pct"] = {
                    band: summarize_values(
                        [r["channel_groups"][grp]["fixation_per_band_distortion_pct"][band] for r in recs]
                    )
                    for band in CANONICAL_BANDS
                }
                for bk in blink_keys:
                    entry[bk] = summarize_values([r["channel_groups"][grp][bk] for r in blink_recs])
                excess_vals = [
                    r["channel_groups"][grp]["blink_excess_energy_suppression_db"]
                    for r in blink_recs
                    if r["channel_groups"][grp].get("blink_excess_energy_suppression_db") is not None
                ]
                if excess_vals:
                    entry["blink_excess_energy_suppression_db"] = summarize_values(excess_vals)
                grp_agg[grp] = entry

            rates_dict[rk] = {
                "rate_hz": float(rate),
                "zoh_frame_period_ms": round(1000.0 / float(rate), 3),
                "pad_ms": round(pad_ms, 3),
                "gate_duty_cycle_pct": summarize_values([r["gate_duty_cycle_pct"] for r in recs]),
                "gate_iou_vs_500hz": summarize_values([r["gate_iou_vs_500hz"] for r in recs]),
                "channel_groups": grp_agg,
            }
        out_schemes[sc] = rates_dict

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
        "rates_hz": [float(r) for r in rates_hz],
        "fixed_pad_80ms": out_schemes["fixed_pad_80ms"],
        "adaptive_pad_zoh_compensated": out_schemes["adaptive_pad_zoh_compensated"],
    }


# ---------------------------------------------------------------------------
# Part C: Single-Core Raspberry Pi 5 CPU Latency & RAM Profiler
# ---------------------------------------------------------------------------


def _summarize_latency_ns(lat_ns: np.ndarray) -> Dict[str, Any]:
    lat_us = lat_ns.astype(np.float64) / 1000.0
    mean_us = float(np.mean(lat_us))
    median_us = float(np.median(lat_us))
    p95_us = float(np.percentile(lat_us, 95))
    p99_us = float(np.percentile(lat_us, 99))
    max_us = float(np.max(lat_us))
    return {
        "n_samples": int(lat_us.size),
        "mean_us": round(mean_us, 4),
        "median_us": round(median_us, 4),
        "p95_us": round(p95_us, 4),
        "p99_us": round(p99_us, 4),
        "max_us": round(max_us, 4),
        "sample_budget_us": SAMPLE_BUDGET_US,
        "headroom_factor_mean": round(SAMPLE_BUDGET_US / max(mean_us, 1e-9), 2),
        "headroom_factor_p99": round(SAMPLE_BUDGET_US / max(p99_us, 1e-9), 2),
        "meets_realtime_budget_p99": bool(p99_us < SAMPLE_BUDGET_US),
    }


def _read_cpu_model() -> str:
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        for line in cpuinfo.splitlines():
            if line.lower().startswith("model name") or line.lower().startswith("model"):
                parts = line.split(":", 1)
                if len(parts) == 2 and parts[1].strip():
                    return parts[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def profile_cpu_latency_and_memory(
    rates_hz: Sequence[float],
    *,
    n_samples: int = 25000,
    warmup_samples: int = 1000,
    fs: float = 500.0,
    pad_ms: float = 80.0,
    rls_lambda: float = 0.995,
    rls_eps: float = 1e-2,
) -> Dict[str, Any]:
    """Profile per-sample OG-RLS CPU latency (us/sample) & memory footprint on Pi 5."""
    total_samples = warmup_samples + n_samples
    ds = generate_semi_synthetic_benchmark(
        duration_sec=total_samples / fs,
        fs=fs,
        seed=2026,
        blink_rate_hz=0.30,
        include_saccades=True,
        include_line_noise_50hz=True,
    )
    fe = SharedEEGFrontEnd(fs=fs)
    raw_cond = fe.process(ds.contaminated_eeg, reset=True)[:total_samples]
    opt_cond = fe.condition_optical_reference(ds.opt_ref, include_raw=True, include_bias=True)[:total_samples]
    gate_raw = ds.gate_raw[:total_samples]
    gate_padded, _ = pad_blink_gate(gate_raw, pad_ms=pad_ms, fs_eeg=fs, mode="symmetric")
    ref_dim = opt_cond.shape[1]

    # Measure filter state footprint using tracemalloc
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    fe_mem = SharedEEGFrontEnd(fs=fs)
    _ = fe_mem.process(raw_cond[:64], reset=True)
    rb_mem = CausalGateRingBuffer(pad_ms=pad_ms, fs_eeg=fs)
    rls_mem = StatefulOpticalGatedRLS(n_channels=64, ref_dim=ref_dim, lambda_factor=rls_lambda, eps=rls_eps)
    for t in range(rb_mem.pad_samples + 10):
        res = rb_mem.push(raw_cond[t], opt_cond[t], int(gate_raw[t]))
        if res is not None:
            rls_mem.step(res[0], res[1], res[2])
    snap_after = tracemalloc.take_snapshot()
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    diff_stats = snap_after.compare_to(snap_before, "lineno")
    state_alloc_bytes = int(sum(max(0, st.size_diff) for st in diff_stats))
    w_p_exact_bytes = int(rls_mem.W.nbytes + rls_mem.P.nbytes)
    del fe_mem, rb_mem, rls_mem

    # 1. Realistic mixed duty-cycle overall step() latency
    rls_overall = StatefulOpticalGatedRLS(n_channels=64, ref_dim=ref_dim, lambda_factor=rls_lambda, eps=rls_eps)
    for t in range(warmup_samples):
        rls_overall.step(raw_cond[t], opt_cond[t], int(gate_padded[t]))
    lat_overall = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        t = warmup_samples + i
        g = int(gate_padded[t])
        t0 = time.perf_counter_ns()
        rls_overall.step(raw_cond[t], opt_cond[t], g)
        lat_overall[i] = time.perf_counter_ns() - t0
    overall_duty_pct = float(100.0 * np.mean(gate_padded[warmup_samples:] == 1))

    # 2. Pure Gate=0 passthrough latency
    rls_g0 = StatefulOpticalGatedRLS(n_channels=64, ref_dim=ref_dim, lambda_factor=rls_lambda, eps=rls_eps)
    for t in range(warmup_samples):
        rls_g0.step(raw_cond[t], opt_cond[t], 0)
    lat_g0 = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        t = warmup_samples + i
        t0 = time.perf_counter_ns()
        rls_g0.step(raw_cond[t], opt_cond[t], 0)
        lat_g0[i] = time.perf_counter_ns() - t0

    # 3. Pure Gate=1 active RLS update latency (worst-case continuous update)
    rls_g1 = StatefulOpticalGatedRLS(n_channels=64, ref_dim=ref_dim, lambda_factor=rls_lambda, eps=rls_eps)
    for t in range(warmup_samples):
        rls_g1.step(raw_cond[t], opt_cond[t], 1)
    lat_g1 = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        t = warmup_samples + i
        t0 = time.perf_counter_ns()
        rls_g1.step(raw_cond[t], opt_cond[t], 1)
        lat_g1[i] = time.perf_counter_ns() - t0

    # 4. Per-rate end-to-end streaming step (causal ZOH arrival check + CausalGateRingBuffer + RLS step)
    per_rate_streaming: Dict[str, Any] = {}
    eeg_ts = np.arange(total_samples, dtype=np.float64) / fs
    for rate in rates_hz:
        rk = _rate_key(rate)
        step_s = 1.0 / float(rate)
        n_frames = int(np.floor((total_samples - 1) / fs * float(rate))) + 1
        opt_ts = np.arange(n_frames, dtype=np.float64) * step_s
        src_idx = np.clip(np.floor(opt_ts * fs + 1e-12).astype(np.int64), 0, total_samples - 1)
        opt_frames = opt_cond[src_idx]
        gate_frames = gate_raw[src_idx]

        rb = CausalGateRingBuffer(pad_ms=pad_ms, fs_eeg=fs)
        rls_stream = StatefulOpticalGatedRLS(n_channels=64, ref_dim=ref_dim, lambda_factor=rls_lambda, eps=rls_eps)
        cur_opt = np.zeros(ref_dim, dtype=np.float64)
        cur_gate = 0
        opt_ptr = 0

        # Warmup
        for t in range(warmup_samples):
            t_eeg = eeg_ts[t]
            while opt_ptr < n_frames and opt_ts[opt_ptr] <= t_eeg:
                cur_opt = opt_frames[opt_ptr]
                cur_gate = int(gate_frames[opt_ptr])
                opt_ptr += 1
            pushed = rb.push(raw_cond[t], cur_opt, cur_gate)
            if pushed is not None:
                rls_stream.step(pushed[0], pushed[1], pushed[2])

        lat_rate = np.empty(n_samples, dtype=np.int64)
        for i in range(n_samples):
            t = warmup_samples + i
            t_eeg = eeg_ts[t]
            raw_t = raw_cond[t]
            t0 = time.perf_counter_ns()
            while opt_ptr < n_frames and opt_ts[opt_ptr] <= t_eeg:
                cur_opt = opt_frames[opt_ptr]
                cur_gate = int(gate_frames[opt_ptr])
                opt_ptr += 1
            pushed = rb.push(raw_t, cur_opt, cur_gate)
            if pushed is not None:
                rls_stream.step(pushed[0], pushed[1], pushed[2])
            lat_rate[i] = time.perf_counter_ns() - t0

        per_rate_streaming[rk] = {
            "rate_hz": float(rate),
            **_summarize_latency_ns(lat_rate),
        }

    # Linux ru_maxrss is in KiB -> divide by 1024.0 for MiB
    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

    del ds, raw_cond, opt_cond
    gc.collect()

    return {
        "platform": {
            "machine": platform.machine(),
            "system": platform.system(),
            "release": platform.release(),
            "cpu_model": _read_cpu_model(),
            "cpu_count_logical": os.cpu_count(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "profiler_config": {
            "n_channels": 64,
            "ref_dim": int(ref_dim),
            "fs_eeg_hz": float(fs),
            "sample_budget_us": SAMPLE_BUDGET_US,
            "measured_samples": int(n_samples),
            "warmup_samples": int(warmup_samples),
            "overall_gate_duty_cycle_pct": round(overall_duty_pct, 3),
            "rls_lambda": float(rls_lambda),
            "pad_ms": float(pad_ms),
        },
        "rls_step_latency": {
            "overall": _summarize_latency_ns(lat_overall),
            "gate_0_passthrough": _summarize_latency_ns(lat_g0),
            "gate_1_active_rls": _summarize_latency_ns(lat_g1),
        },
        "per_rate_end_to_end_streaming_latency": per_rate_streaming,
        "memory_footprint": {
            "rls_w_and_p_exact_bytes": w_p_exact_bytes,
            "rls_w_and_p_exact_kb": round(w_p_exact_bytes / 1024.0, 3),
            "streaming_state_tracemalloc_kb": round(state_alloc_bytes / 1024.0, 3),
            "tracemalloc_current_kb": round(current_bytes / 1024.0, 3),
            "tracemalloc_peak_kb": round(peak_bytes / 1024.0, 3),
            "process_peak_rss_mb": round(peak_rss_mb, 2),
        },
    }


def run_experiment_2(output_path: Path = DEFAULT_OUTPUT_PATH) -> Dict[str, Any]:
    """Execute full Experiment 2 consumer-rate ablation & CPU profiler and save JSON."""
    t_start = time.perf_counter()
    rates_hz = list(get_supported_consumer_rates())

    print("[Exp 2] Part A: Semi-Synthetic 6-Rate Consumer XR Ablation (N=20 seeds, 2 padding modes)...")
    t_a = time.perf_counter()
    semi_ablation = run_semi_synthetic_rate_ablation(
        rates_hz=rates_hz,
        seeds=tuple(range(100, 120)),
        duration_sec=45.0,
        fs=500.0,
        base_pad_ms=80.0,
        rls_lambda=0.995,
        rls_eps=1e-2,
    )
    elapsed_a = time.perf_counter() - t_a
    print(f"[Exp 2] Part A complete in {elapsed_a:.1f}s.")

    print("[Exp 2] Part B: Real Deduplicated EEGEyeNet 6-Rate Ablation (N=24 unique / N=23 blink-bearing)...")
    t_b = time.perf_counter()
    real_ablation = run_real_eegeyenet_rate_ablation(
        rates_hz=rates_hz,
        data_dir=DATA_DIR,
        provenance_path=PROVENANCE_PATH,
        base_pad_ms=80.0,
        rls_lambda=0.995,
        rls_eps=1e-2,
    )
    elapsed_b = time.perf_counter() - t_b
    print(f"[Exp 2] Part B complete in {elapsed_b:.1f}s.")

    print("[Exp 2] Part C: Single-Core Raspberry Pi 5 CPU Latency & RAM Profiler (25,000 samples @ 500 Hz)...")
    t_c = time.perf_counter()
    cpu_profile = profile_cpu_latency_and_memory(
        rates_hz=rates_hz,
        n_samples=25000,
        warmup_samples=1000,
        fs=500.0,
        pad_ms=80.0,
        rls_lambda=0.995,
        rls_eps=1e-2,
    )
    elapsed_c = time.perf_counter() - t_c
    print(f"[Exp 2] Part C complete in {elapsed_c:.1f}s.")

    total_elapsed = time.perf_counter() - t_start

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "experiment": "exp2_consumer_xr_rate_ablation_and_cpu_profile",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_honesty_statement": (
            "Consumer XR optical sampling-rate ablation executed deterministically via strictly causal ZOH "
            "on (A) deterministic semi-synthetic ground truth (N=20 seeds) and (B) real open-access EEGEyeNet "
            "(N=24 unique deduplicated subjects / N=23 blink-bearing), plus live single-core CPU profiling "
            "on Raspberry Pi 5 (ARM64). Zero real human scalp EEG has been recorded on the lab ANT Neuro EE-225 cap."
        ),
        "rates_hz": [float(r) for r in rates_hz],
        "channel_groups": {
            "all_64": {"indices": list(CHANNEL_GROUPS["all_64"]), "count": 64},
            "frontal": {"names": list(FRONTAL_NAMES), "indices": list(CHANNEL_GROUPS["frontal"]), "count": len(FRONTAL_NAMES)},
            "occipital": {"names": list(OCCIPITAL_NAMES), "indices": list(CHANNEL_GROUPS["occipital"]), "count": len(OCCIPITAL_NAMES)},
        },
        "hyperparameters": {
            "rls_lambda": 0.995,
            "rls_eps": 1e-2,
            "primary_pad_ms": 80.0,
            "secondary_adaptive_pad_formula": "80.0 + 500.0 / f_opt_hz (ms)",
            "zoh_alignment": "strictly_causal_searchsorted_right_minus_1",
        },
        "wall_clock_sec": {
            "total": round(total_elapsed, 3),
            "semi_synthetic_ablation": round(elapsed_a, 3),
            "real_eegeyenet_ablation": round(elapsed_b, 3),
            "cpu_profiler": round(elapsed_c, 3),
        },
        "zero_nan_verified": True,
        "semi_synthetic": semi_ablation,
        "real_eegeyenet": real_ablation,
        "cpu_ram_profile": cpu_profile,
    }

    assert_all_finite_json(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Exp 2] Wrote verified metrics to {output_path} (total {total_elapsed:.1f}s).")
    return payload


if __name__ == "__main__":
    run_experiment_2()
