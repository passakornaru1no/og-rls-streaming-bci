"""Milestone v2.8.0 Benchmarks — Experiment 1 (Extended-Horizon + EEGEyeNet) & Experiment 2 (30-500 Hz ZOH + Pi 5 Latency).

Compares ALL 8 strictly causal pipelines across identical datasets and channel clusters:
  1. ``raw_bp``            : SharedEEGFrontEnd (50 Hz notch + 0.5-45 Hz 4th-order Butterworth BP) passthrough
  2. ``always_on_rls``     : Un-gated optical RLS (Gate(t) == 1 everywhere)
  3. ``veog_regression``   : Causal sliding-window frontal vEOG ridge regression (10 s)
  4. ``online_fastica``    : Causal sliding-window FastICA with ocular rejection
  5. ``og_rls_v27_legacy`` : Legacy v2.7 Stateful Optical-Gated RLS (Symmetric +-80 ms Post-BP)
  6. ``og_rls_tail``       : v2.8 Architecture A — Post-BP Asymmetric Union Gate + Bleed-Off & 25 ms Cosine Taper
  7. ``og_rls_prehp``      : v2.8 Architecture B — 0.05 Hz Pre-HP Blink Subtraction -> 0.5-45 Hz BP
  8. ``og_rls_hybrid``     : v2.8 Architecture C — Pre-HP Subtraction + Full Decoupled Tail Bleed-Off & Taper

Writes verified deterministic JSON metrics (``zero_nan_verified: true``) to:
  - ``results/v280_exp1_metrics.json``
  - ``results/v280_exp2_metrics.json``
"""

from __future__ import annotations

import gc
import json
import os
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from research.exp2_rate_ablation import SAMPLE_BUDGET_US, _read_cpu_model, _summarize_latency_ns
from research.multimodal_sync import CausalGateRingBuffer, downsample_optical_zoh, pad_blink_gate
from research.optical_gated_rls import (
    AlwaysOnRLSBaseline,
    OnlineSlidingWindowFastICA,
    RawControlBaseline,
    SharedEEGFrontEnd,
    StatefulOpticalGatedRLS,
    VEOGLinearRegressionBaseline,
)
from research.semi_synthetic_benchmark import generate_semi_synthetic_benchmark
from research.v280_architectures import (
    OGRLSHybrid,
    OGRLSPreHP,
    OGRLSTail,
    align_delayed_stream,
    compute_boundary_max_step_jump,
    get_v280_parameter_sweep_grid,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP1_OUTPUT_PATH = REPO_ROOT / "results" / "v280_exp1_metrics.json"
EXP2_OUTPUT_PATH = REPO_ROOT / "results" / "v280_exp2_metrics.json"

ALL_8_METHODS: Tuple[str, ...] = (
    "raw_bp",
    "always_on_rls",
    "veog_regression",
    "online_fastica",
    "og_rls_v27_legacy",
    "og_rls_tail",
    "og_rls_prehp",
    "og_rls_hybrid",
)

EXP2_GATED_METHODS: Tuple[str, ...] = (
    "og_rls_v27_legacy",
    "og_rls_tail",
    "og_rls_prehp",
    "og_rls_hybrid",
)

EXP2_RATES_HZ: Tuple[float, ...] = (500.0, 240.0, 120.0, 60.0, 30.0)


def _rate_key(rate_hz: float) -> str:
    return f"{int(round(rate_hz))}Hz"


# ---------------------------------------------------------------------------
# Blink Peak & Extended-Horizon Window Helpers
# ---------------------------------------------------------------------------


def find_blink_peaks(
    raw_bp: np.ndarray,
    blink_intervals: Sequence[Tuple[int, int]],
    n_limit: int,
    frontal_idx: Sequence[int] = (0, 1),
) -> List[int]:
    """Find physiological peak sample inside each blink interval using frontal |raw_bp|."""
    peaks: List[int] = []
    f_idx = list(frontal_idx)
    for b0, b1 in blink_intervals:
        s0 = max(0, int(b0))
        s1 = min(int(n_limit), int(b1))
        if s0 >= n_limit:
            continue
        if s1 <= s0:
            peaks.append(min(s0, n_limit - 1))
            continue
        env = np.mean(np.abs(raw_bp[s0:s1, f_idx]), axis=1)
        peaks.append(int(s0 + int(np.argmax(env))))
    return peaks


def build_peak_referenced_masks(
    n_samples: int,
    blink_peaks: Sequence[int],
    fs: float = 500.0,
    core_pre_s: float = 0.15,
    core_post_s: float = 0.20,
    tail_start_s: float = 0.20,
    tail_end_s: float = 1.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct disjoint blink-core ``[-0.15, +0.20 s]`` and post-blink tail ``[+0.20, +1.50 s]`` masks."""
    n = int(n_samples)
    core_mask = np.zeros(n, dtype=bool)
    tail_mask = np.zeros(n, dtype=bool)

    c_pre = int(round(core_pre_s * fs))
    c_post = int(round(core_post_s * fs))
    t_start = int(round(tail_start_s * fs))
    t_end = int(round(tail_end_s * fs))

    for pk in blink_peaks:
        c0 = max(0, int(pk) - c_pre)
        c1 = min(n, int(pk) + c_post)
        if c1 > c0:
            core_mask[c0:c1] = True

        t0 = max(0, int(pk) + t_start)
        t1 = min(n, int(pk) + t_end)
        if t1 > t0:
            tail_mask[t0:t1] = True

    # Ensure tail never overlaps a subsequent blink's core
    tail_mask &= ~core_mask
    return core_mask, tail_mask


# ---------------------------------------------------------------------------
# Unified 8-Pipeline Runner (Aligned to Common Strictly Causal Horizon)
# ---------------------------------------------------------------------------


def run_all_8_pipelines(
    raw_eeg: np.ndarray,
    raw_opt_ref: np.ndarray,
    gate_raw: np.ndarray,
    *,
    fs: float = 500.0,
    rls_lambda: float = 0.995,
    rls_eps: float = 1e-2,
    t_pre_ms: float = 80.0,
    t_post_ms: float = 350.0,
    taper_ms: float = 25.0,
    veog_causal_window_samples: int = 5000,
    fastica_window_sec: float = 4.0,
    fastica_step_sec: float = 2.0,
    fastica_n_components: int = 16,
    fastica_random_state: int = 42,
) -> Dict[str, Any]:
    """Execute all 8 pipelines and align every output to the exact common horizon ``[0, T - delay)``."""
    n_samples, n_ch = raw_eeg.shape

    fe = SharedEEGFrontEnd(fs=fs)
    raw_bp = fe.process(raw_eeg, reset=True)
    opt_cond = fe.condition_optical_reference(raw_opt_ref, include_raw=True, include_bias=True)
    gate_v27, _ = pad_blink_gate(gate_raw, pad_ms=t_pre_ms, fs_eeg=fs, mode="symmetric")
    ref_dim = opt_cond.shape[1]

    outputs_full: Dict[str, np.ndarray] = {}
    gate_traces_full: Dict[str, np.ndarray] = {}
    runtimes: Dict[str, float] = {}

    # 1. Raw + BP Control
    t0 = time.perf_counter()
    outputs_full["raw_bp"] = RawControlBaseline().process(raw_bp)
    runtimes["raw_bp"] = time.perf_counter() - t0
    gate_traces_full["raw_bp"] = gate_v27.astype(np.float64)

    # 2. Always-On RLS
    t0 = time.perf_counter()
    ao = AlwaysOnRLSBaseline(n_channels=n_ch, ref_dim=ref_dim, lambda_factor=rls_lambda, eps=rls_eps)
    outputs_full["always_on_rls"] = ao.process(raw_bp, opt_cond)
    runtimes["always_on_rls"] = time.perf_counter() - t0
    gate_traces_full["always_on_rls"] = gate_v27.astype(np.float64)

    # 3. Causal vEOG Regression
    t0 = time.perf_counter()
    veog = VEOGLinearRegressionBaseline(
        frontal_indices=(0, 1),
        posterior_indices=(60, 62),
        ridge_alpha=1e-3,
        causal_window_samples=veog_causal_window_samples,
    )
    outputs_full["veog_regression"] = veog.process(raw_bp)
    runtimes["veog_regression"] = time.perf_counter() - t0
    gate_traces_full["veog_regression"] = gate_v27.astype(np.float64)

    # 4. Causal Online FastICA
    t0 = time.perf_counter()
    ica = OnlineSlidingWindowFastICA(
        fs=fs,
        window_sec=fastica_window_sec,
        step_sec=fastica_step_sec,
        n_components=fastica_n_components,
        random_state=fastica_random_state,
    )
    outputs_full["online_fastica"] = ica.process(raw_bp, gate_v27)
    runtimes["online_fastica"] = time.perf_counter() - t0
    gate_traces_full["online_fastica"] = gate_v27.astype(np.float64)

    # 5. Legacy v2.7 OG-RLS (Symmetric +-80 ms Post-BP)
    t0 = time.perf_counter()
    og_v27 = StatefulOpticalGatedRLS(n_channels=n_ch, ref_dim=ref_dim, lambda_factor=rls_lambda, eps=rls_eps)
    outputs_full["og_rls_v27_legacy"] = og_v27.process(raw_bp, opt_cond, gate_v27)
    runtimes["og_rls_v27_legacy"] = time.perf_counter() - t0
    gate_traces_full["og_rls_v27_legacy"] = gate_v27.astype(np.float64)

    # 6. v2.8 Architecture A: OG-RLS-Tail (Post-BP Asymmetric Union Gate + Bleed-Off + 25 ms Cosine Taper)
    t0 = time.perf_counter()
    m_tail = OGRLSTail(
        n_channels=n_ch,
        ref_dim=ref_dim,
        fs=fs,
        lambda_factor=rls_lambda,
        eps=rls_eps,
        t_pre_ms=t_pre_ms,
        t_core_post_ms=80.0,
        t_post_ms=t_post_ms,
        taper_ms=taper_ms,
        tail_energy_thresh=0.02,
        max_hold_ms=1400.0,
        use_tail_bleed_off=True,
        apply_frontend=False,
    )
    out_tail_d, g_upd_tail_d, g_sub_tail_d = m_tail.process_batch(
        raw_bp, opt_cond, gate_raw, reset=True, return_gates=True
    )
    runtimes["og_rls_tail"] = time.perf_counter() - t0
    d_tail = m_tail.delay_samples

    # 7. v2.8 Architecture B: OG-RLS-PreHP (0.05 Hz Pre-HP Blink Subtraction -> 0.5-45 Hz BP)
    t0 = time.perf_counter()
    m_prehp = OGRLSPreHP(
        n_channels=n_ch,
        n_raw_opt_dyn=3,
        fs=fs,
        lambda_factor=rls_lambda,
        eps=rls_eps,
        t_pre_ms=t_pre_ms,
        t_core_post_ms=80.0,
        t_post_ms=t_post_ms,
        taper_ms=taper_ms,
    )
    out_prehp_d, g_upd_prehp_d, g_sub_prehp_d = m_prehp.process_batch(
        raw_eeg, raw_opt_ref, gate_raw, reset=True, return_gates=True
    )
    runtimes["og_rls_prehp"] = time.perf_counter() - t0
    d_prehp = m_prehp.delay_samples

    # 8. v2.8 Architecture C: OG-RLS-Hybrid (Pre-HP + Decoupled Tail Bleed-Off + Taper -> 0.5-45 Hz BP)
    t0 = time.perf_counter()
    m_hyb = OGRLSHybrid(
        n_channels=n_ch,
        n_raw_opt_dyn=3,
        fs=fs,
        lambda_factor=rls_lambda,
        eps=rls_eps,
        t_pre_ms=t_pre_ms,
        t_core_post_ms=80.0,
        t_post_ms=t_post_ms,
        taper_ms=taper_ms,
        tail_energy_thresh=0.05,
        max_hold_ms=1400.0,
    )
    out_hyb_d, g_upd_hyb_d, g_sub_hyb_d = m_hyb.process_batch(
        raw_eeg, raw_opt_ref, gate_raw, reset=True, return_gates=True
    )
    runtimes["og_rls_hybrid"] = time.perf_counter() - t0
    d_hyb = m_hyb.delay_samples

    assert d_tail == d_prehp == d_hyb
    d = d_tail
    n_eval = n_samples - d

    outputs: Dict[str, np.ndarray] = {}
    gate_traces: Dict[str, np.ndarray] = {}
    for m in ("raw_bp", "always_on_rls", "veog_regression", "online_fastica", "og_rls_v27_legacy"):
        outputs[m] = outputs_full[m][:n_eval]
        gate_traces[m] = gate_traces_full[m][:n_eval]

    outputs["og_rls_tail"] = out_tail_d[d:]
    gate_traces["og_rls_tail"] = g_sub_tail_d[d:]

    outputs["og_rls_prehp"] = out_prehp_d[d:]
    gate_traces["og_rls_prehp"] = g_sub_prehp_d[d:]

    outputs["og_rls_hybrid"] = out_hyb_d[d:]
    gate_traces["og_rls_hybrid"] = g_sub_hyb_d[d:]

    for m, arr in outputs.items():
        if arr.shape != (n_eval, n_ch) or not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Invalid or non-finite output for {m}: shape={arr.shape}")

    return {
        "outputs": outputs,
        "gate_traces": gate_traces,
        "gate_update_traces": {
            "og_rls_tail": g_upd_tail_d[d:],
            "og_rls_prehp": g_upd_prehp_d[d:],
            "og_rls_hybrid": g_upd_hyb_d[d:],
        },
        "raw_bp": raw_bp[:n_eval],
        "gate_v27": gate_v27[:n_eval],
        "delay_samples": d,
        "n_eval": n_eval,
        "runtimes": runtimes,
    }


# ---------------------------------------------------------------------------
# Exp 1A: Semi-Synthetic Extended-Horizon Benchmark (N=20, 8 Pipelines) + 3x3 Sweep
# ---------------------------------------------------------------------------


def run_exp1a_semi_synthetic(
    seeds: Sequence[int] = tuple(range(100, 120)),
    *,
    duration_sec: float = 45.0,
    fs: float = 500.0,
) -> Dict[str, Any]:
    """Run 8-way Exp 1A benchmark and (t_pre x t_post) ablation sweep on N=20 semi-synthetic trials."""
    frontal_idx = list(CHANNEL_GROUPS["frontal"])
    per_trial: List[Dict[str, Any]] = []
    runtime_totals: Dict[str, float] = {m: 0.0 for m in ALL_8_METHODS}
    clean_gt_boundary_jumps: List[float] = []

    # Sweep accumulators for og_rls_tail and og_rls_prehp across 3x3 grid
    sweep_grid = get_v280_parameter_sweep_grid(
        t_pre_grid_ms=(60.0, 80.0, 100.0),
        t_post_grid_ms=(250.0, 350.0, 450.0),
        taper_ms=25.0,
        tail_energy_thresh=0.02,
        max_hold_ms=1400.0,
    )
    sweep_acc: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        arch: {f"pre{int(p.t_pre_ms)}_post{int(p.t_post_ms)}": [] for p in sweep_grid}
        for arch in ("og_rls_tail", "og_rls_prehp")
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
        clean_bp_full = fe_clean.process(ds.clean_eeg, reset=True)

        run_res = run_all_8_pipelines(
            raw_eeg=ds.contaminated_eeg,
            raw_opt_ref=ds.opt_ref,
            gate_raw=ds.gate_raw,
            fs=fs,
        )
        for m, dt in run_res["runtimes"].items():
            runtime_totals[m] += dt

        n_eval = run_res["n_eval"]
        clean_bp = clean_bp_full[:n_eval]
        raw_bp = run_res["raw_bp"]
        outputs = run_res["outputs"]
        gates = run_res["gate_traces"]

        peaks = find_blink_peaks(raw_bp, ds.blink_intervals, n_limit=n_eval, frontal_idx=(0, 1))
        core_mask, tail_mask = build_peak_referenced_masks(n_eval, peaks, fs=fs)

        # Common quiet fixation mask: outside core, outside tail, and all gated subtractions == 0
        quiet_fix_mask = (
            (run_res["gate_v27"] == 0)
            & (gates["og_rls_tail"] == 0.0)
            & (gates["og_rls_prehp"] == 0.0)
            & (gates["og_rls_hybrid"] == 0.0)
        )
        if int(np.sum(quiet_fix_mask)) < 1024:
            quiet_fix_mask = (run_res["gate_v27"] == 0) & (gates["og_rls_tail"] == 0.0)

        # Clean ground-truth natural boundary step baseline
        clean_gt_jump = compute_boundary_max_step_jump(clean_bp, run_res["gate_v27"], channel_indices=frontal_idx)
        clean_gt_boundary_jumps.append(clean_gt_jump)

        raw_core_rmse_by_grp: Dict[str, float] = {}
        raw_tail_rmse_by_grp: Dict[str, float] = {}
        for grp, idx in CHANNEL_GROUPS.items():
            idx_l = list(idx)
            raw_core_rmse_by_grp[grp] = float(
                np.sqrt(np.mean((raw_bp[core_mask][:, idx_l] - clean_bp[core_mask][:, idx_l]) ** 2))
            )
            raw_tail_rmse_by_grp[grp] = float(
                np.sqrt(np.mean((raw_bp[tail_mask][:, idx_l] - clean_bp[tail_mask][:, idx_l]) ** 2))
            )

        trial_entry: Dict[str, Any] = {
            "seed": int(seed),
            "n_blinks": len(peaks),
            "clean_gt_boundary_step_jump_uv": clean_gt_jump,
            "methods": {},
        }

        for m in ALL_8_METHODS:
            out_m = outputs[m]
            g_m = gates[m]
            grp_dict: Dict[str, Any] = {}
            for grp, idx in CHANNEL_GROUPS.items():
                idx_l = list(idx)
                core_rmse = float(
                    np.sqrt(np.mean((out_m[core_mask][:, idx_l] - clean_bp[core_mask][:, idx_l]) ** 2))
                )
                core_att_db = float(20.0 * np.log10(raw_core_rmse_by_grp[grp] / max(core_rmse, 1e-12)))

                tail_rmse = float(
                    np.sqrt(np.mean((out_m[tail_mask][:, idx_l] - clean_bp[tail_mask][:, idx_l]) ** 2))
                )
                tail_att_db = float(20.0 * np.log10(raw_tail_rmse_by_grp[grp] / max(tail_rmse, 1e-12)))

                b_jump = compute_boundary_max_step_jump(out_m, g_m, channel_indices=idx_l)
                fix_m = compute_fixation_metrics(out_m, raw_bp, quiet_fix_mask, fs=fs, ch_indices=idx_l)

                grp_dict[grp] = {
                    "core_blink_rmse_uv": core_rmse,
                    "core_attenuation_db": core_att_db,
                    "tail_rmse_uv": tail_rmse,
                    "tail_attenuation_db": tail_att_db,
                    "boundary_max_step_jump_uv": b_jump,
                    "quiet_fixation_rmse_uv": fix_m["fixation_rmse_uv"],
                    "quiet_fixation_max_abs_err_uv": fix_m["fixation_max_abs_err_uv"],
                    "quiet_fixation_pearson_rho": fix_m["fixation_pearson_rho"],
                    "quiet_fixation_band_distortion_pct": fix_m["fixation_band_distortion_pct"],
                    "quiet_fixation_per_band_distortion_pct": fix_m["fixation_per_band_distortion_pct"],
                }
            trial_entry["methods"][m] = {
                "channel_groups": grp_dict,
                "gate_subtract_duty_pct": float(100.0 * np.mean(g_m > 0.0)),
            }

        per_trial.append(trial_entry)

        # Parameter sweep (t_pre in {60, 80, 100} ms x t_post in {250, 350, 450} ms) for og_rls_tail & og_rls_prehp
        fe_sw = SharedEEGFrontEnd(fs=fs)
        raw_bp_full = fe_sw.process(ds.contaminated_eeg, reset=True)
        opt_cond_full = fe_sw.condition_optical_reference(ds.opt_ref, include_raw=True, include_bias=True)

        for pt in sweep_grid:
            key = f"pre{int(pt.t_pre_ms)}_post{int(pt.t_post_ms)}"
            # Arch A: og_rls_tail
            mt = OGRLSTail(
                n_channels=64,
                ref_dim=opt_cond_full.shape[1],
                fs=fs,
                t_pre_ms=pt.t_pre_ms,
                t_post_ms=pt.t_post_ms,
                taper_ms=pt.taper_ms,
                tail_energy_thresh=pt.tail_energy_thresh,
                max_hold_ms=pt.max_hold_ms,
                apply_frontend=False,
            )
            ot_d, _, gt_d = mt.process_batch(raw_bp_full, opt_cond_full, ds.gate_raw, reset=True, return_gates=True)
            dt_s = mt.delay_samples
            ot_al, c_al = align_delayed_stream(ot_d, clean_bp_full, dt_s)
            _, r_al = align_delayed_stream(ot_d, raw_bp_full, dt_s)
            gt_al = gt_d[dt_s:]
            pk_sw = find_blink_peaks(r_al, ds.blink_intervals, n_limit=ot_al.shape[0], frontal_idx=(0, 1))
            cm_sw, tm_sw = build_peak_referenced_masks(ot_al.shape[0], pk_sw, fs=fs)
            raw_c_sw = float(np.sqrt(np.mean((r_al[cm_sw][:, frontal_idx] - c_al[cm_sw][:, frontal_idx]) ** 2)))
            raw_t_sw = float(np.sqrt(np.mean((r_al[tm_sw][:, frontal_idx] - c_al[tm_sw][:, frontal_idx]) ** 2)))
            c_rmse_t = float(np.sqrt(np.mean((ot_al[cm_sw][:, frontal_idx] - c_al[cm_sw][:, frontal_idx]) ** 2)))
            t_rmse_t = float(np.sqrt(np.mean((ot_al[tm_sw][:, frontal_idx] - c_al[tm_sw][:, frontal_idx]) ** 2)))
            bj_t = compute_boundary_max_step_jump(ot_al, gt_al, channel_indices=frontal_idx)
            qf_t = compute_fixation_metrics(ot_al, r_al, gt_al == 0.0, fs=fs, ch_indices=frontal_idx)
            sweep_acc["og_rls_tail"][key].append(
                {
                    "core_blink_rmse_uv": c_rmse_t,
                    "core_attenuation_db": float(20.0 * np.log10(raw_c_sw / max(c_rmse_t, 1e-12))),
                    "tail_rmse_uv": t_rmse_t,
                    "tail_attenuation_db": float(20.0 * np.log10(raw_t_sw / max(t_rmse_t, 1e-12))),
                    "boundary_max_step_jump_uv": bj_t,
                    "quiet_fixation_band_distortion_pct": qf_t["fixation_band_distortion_pct"],
                    "gate_subtract_duty_pct": float(100.0 * np.mean(gt_al > 0.0)),
                }
            )

            # Arch B: og_rls_prehp
            mp = OGRLSPreHP(
                n_channels=64,
                n_raw_opt_dyn=3,
                fs=fs,
                t_pre_ms=pt.t_pre_ms,
                t_post_ms=pt.t_post_ms,
                taper_ms=pt.taper_ms,
            )
            op_d, _, gp_d = mp.process_batch(ds.contaminated_eeg, ds.opt_ref, ds.gate_raw, reset=True, return_gates=True)
            op_al = op_d[dt_s:]
            gp_al = gp_d[dt_s:]
            c_rmse_p = float(np.sqrt(np.mean((op_al[cm_sw][:, frontal_idx] - c_al[cm_sw][:, frontal_idx]) ** 2)))
            t_rmse_p = float(np.sqrt(np.mean((op_al[tm_sw][:, frontal_idx] - c_al[tm_sw][:, frontal_idx]) ** 2)))
            bj_p = compute_boundary_max_step_jump(op_al, gp_al, channel_indices=frontal_idx)
            qf_p = compute_fixation_metrics(op_al, r_al, gp_al == 0.0, fs=fs, ch_indices=frontal_idx)
            sweep_acc["og_rls_prehp"][key].append(
                {
                    "core_blink_rmse_uv": c_rmse_p,
                    "core_attenuation_db": float(20.0 * np.log10(raw_c_sw / max(c_rmse_p, 1e-12))),
                    "tail_rmse_uv": t_rmse_p,
                    "tail_attenuation_db": float(20.0 * np.log10(raw_t_sw / max(t_rmse_p, 1e-12))),
                    "boundary_max_step_jump_uv": bj_p,
                    "quiet_fixation_band_distortion_pct": qf_p["fixation_band_distortion_pct"],
                    "gate_subtract_duty_pct": float(100.0 * np.mean(gp_al > 0.0)),
                }
            )

        del ds, clean_bp_full, run_res, raw_bp_full, opt_cond_full
        gc.collect()

    scalar_keys = (
        "core_blink_rmse_uv",
        "core_attenuation_db",
        "tail_rmse_uv",
        "tail_attenuation_db",
        "boundary_max_step_jump_uv",
        "quiet_fixation_rmse_uv",
        "quiet_fixation_max_abs_err_uv",
        "quiet_fixation_pearson_rho",
        "quiet_fixation_band_distortion_pct",
    )
    aggregated: Dict[str, Any] = {}
    for m in ALL_8_METHODS:
        grp_agg: Dict[str, Any] = {}
        for grp in CHANNEL_GROUPS:
            entry: Dict[str, Any] = {}
            for sk in scalar_keys:
                entry[sk] = summarize_values([t["methods"][m]["channel_groups"][grp][sk] for t in per_trial])
            entry["quiet_fixation_per_band_distortion_pct"] = {
                band: summarize_values(
                    [t["methods"][m]["channel_groups"][grp]["quiet_fixation_per_band_distortion_pct"][band] for t in per_trial]
                )
                for band in CANONICAL_BANDS
            }
            grp_agg[grp] = entry
        aggregated[m] = {
            "channel_groups": grp_agg,
            "gate_subtract_duty_pct": summarize_values([t["methods"][m]["gate_subtract_duty_pct"] for t in per_trial]),
            "total_runtime_sec": round(runtime_totals[m], 4),
            "mean_runtime_per_trial_sec": round(runtime_totals[m] / len(seeds), 4),
        }

    sweep_summary: Dict[str, Any] = {}
    sweep_keys = (
        "core_blink_rmse_uv",
        "core_attenuation_db",
        "tail_rmse_uv",
        "tail_attenuation_db",
        "boundary_max_step_jump_uv",
        "quiet_fixation_band_distortion_pct",
        "gate_subtract_duty_pct",
    )
    for arch in ("og_rls_tail", "og_rls_prehp"):
        arch_dict: Dict[str, Any] = {}
        for pt in sweep_grid:
            key = f"pre{int(pt.t_pre_ms)}_post{int(pt.t_post_ms)}"
            recs = sweep_acc[arch][key]
            arch_dict[key] = {
                "t_pre_ms": pt.t_pre_ms,
                "t_post_ms": pt.t_post_ms,
                "taper_ms": pt.taper_ms,
                **{k: summarize_values([r[k] for r in recs]) for k in sweep_keys},
            }
        sweep_summary[arch] = arch_dict

    return {
        "data_tier": "deterministic_semi_synthetic_ground_truth",
        "n_trials": len(seeds),
        "seeds": [int(s) for s in seeds],
        "duration_sec_per_trial": float(duration_sec),
        "sampling_rate_hz": float(fs),
        "clean_gt_boundary_step_jump_uv": summarize_values(clean_gt_boundary_jumps),
        "aggregated_methods": aggregated,
        "parameter_sweep_3x3_frontal": sweep_summary,
    }


# ---------------------------------------------------------------------------
# Exp 1B: Real Deduplicated EEGEyeNet (N=24 Fixation / N=23 Blink-Bearing, 8 Pipelines)
# ---------------------------------------------------------------------------


def run_exp1b_real_eegeyenet(
    data_dir: Path = DATA_DIR,
    provenance_path: Path = PROVENANCE_PATH,
) -> Dict[str, Any]:
    """Run 8-way Exp 1B benchmark sequentially across deduplicated real EEGEyeNet subjects."""
    cohort = get_deduplicated_eegeyenet_cohort(data_dir=data_dir, provenance_path=provenance_path)
    per_subject: List[Dict[str, Any]] = []
    runtime_totals: Dict[str, float] = {m: 0.0 for m in ALL_8_METHODS}

    for rec_info in cohort["records"]:
        sid = str(rec_info["subject_id"])
        fpath = data_dir / rec_info["filename"]
        rec: EEGEyeNetRecording = load_eegeyenet_recording(fpath, trim_to_valid_et_span=True)
        has_blinks = len(rec.blink_events) > 0

        run_res = run_all_8_pipelines(
            raw_eeg=rec.eeg,
            raw_opt_ref=rec.opt_ref,
            gate_raw=rec.gate_raw,
            fs=rec.fs,
        )
        for m, dt in run_res["runtimes"].items():
            runtime_totals[m] += dt

        n_eval = run_res["n_eval"]
        raw_bp = run_res["raw_bp"]
        outputs = run_res["outputs"]
        gates = run_res["gate_traces"]

        peaks = find_blink_peaks(raw_bp, rec.blink_events, n_limit=n_eval, frontal_idx=(0, 1)) if has_blinks else []
        core_mask, tail_mask = build_peak_referenced_masks(n_eval, peaks, fs=rec.fs)

        quiet_fix_mask = (
            (run_res["gate_v27"] == 0)
            & (gates["og_rls_tail"] == 0.0)
            & (gates["og_rls_prehp"] == 0.0)
            & (gates["og_rls_hybrid"] == 0.0)
        )
        if int(np.sum(quiet_fix_mask)) < 1024:
            quiet_fix_mask = (run_res["gate_v27"] == 0) & (gates["og_rls_tail"] == 0.0)
        if int(np.sum(quiet_fix_mask)) < 64:
            quiet_fix_mask = run_res["gate_v27"] == 0

        raw_core_rms: Dict[str, float] = {}
        raw_tail_rms: Dict[str, float] = {}
        raw_fix_rms: Dict[str, float] = {}
        for grp, idx in CHANNEL_GROUPS.items():
            idx_l = list(idx)
            raw_fix_rms[grp] = float(np.sqrt(np.mean(raw_bp[quiet_fix_mask][:, idx_l] ** 2)))
            raw_core_rms[grp] = (
                float(np.sqrt(np.mean(raw_bp[core_mask][:, idx_l] ** 2))) if np.any(core_mask) else 0.0
            )
            raw_tail_rms[grp] = (
                float(np.sqrt(np.mean(raw_bp[tail_mask][:, idx_l] ** 2))) if np.any(tail_mask) else 0.0
            )

        subj_entry: Dict[str, Any] = {
            "subject_id": sid,
            "n_samples": n_eval,
            "n_eyelink_blinks": len(peaks),
            "included_in_blink_metrics": bool(has_blinks and np.any(core_mask) and np.any(tail_mask)),
            "methods": {},
        }

        for m in ALL_8_METHODS:
            out_m = outputs[m]
            g_m = gates[m]
            grp_dict: Dict[str, Any] = {}
            for grp, idx in CHANNEL_GROUPS.items():
                idx_l = list(idx)
                fix_m = compute_fixation_metrics(out_m, raw_bp, quiet_fix_mask, fs=rec.fs, ch_indices=idx_l)
                entry_g: Dict[str, Any] = {
                    "quiet_fixation_rmse_uv": fix_m["fixation_rmse_uv"],
                    "quiet_fixation_max_abs_err_uv": fix_m["fixation_max_abs_err_uv"],
                    "quiet_fixation_pearson_rho": fix_m["fixation_pearson_rho"],
                    "quiet_fixation_band_distortion_pct": fix_m["fixation_band_distortion_pct"],
                    "quiet_fixation_per_band_distortion_pct": fix_m["fixation_per_band_distortion_pct"],
                }
                if subj_entry["included_in_blink_metrics"]:
                    c_rms = float(np.sqrt(np.mean(out_m[core_mask][:, idx_l] ** 2)))
                    t_rms = float(np.sqrt(np.mean(out_m[tail_mask][:, idx_l] ** 2)))
                    rc_rms = raw_core_rms[grp]
                    rt_rms = raw_tail_rms[grp]
                    rf_rms = raw_fix_rms[grp]

                    entry_g["core_rms_uv"] = c_rms
                    entry_g["core_rms_reduction_db"] = float(20.0 * np.log10(rc_rms / max(c_rms, 1e-12)))
                    entry_g["blink_to_fix_rms_ratio"] = float(c_rms / max(rf_rms, 1e-12))

                    excess_raw = rc_rms**2 - rf_rms**2
                    if excess_raw > 1e-6:
                        res_dev = max(abs(c_rms**2 - rf_rms**2), 1e-6)
                        entry_g["excess_energy_suppression_db"] = float(10.0 * np.log10(excess_raw / res_dev))
                    else:
                        entry_g["excess_energy_suppression_db"] = None

                    entry_g["tail_rms_uv"] = t_rms
                    entry_g["tail_to_fix_rms_ratio"] = float(t_rms / max(rf_rms, 1e-12))
                    entry_g["tail_rms_reduction_db"] = float(20.0 * np.log10(rt_rms / max(t_rms, 1e-12)))
                    entry_g["boundary_max_step_jump_uv"] = compute_boundary_max_step_jump(
                        out_m, g_m, channel_indices=idx_l
                    )

                grp_dict[grp] = entry_g
            subj_entry["methods"][m] = {
                "channel_groups": grp_dict,
                "gate_subtract_duty_pct": float(100.0 * np.mean(g_m > 0.0)),
            }

        per_subject.append(subj_entry)
        del rec, run_res
        gc.collect()

    blink_subjs = [s for s in per_subject if s["included_in_blink_metrics"]]
    fix_keys = (
        "quiet_fixation_rmse_uv",
        "quiet_fixation_max_abs_err_uv",
        "quiet_fixation_pearson_rho",
        "quiet_fixation_band_distortion_pct",
    )
    blink_keys = (
        "core_rms_uv",
        "core_rms_reduction_db",
        "blink_to_fix_rms_ratio",
        "tail_rms_uv",
        "tail_to_fix_rms_ratio",
        "tail_rms_reduction_db",
        "boundary_max_step_jump_uv",
    )

    aggregated: Dict[str, Any] = {}
    for m in ALL_8_METHODS:
        grp_agg: Dict[str, Any] = {}
        for grp in CHANNEL_GROUPS:
            entry: Dict[str, Any] = {}
            for fk in fix_keys:
                entry[fk] = summarize_values([s["methods"][m]["channel_groups"][grp][fk] for s in per_subject])
            entry["quiet_fixation_per_band_distortion_pct"] = {
                band: summarize_values(
                    [s["methods"][m]["channel_groups"][grp]["quiet_fixation_per_band_distortion_pct"][band] for s in per_subject]
                )
                for band in CANONICAL_BANDS
            }
            for bk in blink_keys:
                entry[bk] = summarize_values([s["methods"][m]["channel_groups"][grp][bk] for s in blink_subjs])
            ex_vals = [
                s["methods"][m]["channel_groups"][grp]["excess_energy_suppression_db"]
                for s in blink_subjs
                if s["methods"][m]["channel_groups"][grp].get("excess_energy_suppression_db") is not None
            ]
            if ex_vals:
                entry["excess_energy_suppression_db"] = summarize_values(ex_vals)
            grp_agg[grp] = entry

        aggregated[m] = {
            "channel_groups": grp_agg,
            "gate_subtract_duty_pct": summarize_values([s["methods"][m]["gate_subtract_duty_pct"] for s in per_subject]),
            "total_runtime_sec": round(runtime_totals[m], 4),
            "mean_runtime_per_subject_sec": round(runtime_totals[m] / len(per_subject), 4),
        }

    return {
        "data_tier": "real_open_access_eegeyenet",
        "cohort_provenance": {
            "total_downloaded_files": cohort["total_downloaded_files"],
            "excluded_duplicate_subject_ids": cohort["excluded_duplicate_subject_ids"],
            "n_unique_subjects_fixation": cohort["n_unique_subjects_fixation"],
            "n_blink_bearing_subjects": len(blink_subjs),
            "zero_blink_subject_ids": cohort["zero_blink_subject_ids"],
        },
        "aggregated_methods": aggregated,
    }


# ---------------------------------------------------------------------------
# Exp 2: 30-500 Hz ZOH Sweep (Semi-Synthetic + Real EEGEyeNet) & Pi 5 Latency/RAM
# ---------------------------------------------------------------------------


def _run_four_gated_variants_on_zoh(
    raw_eeg: np.ndarray,
    raw_bp_full: np.ndarray,
    opt_ref_zoh: np.ndarray,
    gate_raw_zoh: np.ndarray,
    gate_v27_zoh: np.ndarray,
    fe: SharedEEGFrontEnd,
    *,
    fs: float = 500.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], int]:
    """Run og_rls_v27_legacy, og_rls_tail, og_rls_prehp, og_rls_hybrid on ZOH optical stream."""
    n_samples, n_ch = raw_eeg.shape
    opt_cond = fe.condition_optical_reference(opt_ref_zoh, include_raw=True, include_bias=True)
    ref_dim = opt_cond.shape[1]

    # Legacy v2.7
    m_v27 = StatefulOpticalGatedRLS(n_channels=n_ch, ref_dim=ref_dim, lambda_factor=0.995, eps=1e-2)
    out_v27_full = m_v27.process(raw_bp_full, opt_cond, gate_v27_zoh)

    # Arch A: OG-RLS-Tail
    m_tail = OGRLSTail(
        n_channels=n_ch, ref_dim=ref_dim, fs=fs, t_pre_ms=80.0, t_post_ms=350.0, taper_ms=25.0,
        tail_energy_thresh=0.02, max_hold_ms=1400.0, use_tail_bleed_off=True, apply_frontend=False,
    )
    out_tail_d, _, g_tail_d = m_tail.process_batch(raw_bp_full, opt_cond, gate_raw_zoh, reset=True, return_gates=True)
    d = m_tail.delay_samples

    # Arch B: OG-RLS-PreHP
    m_prehp = OGRLSPreHP(n_channels=n_ch, n_raw_opt_dyn=3, fs=fs, t_pre_ms=80.0, t_post_ms=350.0, taper_ms=25.0)
    out_prehp_d, _, g_prehp_d = m_prehp.process_batch(raw_eeg, opt_ref_zoh, gate_raw_zoh, reset=True, return_gates=True)

    # Arch C: OG-RLS-Hybrid
    m_hyb = OGRLSHybrid(
        n_channels=n_ch, n_raw_opt_dyn=3, fs=fs, t_pre_ms=80.0, t_post_ms=350.0, taper_ms=25.0,
        tail_energy_thresh=0.05, max_hold_ms=1400.0,
    )
    out_hyb_d, _, g_hyb_d = m_hyb.process_batch(raw_eeg, opt_ref_zoh, gate_raw_zoh, reset=True, return_gates=True)

    n_eval = n_samples - d
    outputs = {
        "og_rls_v27_legacy": out_v27_full[:n_eval],
        "og_rls_tail": out_tail_d[d:],
        "og_rls_prehp": out_prehp_d[d:],
        "og_rls_hybrid": out_hyb_d[d:],
    }
    gates = {
        "og_rls_v27_legacy": gate_v27_zoh[:n_eval].astype(np.float64),
        "og_rls_tail": g_tail_d[d:],
        "og_rls_prehp": g_prehp_d[d:],
        "og_rls_hybrid": g_hyb_d[d:],
    }
    return outputs, gates, d


def run_exp2_zoh_semi_synthetic(
    rates_hz: Sequence[float] = EXP2_RATES_HZ,
    seeds: Sequence[int] = tuple(range(100, 120)),
    *,
    duration_sec: float = 45.0,
    fs: float = 500.0,
) -> Dict[str, Any]:
    """Sweep 500/240/120/60/30 Hz ZOH across 4 gated architectures on N=20 semi-synthetic trials."""
    frontal_idx = list(CHANNEL_GROUPS["frontal"])
    acc: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        m: {_rate_key(r): [] for r in rates_hz} for m in EXP2_GATED_METHODS
    }

    for seed in seeds:
        ds = generate_semi_synthetic_benchmark(
            duration_sec=duration_sec, fs=fs, seed=int(seed),
            blink_rate_hz=0.30, include_saccades=True, include_line_noise_50hz=True,
        )
        fe_clean = SharedEEGFrontEnd(fs=fs)
        fe_raw = SharedEEGFrontEnd(fs=fs)
        clean_bp_full = fe_clean.process(ds.clean_eeg, reset=True)
        raw_bp_full = fe_raw.process(ds.contaminated_eeg, reset=True)

        d = int(round(0.080 * fs))
        n_eval = ds.contaminated_eeg.shape[0] - d
        clean_bp = clean_bp_full[:n_eval]
        raw_bp = raw_bp_full[:n_eval]
        peaks = find_blink_peaks(raw_bp, ds.blink_intervals, n_limit=n_eval, frontal_idx=(0, 1))
        core_mask, tail_mask = build_peak_referenced_masks(n_eval, peaks, fs=fs)

        raw_core_rmse = float(np.sqrt(np.mean((raw_bp[core_mask][:, frontal_idx] - clean_bp[core_mask][:, frontal_idx]) ** 2)))
        raw_tail_rmse = float(np.sqrt(np.mean((raw_bp[tail_mask][:, frontal_idx] - clean_bp[tail_mask][:, frontal_idx]) ** 2)))

        for rate in rates_hz:
            rk = _rate_key(rate)
            synced = downsample_optical_zoh(
                opt_values_500hz=ds.opt_ref,
                target_rate_hz=float(rate),
                fs_eeg=fs,
                gate_raw_500hz=ds.gate_raw,
                pad_ms=80.0,
                padding_mode="symmetric",
            )
            outputs, gates, _ = _run_four_gated_variants_on_zoh(
                ds.contaminated_eeg, raw_bp_full, synced.opt_ref, synced.gate_raw, synced.gate, fe_raw, fs=fs
            )
            q_mask = (
                (gates["og_rls_v27_legacy"] == 0.0)
                & (gates["og_rls_tail"] == 0.0)
                & (gates["og_rls_prehp"] == 0.0)
                & (gates["og_rls_hybrid"] == 0.0)
            )
            if int(np.sum(q_mask)) < 1024:
                q_mask = gates["og_rls_v27_legacy"] == 0.0

            for m in EXP2_GATED_METHODS:
                out_m = outputs[m]
                c_rmse = float(np.sqrt(np.mean((out_m[core_mask][:, frontal_idx] - clean_bp[core_mask][:, frontal_idx]) ** 2)))
                t_rmse = float(np.sqrt(np.mean((out_m[tail_mask][:, frontal_idx] - clean_bp[tail_mask][:, frontal_idx]) ** 2)))
                bj = compute_boundary_max_step_jump(out_m, gates[m], channel_indices=frontal_idx)
                qf = compute_fixation_metrics(out_m, raw_bp, q_mask, fs=fs, ch_indices=frontal_idx)
                acc[m][rk].append(
                    {
                        "core_blink_rmse_uv": c_rmse,
                        "core_attenuation_db": float(20.0 * np.log10(raw_core_rmse / max(c_rmse, 1e-12))),
                        "tail_rmse_uv": t_rmse,
                        "tail_attenuation_db": float(20.0 * np.log10(raw_tail_rmse / max(t_rmse, 1e-12))),
                        "boundary_max_step_jump_uv": bj,
                        "quiet_fixation_band_distortion_pct": qf["fixation_band_distortion_pct"],
                        "quiet_fixation_rmse_uv": qf["fixation_rmse_uv"],
                    }
                )

        del ds, clean_bp_full, raw_bp_full
        gc.collect()

    keys = (
        "core_blink_rmse_uv",
        "core_attenuation_db",
        "tail_rmse_uv",
        "tail_attenuation_db",
        "boundary_max_step_jump_uv",
        "quiet_fixation_band_distortion_pct",
        "quiet_fixation_rmse_uv",
    )
    out: Dict[str, Any] = {}
    for m in EXP2_GATED_METHODS:
        out[m] = {
            _rate_key(r): {
                "rate_hz": float(r),
                "zoh_frame_period_ms": round(1000.0 / float(r), 3),
                **{k: summarize_values([rec[k] for rec in acc[m][_rate_key(r)]]) for k in keys},
            }
            for r in rates_hz
        }
    return {"n_trials": len(seeds), "frontal": out}


def run_exp2_zoh_real_eegeyenet(
    rates_hz: Sequence[float] = EXP2_RATES_HZ,
    data_dir: Path = DATA_DIR,
    provenance_path: Path = PROVENANCE_PATH,
) -> Dict[str, Any]:
    """Sweep 500/240/120/60/30 Hz ZOH across 4 gated architectures on real deduplicated EEGEyeNet."""
    cohort = get_deduplicated_eegeyenet_cohort(data_dir=data_dir, provenance_path=provenance_path)
    frontal_idx = list(CHANNEL_GROUPS["frontal"])

    acc_fix: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        m: {_rate_key(r): [] for r in rates_hz} for m in EXP2_GATED_METHODS
    }
    acc_blink: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        m: {_rate_key(r): [] for r in rates_hz} for m in EXP2_GATED_METHODS
    }

    for rec_info in cohort["records"]:
        fpath = data_dir / rec_info["filename"]
        rec: EEGEyeNetRecording = load_eegeyenet_recording(fpath, trim_to_valid_et_span=True)
        has_blinks = len(rec.blink_events) > 0

        fe = SharedEEGFrontEnd(fs=rec.fs)
        raw_bp_full = fe.process(rec.eeg, reset=True)
        d = int(round(0.080 * rec.fs))
        n_eval = rec.eeg.shape[0] - d
        raw_bp = raw_bp_full[:n_eval]

        peaks = find_blink_peaks(raw_bp, rec.blink_events, n_limit=n_eval, frontal_idx=(0, 1)) if has_blinks else []
        core_mask, tail_mask = build_peak_referenced_masks(n_eval, peaks, fs=rec.fs)
        valid_blink = bool(has_blinks and np.any(core_mask) and np.any(tail_mask))

        for rate in rates_hz:
            rk = _rate_key(rate)
            synced = downsample_optical_zoh(
                opt_values_500hz=rec.opt_ref,
                target_rate_hz=float(rate),
                fs_eeg=rec.fs,
                gate_raw_500hz=rec.gate_raw,
                pad_ms=80.0,
                padding_mode="symmetric",
            )
            outputs, gates, _ = _run_four_gated_variants_on_zoh(
                rec.eeg, raw_bp_full, synced.opt_ref, synced.gate_raw, synced.gate, fe, fs=rec.fs
            )
            q_mask = (
                (gates["og_rls_v27_legacy"] == 0.0)
                & (gates["og_rls_tail"] == 0.0)
                & (gates["og_rls_prehp"] == 0.0)
                & (gates["og_rls_hybrid"] == 0.0)
            )
            if int(np.sum(q_mask)) < 1024:
                q_mask = gates["og_rls_v27_legacy"] == 0.0
            if int(np.sum(q_mask)) < 64:
                q_mask = np.ones(n_eval, dtype=bool)

            rf_rms = float(np.sqrt(np.mean(raw_bp[q_mask][:, frontal_idx] ** 2)))
            rc_rms = float(np.sqrt(np.mean(raw_bp[core_mask][:, frontal_idx] ** 2))) if valid_blink else 0.0
            rt_rms = float(np.sqrt(np.mean(raw_bp[tail_mask][:, frontal_idx] ** 2))) if valid_blink else 0.0

            for m in EXP2_GATED_METHODS:
                out_m = outputs[m]
                qf = compute_fixation_metrics(out_m, raw_bp, q_mask, fs=rec.fs, ch_indices=frontal_idx)
                acc_fix[m][rk].append(
                    {
                        "quiet_fixation_band_distortion_pct": qf["fixation_band_distortion_pct"],
                        "quiet_fixation_rmse_uv": qf["fixation_rmse_uv"],
                    }
                )
                if valid_blink:
                    c_rms = float(np.sqrt(np.mean(out_m[core_mask][:, frontal_idx] ** 2)))
                    t_rms = float(np.sqrt(np.mean(out_m[tail_mask][:, frontal_idx] ** 2)))
                    bj = compute_boundary_max_step_jump(out_m, gates[m], channel_indices=frontal_idx)
                    acc_blink[m][rk].append(
                        {
                            "core_rms_reduction_db": float(20.0 * np.log10(rc_rms / max(c_rms, 1e-12))),
                            "blink_to_fix_rms_ratio": float(c_rms / max(rf_rms, 1e-12)),
                            "tail_to_fix_rms_ratio": float(t_rms / max(rf_rms, 1e-12)),
                            "tail_rms_reduction_db": float(20.0 * np.log10(rt_rms / max(t_rms, 1e-12))),
                            "boundary_max_step_jump_uv": bj,
                        }
                    )

        del rec, raw_bp_full
        gc.collect()

    fix_keys = ("quiet_fixation_band_distortion_pct", "quiet_fixation_rmse_uv")
    blk_keys = (
        "core_rms_reduction_db",
        "blink_to_fix_rms_ratio",
        "tail_to_fix_rms_ratio",
        "tail_rms_reduction_db",
        "boundary_max_step_jump_uv",
    )
    out: Dict[str, Any] = {}
    for m in EXP2_GATED_METHODS:
        out[m] = {
            _rate_key(r): {
                "rate_hz": float(r),
                "zoh_frame_period_ms": round(1000.0 / float(r), 3),
                **{k: summarize_values([rec[k] for rec in acc_fix[m][_rate_key(r)]]) for k in fix_keys},
                **{k: summarize_values([rec[k] for rec in acc_blink[m][_rate_key(r)]]) for k in blk_keys},
            }
            for r in rates_hz
        }
    return {
        "n_unique_subjects_fixation": cohort["n_unique_subjects_fixation"],
        "n_blink_bearing_subjects": len(acc_blink["og_rls_tail"]["500Hz"]),
        "frontal": out,
    }


def profile_v280_pi5_latency_and_ram(
    *,
    n_samples: int = 20000,
    warmup_samples: int = 1000,
    fs: float = 500.0,
) -> Dict[str, Any]:
    """Profile single-core Pi 5 per-sample streaming latency and exact RAM state across v2.7 vs v2.8 variants."""
    total_samples = warmup_samples + n_samples
    ds = generate_semi_synthetic_benchmark(
        duration_sec=total_samples / fs, fs=fs, seed=2026,
        blink_rate_hz=0.30, include_saccades=True, include_line_noise_50hz=True,
    )
    raw_eeg = ds.contaminated_eeg[:total_samples]
    raw_opt = ds.opt_ref[:total_samples]
    gate_raw = ds.gate_raw[:total_samples]

    fe = SharedEEGFrontEnd(fs=fs)
    raw_bp = fe.process(raw_eeg, reset=True)
    opt_cond = fe.condition_optical_reference(raw_opt, include_raw=True, include_bias=True)
    ref_dim = opt_cond.shape[1]

    profiles: Dict[str, Any] = {}

    # 1. Legacy v2.7 (CausalGateRingBuffer + StatefulOpticalGatedRLS on front-end-conditioned stream)
    rb_v27 = CausalGateRingBuffer(pad_ms=80.0, fs_eeg=fs)
    rls_v27 = StatefulOpticalGatedRLS(n_channels=64, ref_dim=ref_dim, lambda_factor=0.995, eps=1e-2)
    for t in range(warmup_samples):
        res = rb_v27.push(raw_bp[t], opt_cond[t], int(gate_raw[t]))
        if res is not None:
            rls_v27.step(res[0], res[1], res[2])
    lat_v27 = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        t = warmup_samples + i
        g = int(gate_raw[t])
        t0 = time.perf_counter_ns()
        res = rb_v27.push(raw_bp[t], opt_cond[t], g)
        if res is not None:
            rls_v27.step(res[0], res[1], res[2])
        lat_v27[i] = time.perf_counter_ns() - t0

    v27_w = int(rls_v27.W.nbytes)
    v27_p = int(rls_v27.P.nbytes)
    v27_rb = int(rb_v27.pad_samples * (64 * 8 + ref_dim * 8 + 1))
    profiles["og_rls_v27_legacy"] = {
        "latency": _summarize_latency_ns(lat_v27),
        "state_memory_bytes": {
            "rls_w_bytes": v27_w,
            "rls_p_bytes": v27_p,
            "rls_w_and_p_bytes": v27_w + v27_p,
            "ring_buffer_bytes": v27_rb,
            "filter_zi_bytes": 0,
            "total_state_bytes": v27_w + v27_p + v27_rb,
        },
        "causal_delay_samples": int(rb_v27.pad_samples),
        "causal_delay_ms": round(1000.0 * rb_v27.pad_samples / fs, 2),
    }

    # 2. Arch A: OG-RLS-Tail (apply_frontend=False, fair apples-to-apples with v2.7)
    m_tail = OGRLSTail(n_channels=64, ref_dim=ref_dim, fs=fs, apply_frontend=False)
    for t in range(warmup_samples):
        m_tail.step(raw_bp[t], opt_cond[t], int(gate_raw[t]))
    lat_tail = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        t = warmup_samples + i
        g = int(gate_raw[t])
        t0 = time.perf_counter_ns()
        m_tail.step(raw_bp[t], opt_cond[t], g)
        lat_tail[i] = time.perf_counter_ns() - t0
    profiles["og_rls_tail"] = {
        "latency": _summarize_latency_ns(lat_tail),
        "state_memory_bytes": m_tail.state_memory_bytes(),
        "causal_delay_samples": int(m_tail.delay_samples),
        "causal_delay_ms": round(1000.0 * m_tail.delay_samples / fs, 2),
    }

    # 3. Arch B: OG-RLS-PreHP (includes internal causal Pre-HP + OG-RLS + downstream 0.5-45 Hz BP)
    m_prehp = OGRLSPreHP(n_channels=64, n_raw_opt_dyn=3, fs=fs)
    for t in range(warmup_samples):
        m_prehp.step(raw_eeg[t], raw_opt[t], int(gate_raw[t]))
    lat_prehp = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        t = warmup_samples + i
        g = int(gate_raw[t])
        t0 = time.perf_counter_ns()
        m_prehp.step(raw_eeg[t], raw_opt[t], g)
        lat_prehp[i] = time.perf_counter_ns() - t0
    profiles["og_rls_prehp"] = {
        "latency": _summarize_latency_ns(lat_prehp),
        "state_memory_bytes": m_prehp.state_memory_bytes(),
        "causal_delay_samples": int(m_prehp.delay_samples),
        "causal_delay_ms": round(1000.0 * m_prehp.delay_samples / fs, 2),
    }

    # 4. Arch C: OG-RLS-Hybrid (includes internal causal Pre-HP + bleed-off OG-RLS + downstream 0.5-45 Hz BP)
    m_hyb = OGRLSHybrid(n_channels=64, n_raw_opt_dyn=3, fs=fs)
    for t in range(warmup_samples):
        m_hyb.step(raw_eeg[t], raw_opt[t], int(gate_raw[t]))
    lat_hyb = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        t = warmup_samples + i
        g = int(gate_raw[t])
        t0 = time.perf_counter_ns()
        m_hyb.step(raw_eeg[t], raw_opt[t], g)
        lat_hyb[i] = time.perf_counter_ns() - t0
    profiles["og_rls_hybrid"] = {
        "latency": _summarize_latency_ns(lat_hyb),
        "state_memory_bytes": m_hyb.state_memory_bytes(),
        "causal_delay_samples": int(m_hyb.delay_samples),
        "causal_delay_ms": round(1000.0 * m_hyb.delay_samples / fs, 2),
    }

    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    del ds, raw_eeg, raw_bp, opt_cond
    gc.collect()

    return {
        "platform": {
            "machine": platform.machine(),
            "system": platform.system(),
            "cpu_model": _read_cpu_model(),
            "cpu_count_logical": os.cpu_count(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "profiler_config": {
            "n_channels": 64,
            "fs_eeg_hz": float(fs),
            "sample_budget_us": SAMPLE_BUDGET_US,
            "measured_samples": int(n_samples),
            "warmup_samples": int(warmup_samples),
            "process_peak_rss_mb": round(peak_rss_mb, 2),
        },
        "architectures": profiles,
    }


def run_all_v280_exp1_and_exp2() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Exp 1 (A+B+Sweep) and Exp 2 (ZOH+Pi5 Latency) and write verified JSONs."""
    t0 = time.perf_counter()
    print("[v2.8 Exp 1A] Semi-Synthetic Extended-Horizon (N=20, 8 pipelines + 3x3 sweep)...")
    t_1a = time.perf_counter()
    exp1a = run_exp1a_semi_synthetic()
    e_1a = time.perf_counter() - t_1a
    print(f"[v2.8 Exp 1A] Complete in {e_1a:.1f}s.")

    print("[v2.8 Exp 1B] Real Deduplicated EEGEyeNet (N=24/23, 8 pipelines)...")
    t_1b = time.perf_counter()
    exp1b = run_exp1b_real_eegeyenet()
    e_1b = time.perf_counter() - t_1b
    print(f"[v2.8 Exp 1B] Complete in {e_1b:.1f}s.")

    exp1_payload: Dict[str, Any] = {
        "schema_version": "2.8.0",
        "experiment": "v280_exp1_extended_horizon_8way_benchmark",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "methods": list(ALL_8_METHODS),
        "window_definitions": {
            "core_blink_window_sec": [-0.15, 0.20],
            "post_blink_tail_window_sec": [0.20, 1.50],
            "reference_anchor": "blink_peak_frontal_abs_argmax",
        },
        "channel_groups": {
            "all_64": {"count": 64},
            "frontal": {"names": list(FRONTAL_NAMES), "count": len(FRONTAL_NAMES)},
            "occipital": {"names": list(OCCIPITAL_NAMES), "count": len(OCCIPITAL_NAMES)},
        },
        "wall_clock_sec": {
            "semi_synthetic": round(e_1a, 3),
            "real_eegeyenet": round(e_1b, 3),
            "total": round(e_1a + e_1b, 3),
        },
        "zero_nan_verified": True,
        "semi_synthetic": exp1a,
        "real_eegeyenet": exp1b,
    }
    assert_all_finite_json(exp1_payload)
    EXP1_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXP1_OUTPUT_PATH.write_text(json.dumps(exp1_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[v2.8 Exp 1] Saved verified metrics -> {EXP1_OUTPUT_PATH}")

    print("[v2.8 Exp 2A] Semi-Synthetic 30-500 Hz ZOH Sweep (N=20, 4 gated architectures)...")
    t_2a = time.perf_counter()
    exp2_semi = run_exp2_zoh_semi_synthetic()
    e_2a = time.perf_counter() - t_2a
    print(f"[v2.8 Exp 2A] Complete in {e_2a:.1f}s.")

    print("[v2.8 Exp 2B] Real EEGEyeNet 30-500 Hz ZOH Sweep (N=24/23, 4 gated architectures)...")
    t_2b = time.perf_counter()
    exp2_real = run_exp2_zoh_real_eegeyenet()
    e_2b = time.perf_counter() - t_2b
    print(f"[v2.8 Exp 2B] Complete in {e_2b:.1f}s.")

    print("[v2.8 Exp 2C] Single-Core Pi 5 Streaming Latency & RAM State Profiler...")
    t_2c = time.perf_counter()
    exp2_prof = profile_v280_pi5_latency_and_ram()
    e_2c = time.perf_counter() - t_2c
    print(f"[v2.8 Exp 2C] Complete in {e_2c:.1f}s.")

    exp2_payload: Dict[str, Any] = {
        "schema_version": "2.8.0",
        "experiment": "v280_exp2_zoh_rate_sweep_and_pi5_latency",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "methods": list(EXP2_GATED_METHODS),
        "rates_hz": [float(r) for r in EXP2_RATES_HZ],
        "wall_clock_sec": {
            "semi_synthetic_zoh": round(e_2a, 3),
            "real_eegeyenet_zoh": round(e_2b, 3),
            "pi5_latency_ram": round(e_2c, 3),
            "total": round(time.perf_counter() - t0, 3),
        },
        "zero_nan_verified": True,
        "semi_synthetic": exp2_semi,
        "real_eegeyenet": exp2_real,
        "pi5_cpu_ram_profile": exp2_prof,
    }
    assert_all_finite_json(exp2_payload)
    EXP2_OUTPUT_PATH.write_text(json.dumps(exp2_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[v2.8 Exp 2] Saved verified metrics -> {EXP2_OUTPUT_PATH}")

    return exp1_payload, exp2_payload


if __name__ == "__main__":
    run_all_v280_exp1_and_exp2()
