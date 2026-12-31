"""Milestone v3.0.0 — Core 4-Pipeline Focus, Session-Wide Time-Weighted UBM,
Pi 5 Compute Efficiency, and Strictly Causal Optical vs. EOG Threshold Gate Benchmark.

Evaluates ONLY the 4 Core Pipelines:
  1. ``raw_bp``             : Unfiltered (Raw + 50 Hz Notch & 0.5-45 Hz Bandpass)
  2. ``always_on_rls``      : Always-On RLS (continuous optical adaptive filter, 100% duty cycle)
  3. ``online_fastica``     : Online Sliding-Window FastICA (4 s window, 2 s step, 100% continuous BSS)
  4. ``event_gated_og_rls`` : Proposed Event-Gated OG-RLS (validated ``OGRLSTail`` engine:
                              causal 80 ms FIFO + asymmetric union hold + decoupled anti-windup
                              + 25 ms raised-cosine tail-bleed-off)

Plus a direct head-to-head gating ablation:
  - **Optical Gate (80 ms causal FIFO)**: ``event_gated_og_rls`` (purely optical trigger, 80.0 ms delay)
  - **EOG Threshold Gate (0 ms electrical trigger)**: ``eog_threshold_og_rls``
    (``CausalEOGThresholdGate`` operating causally on peri-ocular Fp1/Fp2 0.5-8 Hz envelope
    with causal MAD-normalized adaptive threshold, 0.0 ms algorithmic lookahead delay, driving
    the exact same decoupled OG-RLS subtraction engine & 7-D optical reference)

Outputs verified deterministic JSONs (``zero_nan_verified: true``, ``is_real_ubm: true``):
  - ``results/v300_core4_metrics.json``
  - ``results/v300_optical_vs_eog_gate.json``
"""

from __future__ import annotations

from collections import deque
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
from scipy.signal import butter
import torch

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
from research.exp3_ubm_fidelity import (
    MODEL_DIR,
    UBM_PATCH_SAMPLES_500HZ,
    _get_peak_rss_mb,
    cosine_similarity_rows,
    extract_ubm_patches_200hz,
    fit_reference_robust_scaler,
    get_montage_64_mni305_meters,
    load_ubm_or_fallback,
)
from research.multimodal_sync import pad_blink_gate
from research.optical_gated_rls import (
    AlwaysOnRLSBaseline,
    OnlineSlidingWindowFastICA,
    RawControlBaseline,
    SharedEEGFrontEnd,
    StatefulOpticalGatedRLS,
)
from research.semi_synthetic_benchmark import generate_semi_synthetic_benchmark
from research.v280_architectures import (
    CausalAsymmetricUnionGate,
    OGRLSTail,
    _CausalSOSFilter,
    _DecoupledRLSCore,
    _default_tail_indices,
    compute_boundary_max_step_jump,
)
from research.v280_exp1_exp2_benchmark import (
    build_peak_referenced_masks,
    find_blink_peaks,
)
from research.v280_exp3_ubm_triregion import (
    _encode_with_exact_dedup,
    select_triregion_patch_starts,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE4_OUTPUT_PATH = REPO_ROOT / "results" / "v300_core4_metrics.json"
GATE_OUTPUT_PATH = REPO_ROOT / "results" / "v300_optical_vs_eog_gate.json"

CORE4_METHODS: Tuple[str, ...] = (
    "raw_bp",
    "always_on_rls",
    "online_fastica",
    "event_gated_og_rls",
)

ALL_V300_METHODS: Tuple[str, ...] = CORE4_METHODS + ("eog_threshold_og_rls",)


# ---------------------------------------------------------------------------
# Strictly Causal 0-ms Electrical EOG Threshold Gate + Decoupled OG-RLS
# ---------------------------------------------------------------------------


class CausalEOGThresholdGate:
    """Strictly causal (0 ms lookahead) electrical blink detector on peri-ocular Fp1/Fp2 EEG.

    Signal chain (every step depends exclusively on samples ``0..t``):
      1. Average peri-ocular frontal channels ``v(t) = mean(eeg[t, frontal_eog_indices])`` (Fp1, Fp2).
      2. Causal 2nd-order Butterworth blink-band filter ``[0.5, 8.0] Hz``.
      3. Causal 1-pole exponential rectifier envelope ``e(t)`` (``tau = 20 ms``).
      4. Causal robust MAD-normalized adaptive threshold computed over a trailing
         background ring buffer (``bg_window_sec = 5.0 s``, subsampled every 5 samples,
         updated only when detector is not latched in an active blink so blinks do not
         bias the baseline scale) with hysteresis (``k_on = 4.5``, ``k_off = 2.5``) and
         physiological floor ``min_sigma_uv = 6.0 uV``.
      5. Feeds binary ``gate_raw_eog(t)`` into ``CausalAsymmetricUnionGate`` with
         ``t_pre_ms = 0.0`` (``L_pre = 0``, 0.0 ms delay), ``t_core_post_ms = 80.0 ms``,
         ``t_post_ms = 350.0 ms``, ``taper_ms = 25.0 ms``, and tail bleed-off.
    """

    def __init__(
        self,
        *,
        fs: float = 500.0,
        frontal_eog_indices: Sequence[int] = (0, 1),
        bp_lowcut: float = 0.5,
        bp_highcut: float = 8.0,
        bp_order: int = 2,
        env_tau_ms: float = 20.0,
        bg_window_sec: float = 5.0,
        bg_subsample: int = 5,
        stats_refresh_interval: int = 25,
        k_on: float = 4.5,
        k_off: float = 2.5,
        min_sigma_uv: float = 6.0,
        min_abs_uv: float = 22.0,
        t_core_post_ms: float = 80.0,
        t_post_ms: float = 350.0,
        taper_ms: float = 25.0,
        tail_energy_thresh: float = 0.02,
        max_hold_ms: float = 1400.0,
        use_tail_bleed_off: bool = True,
    ) -> None:
        if fs <= 0.0:
            raise ValueError(f"fs must be positive, got {fs}")
        self.fs = float(fs)
        self.frontal_eog_indices: Tuple[int, ...] = tuple(int(i) for i in frontal_eog_indices)
        self.k_on = float(k_on)
        self.k_off = float(k_off)
        self.min_sigma_uv = float(min_sigma_uv)
        self.min_abs_uv = float(min_abs_uv)
        self.bg_subsample = max(1, int(bg_subsample))
        self.stats_refresh_interval = max(1, int(stats_refresh_interval))
        self._bg_maxlen = max(32, int(round((bg_window_sec * self.fs) / self.bg_subsample)))
        self._env_alpha = float(1.0 - np.exp(-1.0 / max((env_tau_ms / 1000.0) * self.fs, 1.0)))

        sos_eog = butter(
            int(bp_order),
            [float(bp_lowcut), float(bp_highcut)],
            btype="bandpass",
            fs=self.fs,
            output="sos",
        )
        self._eog_filter = _CausalSOSFilter(sos_eog)

        # Zero-delay (t_pre_ms=0.0 -> delay_samples == 0) asymmetric union gate
        self.union_gate = CausalAsymmetricUnionGate(
            fs=self.fs,
            t_pre_ms=0.0,
            t_core_post_ms=t_core_post_ms,
            t_post_ms=t_post_ms,
            taper_ms=taper_ms,
            tail_energy_thresh=tail_energy_thresh,
            max_hold_ms=max_hold_ms,
            use_tail_bleed_off=use_tail_bleed_off,
        )

        self._env: float = 0.0
        self._latched: bool = False
        self._step_idx: int = 0
        self._bg_buf: deque[float] = deque(maxlen=self._bg_maxlen)
        self._cached_med: float = 5.0
        self._cached_sigma: float = self.min_sigma_uv

    @property
    def delay_samples(self) -> int:
        return 0

    def reset(self) -> None:
        self._eog_filter.reset()
        self.union_gate.reset()
        self._env = 0.0
        self._latched = False
        self._step_idx = 0
        self._bg_buf.clear()
        self._cached_med = 5.0
        self._cached_sigma = self.min_sigma_uv

    def _refresh_stats(self) -> None:
        if len(self._bg_buf) < 16:
            return
        arr = np.fromiter(self._bg_buf, dtype=np.float64, count=len(self._bg_buf))
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        self._cached_med = med
        self._cached_sigma = max(1.4826 * mad, self.min_sigma_uv)

    def detect_raw_step(self, eeg_sample: np.ndarray) -> int:
        """Strictly causal single-sample electrical blink detection (returns 0 or 1)."""
        v_raw = float(np.mean(eeg_sample[list(self.frontal_eog_indices)]))
        v_bp = float(self._eog_filter.step(np.array([v_raw], dtype=np.float64))[0])
        amp = abs(v_bp)
        self._env = (1.0 - self._env_alpha) * self._env + self._env_alpha * amp

        # Update background statistics strictly from past/current non-latched samples
        if (not self._latched) and (self._step_idx % self.bg_subsample == 0):
            self._bg_buf.append(self._env)
        if self._step_idx % self.stats_refresh_interval == 0:
            self._refresh_stats()
        self._step_idx += 1

        on_thresh = max(self._cached_med + self.k_on * self._cached_sigma, self.min_abs_uv)
        off_thresh = max(self._cached_med + self.k_off * self._cached_sigma, 0.55 * self.min_abs_uv)

        if not self._latched:
            if self._env >= on_thresh:
                self._latched = True
        else:
            if self._env <= off_thresh:
                self._latched = False

        return 1 if self._latched else 0

    def step(
        self,
        eeg_sample: np.ndarray,
        opt_ref: np.ndarray,
        tail_norm: float = 0.0,
    ) -> Tuple[int, int, float]:
        """Return ``(gate_raw_eog, gate_update, gate_subtract)`` causally at sample ``t``."""
        g_raw = self.detect_raw_step(eeg_sample)
        out = self.union_gate.push(eeg_sample, opt_ref, g_raw, tail_norm=tail_norm)
        assert out is not None  # L_pre == 0 -> immediate zero-delay emission
        return g_raw, out.gate_update, out.gate_subtract


class EOGThresholdGatedOGRLS:
    """Strictly causal 0-ms EOG-threshold-gated OG-RLS engine.

    Uses ``CausalEOGThresholdGate`` (peri-ocular Fp1/Fp2 0.5-8 Hz envelope trigger,
    0.0 ms algorithmic lookahead) to drive the EXACT same ``_DecoupledRLSCore``
    and 7-D optical reference ``opt_cond`` as ``OGRLSTail`` (Optical Gate).
    """

    def __init__(
        self,
        n_channels: int = 64,
        ref_dim: int = 7,
        fs: float = 500.0,
        lambda_factor: float = 0.995,
        eps: float = 1e-2,
        frontal_eog_indices: Sequence[int] = (0, 1),
        t_core_post_ms: float = 80.0,
        t_post_ms: float = 350.0,
        taper_ms: float = 25.0,
        tail_energy_thresh: float = 0.02,
        max_hold_ms: float = 1400.0,
        tail_indices: Optional[Sequence[int]] = None,
    ) -> None:
        self.n_channels = int(n_channels)
        self.ref_dim = int(ref_dim)
        self.fs = float(fs)
        self.eog_gate = CausalEOGThresholdGate(
            fs=self.fs,
            frontal_eog_indices=frontal_eog_indices,
            t_core_post_ms=t_core_post_ms,
            t_post_ms=t_post_ms,
            taper_ms=taper_ms,
            tail_energy_thresh=tail_energy_thresh,
            max_hold_ms=max_hold_ms,
            use_tail_bleed_off=True,
        )
        self.rls = _DecoupledRLSCore(
            n_channels=self.n_channels,
            ref_dim=self.ref_dim,
            lambda_factor=lambda_factor,
            eps=eps,
        )
        if tail_indices is not None:
            self.tail_indices: Tuple[int, ...] = tuple(int(i) for i in tail_indices)
        else:
            self.tail_indices = _default_tail_indices(self.ref_dim, mode="blink_filtered")

        self._tail_mask = np.zeros(self.ref_dim, dtype=bool)
        if self.tail_indices:
            self._tail_mask[list(self.tail_indices)] = True
        else:
            self._tail_mask[:] = True
        self._core_taper_idx: int = self.eog_gate.union_gate.L_taper

    @property
    def delay_samples(self) -> int:
        return 0

    def reset(self) -> None:
        self.eog_gate.reset()
        self.rls.reset()
        self._core_taper_idx = self.eog_gate.union_gate.L_taper

    def _compute_core_subtract(self, gate_update: int, gate_subtract: float) -> float:
        if gate_subtract <= 0.0:
            self._core_taper_idx = self.eog_gate.union_gate.L_taper
            return 0.0
        if gate_update == 1:
            self._core_taper_idx = 0
            return gate_subtract
        if self._core_taper_idx < self.eog_gate.union_gate.L_taper:
            w = float(self.eog_gate.union_gate._taper_weights[self._core_taper_idx])
            self._core_taper_idx += 1
            return min(gate_subtract, w)
        return 0.0

    def step(self, eeg_sample: np.ndarray, opt_ref: np.ndarray) -> np.ndarray:
        """Process one causal sample with 0 ms algorithmic delay."""
        x = np.asarray(eeg_sample, dtype=np.float64)
        r = np.asarray(opt_ref, dtype=np.float64)
        tail_norm = float(np.linalg.norm(r[list(self.tail_indices)])) if self.tail_indices else 0.0
        _, g_upd, g_sub = self.eog_gate.step(x, r, tail_norm=tail_norm)
        core_sub = self._compute_core_subtract(g_upd, g_sub)
        return self.rls.step(
            x,
            r,
            g_upd,
            g_sub,
            core_subtract=core_sub,
            tail_mask=self._tail_mask,
        )

    def process_batch(
        self,
        eeg_bp: np.ndarray,
        opt_cond: np.ndarray,
        *,
        reset: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Strictly causal batch processing returning ``(out, gate_raw_eog, gate_upd, gate_sub)``."""
        if reset:
            self.reset()
        x = np.asarray(eeg_bp, dtype=np.float64)
        r = np.asarray(opt_cond, dtype=np.float64)
        n_samples = x.shape[0]
        tail_norms = (
            np.linalg.norm(r[:, list(self.tail_indices)], axis=1)
            if self.tail_indices
            else np.zeros(n_samples, dtype=np.float64)
        )
        out = np.empty((n_samples, self.n_channels), dtype=np.float64)
        g_raw_tr = np.zeros(n_samples, dtype=np.int8)
        g_upd_tr = np.zeros(n_samples, dtype=np.int8)
        g_sub_tr = np.zeros(n_samples, dtype=np.float64)

        for t in range(n_samples):
            g_raw, g_upd, g_sub = self.eog_gate.step(x[t], r[t], tail_norm=float(tail_norms[t]))
            g_raw_tr[t] = g_raw
            g_upd_tr[t] = g_upd
            g_sub_tr[t] = g_sub
            core_sub = self._compute_core_subtract(g_upd, g_sub)
            out[t] = self.rls.step(
                x[t],
                r[t],
                g_upd,
                g_sub,
                core_subtract=core_sub,
                tail_mask=self._tail_mask,
            )
        return out, g_raw_tr, g_upd_tr, g_sub_tr


# ---------------------------------------------------------------------------
# Event-Level Blink Detection Recall / Precision / F1 Helper
# ---------------------------------------------------------------------------


def _extract_binary_intervals(mask: np.ndarray) -> List[Tuple[int, int]]:
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if m.size == 0:
        return []
    padded = np.concatenate([[False], m, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def compute_blink_detection_metrics(
    detected_mask: np.ndarray,
    true_blink_peaks: Sequence[int],
    true_quiet_mask: np.ndarray,
    *,
    fs: float = 500.0,
    match_tol_sec: float = 0.25,
) -> Dict[str, float]:
    """Compute event-level Blink Recall, Precision, F1, and Quiet False-Positive Rate (%)."""
    det = np.asarray(detected_mask, dtype=bool).reshape(-1)
    q_mask = np.asarray(true_quiet_mask, dtype=bool).reshape(-1)
    n = det.size
    tol = int(round(match_tol_sec * fs))

    # Quiet FP rate (% of true quiet samples falsely gated)
    n_q = int(np.sum(q_mask))
    quiet_fp_pct = float(100.0 * np.sum(det & q_mask) / max(n_q, 1))

    # Event-level matching
    det_intervals = _extract_binary_intervals(det)
    n_true = len(true_blink_peaks)
    if n_true == 0:
        return {
            "quiet_fp_rate_pct": quiet_fp_pct,
            "blink_recall": 1.0,
            "blink_precision": 1.0 if len(det_intervals) == 0 else 0.0,
            "blink_f1": 1.0 if len(det_intervals) == 0 else 0.0,
            "n_true_blinks": 0.0,
            "n_detected_events": float(len(det_intervals)),
        }

    tp_true = 0
    matched_det_indices = set()
    for pk in true_blink_peaks:
        lo = max(0, int(pk) - tol)
        hi = min(n, int(pk) + tol)
        hit = False
        for j, (ds, de) in enumerate(det_intervals):
            if ds < hi and de > lo:
                hit = True
                matched_det_indices.add(j)
        if hit:
            tp_true += 1

    recall = float(tp_true / n_true)
    precision = float(len(matched_det_indices) / len(det_intervals)) if len(det_intervals) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return {
        "quiet_fp_rate_pct": quiet_fp_pct,
        "blink_recall": recall,
        "blink_precision": precision,
        "blink_f1": f1,
        "n_true_blinks": float(n_true),
        "n_detected_events": float(len(det_intervals)),
    }


# ---------------------------------------------------------------------------
# Unified Core-4 + EOG-Gate Runner (Aligned to Common Strictly Causal Horizon)
# ---------------------------------------------------------------------------


def run_v300_pipelines(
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
    fastica_window_sec: float = 4.0,
    fastica_step_sec: float = 2.0,
    fastica_n_components: int = 16,
    fastica_random_state: int = 42,
) -> Dict[str, Any]:
    """Execute Core 4 pipelines + EOG Threshold Gate aligned to ``[0, T - delay)``."""
    n_samples, n_ch = raw_eeg.shape

    fe = SharedEEGFrontEnd(fs=fs)
    raw_bp = fe.process(raw_eeg, reset=True)
    opt_cond = fe.condition_optical_reference(raw_opt_ref, include_raw=True, include_bias=True)
    gate_v27, _ = pad_blink_gate(gate_raw, pad_ms=t_pre_ms, fs_eeg=fs, mode="symmetric")
    ref_dim = opt_cond.shape[1]

    # 1. Raw + BP
    out_raw_full = RawControlBaseline().process(raw_bp)

    # 2. Always-On RLS (100% duty cycle)
    ao = AlwaysOnRLSBaseline(n_channels=n_ch, ref_dim=ref_dim, lambda_factor=rls_lambda, eps=rls_eps)
    out_ao_full = ao.process(raw_bp, opt_cond)

    # 3. Online Sliding-Window FastICA (4 s window, 2 s step, 100% continuous BSS)
    ica = OnlineSlidingWindowFastICA(
        fs=fs,
        window_sec=fastica_window_sec,
        step_sec=fastica_step_sec,
        n_components=fastica_n_components,
        random_state=fastica_random_state,
    )
    out_ica_full = ica.process(raw_bp, gate_v27)

    # 4. Proposed Event-Gated OG-RLS (Optical Gate, 80 ms causal FIFO)
    m_og = OGRLSTail(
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
    out_og_d, g_upd_og_d, g_sub_og_d = m_og.process_batch(
        raw_bp, opt_cond, gate_raw, reset=True, return_gates=True
    )
    d = m_og.delay_samples
    n_eval = n_samples - d

    # 5. EOG Threshold Gate OG-RLS (0 ms electrical trigger)
    m_eog = EOGThresholdGatedOGRLS(
        n_channels=n_ch,
        ref_dim=ref_dim,
        fs=fs,
        lambda_factor=rls_lambda,
        eps=rls_eps,
        frontal_eog_indices=(0, 1),
        t_core_post_ms=80.0,
        t_post_ms=t_post_ms,
        taper_ms=taper_ms,
        tail_energy_thresh=0.02,
        max_hold_ms=1400.0,
    )
    out_eog_full, g_raw_eog_full, g_upd_eog_full, g_sub_eog_full = m_eog.process_batch(
        raw_bp, opt_cond, reset=True
    )

    outputs = {
        "raw_bp": out_raw_full[:n_eval],
        "always_on_rls": out_ao_full[:n_eval],
        "online_fastica": out_ica_full[:n_eval],
        "event_gated_og_rls": out_og_d[d:],
        "eog_threshold_og_rls": out_eog_full[:n_eval],
    }

    gate_sub_traces = {
        "raw_bp": np.zeros(n_eval, dtype=np.float64),
        "always_on_rls": np.ones(n_eval, dtype=np.float64),
        "online_fastica": np.ones(n_eval, dtype=np.float64),
        "event_gated_og_rls": g_sub_og_d[d:],
        "eog_threshold_og_rls": g_sub_eog_full[:n_eval],
    }
    gate_upd_traces = {
        "event_gated_og_rls": g_upd_og_d[d:],
        "eog_threshold_og_rls": g_upd_eog_full[:n_eval],
    }

    for m, arr in outputs.items():
        if arr.shape != (n_eval, n_ch) or not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite or invalid shape for {m}: {arr.shape}")

    return {
        "outputs": outputs,
        "gate_sub_traces": gate_sub_traces,
        "gate_upd_traces": gate_upd_traces,
        "gate_raw_opt": gate_raw[:n_eval],
        "gate_raw_eog": g_raw_eog_full[:n_eval],
        "raw_bp": raw_bp[:n_eval],
        "delay_samples": d,
        "n_eval": n_eval,
    }


# ---------------------------------------------------------------------------
# Single-Core Pi 5 Compute Efficiency Profiler (All Core 4 + EOG Gate)
# ---------------------------------------------------------------------------


def profile_pi5_core4_and_eog_gate(
    *,
    n_samples: int = 20000,
    warmup_samples: int = 1000,
    fs: float = 500.0,
) -> Dict[str, Any]:
    """Profile real single-core Pi 5 CPU time (us/sample) for Core 4 + EOG Gate."""
    total_samples = warmup_samples + n_samples
    ds = generate_semi_synthetic_benchmark(
        duration_sec=total_samples / fs,
        fs=fs,
        seed=2026,
        blink_rate_hz=0.30,
        include_saccades=True,
        include_line_noise_50hz=True,
    )
    raw_eeg = ds.contaminated_eeg[:total_samples]
    raw_opt = ds.opt_ref[:total_samples]
    gate_raw = ds.gate_raw[:total_samples]

    fe = SharedEEGFrontEnd(fs=fs)
    raw_bp = fe.process(raw_eeg, reset=True)
    opt_cond = fe.condition_optical_reference(raw_opt, include_raw=True, include_bias=True)
    ref_dim = opt_cond.shape[1]

    profiles: Dict[str, Any] = {}

    # 1. raw_bp: artifact-stage passthrough (copy)
    lat_raw = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        t = warmup_samples + i
        t0 = time.perf_counter_ns()
        _ = raw_bp[t].copy()
        lat_raw[i] = time.perf_counter_ns() - t0
    profiles["raw_bp"] = {
        "latency": _summarize_latency_ns(lat_raw),
        "algorithmic_delay_ms": 0.0,
        "active_filter_duty_cycle_profile_pct": 0.0,
        "notes": "Post-BP passthrough (no adaptive/BSS artifact removal stage).",
    }

    # 2. always_on_rls: continuous 100% sample-by-sample RLS
    ao = StatefulOpticalGatedRLS(n_channels=64, ref_dim=ref_dim, lambda_factor=0.995, eps=1e-2)
    for t in range(warmup_samples):
        ao.step(raw_bp[t], opt_cond[t], 1)
    lat_ao = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        t = warmup_samples + i
        t0 = time.perf_counter_ns()
        ao.step(raw_bp[t], opt_cond[t], 1)
        lat_ao[i] = time.perf_counter_ns() - t0
    profiles["always_on_rls"] = {
        "latency": _summarize_latency_ns(lat_ao),
        "algorithmic_delay_ms": 0.0,
        "active_filter_duty_cycle_profile_pct": 100.0,
        "notes": "Continuous per-sample 7-D optical RLS update + subtraction (100% duty cycle).",
    }

    # 3. online_fastica: amortized per-sample CPU cost over 4 s window / 2 s step
    ica = OnlineSlidingWindowFastICA(
        fs=fs, window_sec=4.0, step_sec=2.0, n_components=16, random_state=42
    )
    gate_v27, _ = pad_blink_gate(gate_raw, pad_ms=80.0, fs_eeg=fs, mode="symmetric")
    win_samp = int(round(4.0 * fs))   # 2000 samples
    step_samp = int(round(2.0 * fs))  # 1000 samples
    seg_bp = raw_bp[warmup_samples : warmup_samples + n_samples]
    seg_g = gate_v27[warmup_samples : warmup_samples + n_samples]

    # Warmup one window
    _ = ica._clean_window(seg_bp[:win_samp], seg_g[:win_samp])

    win_ns_list: List[int] = []
    amortized_ns_per_sample: List[float] = []
    for start in range(0, n_samples - win_samp + 1, step_samp):
        end = start + win_samp
        t0 = time.perf_counter_ns()
        _ = ica._clean_window(seg_bp[start:end], seg_g[start:end])
        dt_ns = time.perf_counter_ns() - t0
        win_ns_list.append(int(dt_ns))
        amortized_ns_per_sample.append(float(dt_ns) / float(step_samp))

    win_ns_arr = np.asarray(win_ns_list, dtype=np.float64)
    amort_us_arr = np.asarray(amortized_ns_per_sample, dtype=np.float64) / 1e3
    mean_us_ica = float(np.mean(amort_us_arr))
    p99_us_ica = float(np.percentile(amort_us_arr, 99))
    max_us_ica = float(np.max(amort_us_arr))
    profiles["online_fastica"] = {
        "latency": {
            "n_samples": int(n_samples),
            "n_windows": int(len(win_ns_list)),
            "window_sec": 4.0,
            "step_sec": 2.0,
            "mean_us": round(mean_us_ica, 4),
            "median_us": round(float(np.median(amort_us_arr)), 4),
            "p95_us": round(float(np.percentile(amort_us_arr, 95)), 4),
            "p99_us": round(p99_us_ica, 4),
            "max_us": round(max_us_ica, 4),
            "mean_window_ms": round(float(np.mean(win_ns_arr)) / 1e6, 3),
            "p99_window_ms": round(float(np.percentile(win_ns_arr, 99)) / 1e6, 3),
            "sample_budget_us": SAMPLE_BUDGET_US,
            "headroom_factor_mean": round(SAMPLE_BUDGET_US / max(mean_us_ica, 1e-6), 2),
            "headroom_factor_p99": round(SAMPLE_BUDGET_US / max(p99_us_ica, 1e-6), 2),
            "meets_realtime_budget_p99": bool(p99_us_ica < SAMPLE_BUDGET_US),
        },
        "algorithmic_delay_ms": 2000.0,
        "active_filter_duty_cycle_profile_pct": 100.0,
        "notes": "Amortized per-sample CPU time across 4 s / 2 s sliding-window FastICA (16 components, 100% continuous BSS).",
    }

    # 4. event_gated_og_rls: OGRLSTail (apply_frontend=False, 80 ms causal FIFO)
    m_og = OGRLSTail(n_channels=64, ref_dim=ref_dim, fs=fs, apply_frontend=False)
    for t in range(warmup_samples):
        m_og.step(raw_bp[t], opt_cond[t], int(gate_raw[t]))
    lat_og = np.empty(n_samples, dtype=np.int64)
    active_og = 0
    for i in range(n_samples):
        t = warmup_samples + i
        g = int(gate_raw[t])
        t0 = time.perf_counter_ns()
        m_og.step(raw_bp[t], opt_cond[t], g)
        lat_og[i] = time.perf_counter_ns() - t0
        if m_og.last_gate_subtract > 0.0:
            active_og += 1
    profiles["event_gated_og_rls"] = {
        "latency": _summarize_latency_ns(lat_og),
        "state_memory_bytes": m_og.state_memory_bytes(),
        "algorithmic_delay_ms": round(1000.0 * m_og.delay_samples / fs, 2),
        "active_filter_duty_cycle_profile_pct": round(100.0 * active_og / n_samples, 3),
        "notes": "Proposed OGRLSTail (80 ms causal FIFO + decoupled dual-switch + 25 ms cosine taper).",
    }

    # 5. eog_threshold_og_rls: CausalEOGThresholdGate (0 ms delay) + decoupled OG-RLS
    m_eog = EOGThresholdGatedOGRLS(n_channels=64, ref_dim=ref_dim, fs=fs)
    for t in range(warmup_samples):
        m_eog.step(raw_bp[t], opt_cond[t])
    lat_eog = np.empty(n_samples, dtype=np.int64)
    for i in range(n_samples):
        t = warmup_samples + i
        t0 = time.perf_counter_ns()
        m_eog.step(raw_bp[t], opt_cond[t])
        lat_eog[i] = time.perf_counter_ns() - t0
    profiles["eog_threshold_og_rls"] = {
        "latency": _summarize_latency_ns(lat_eog),
        "algorithmic_delay_ms": 0.0,
        "notes": "0 ms causal Fp1/Fp2 MAD-threshold electrical gate driving decoupled OG-RLS.",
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
        "pipelines": profiles,
    }


# ---------------------------------------------------------------------------
# Unified Semi-Synthetic (N=20) Signal + Time-Weighted Real UBM Evaluator
# ---------------------------------------------------------------------------


def evaluate_semi_synthetic_v300(
    encoder: torch.nn.Module,
    mni_pos: np.ndarray,
    *,
    seeds: Sequence[int] = tuple(range(100, 120)),
    duration_sec: float = 45.0,
    fs: float = 500.0,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Run all 5 v3.0.0 pipelines on N=20 semi-synthetic trials: signal + real UBM + gate metrics."""
    frontal_idx = list(CHANNEL_GROUPS["frontal"])
    all64_idx = list(CHANNEL_GROUPS["all_64"])

    sig_acc: Dict[str, Dict[str, List[float]]] = {
        m: {
            "frontal_quiet_distortion_pct": [],
            "frontal_quiet_rmse_uv": [],
            "all64_quiet_distortion_pct": [],
            "frontal_core_rmse_uv": [],
            "frontal_core_att_db": [],
            "frontal_tail_rmse_uv": [],
            "frontal_tail_att_db": [],
            "frontal_boundary_jump_uv": [],
            "active_filter_duty_cycle_pct": [],
        }
        for m in ALL_V300_METHODS
    }

    ubm_acc: Dict[str, Dict[str, List[float]]] = {
        m: {
            "quiet_vs_raw_bp": [],
            "quiet_vs_clean_gt": [],
            "blink_core_vs_clean_gt": [],
            "tail_combined_vs_clean_gt": [],
            "session_weighted_vs_clean_gt": [],
            "quiet_max_abs_emb_diff_vs_raw": [],
        }
        for m in ALL_V300_METHODS
    }

    gate_det_acc: Dict[str, Dict[str, List[float]]] = {
        g: {"quiet_fp_rate_pct": [], "blink_recall": [], "blink_precision": [], "blink_f1": []}
        for g in ("event_gated_og_rls", "eog_threshold_og_rls")
    }

    time_fracs: Dict[str, List[float]] = {"w_quiet": [], "w_blink": [], "w_tail": []}
    patch_counts = {"quiet_fixation": 0, "blink_core": 0, "tail_early": 0, "tail_late": 0}

    for idx_t, seed in enumerate(seeds):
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

        run_res = run_v300_pipelines(
            raw_eeg=ds.contaminated_eeg,
            raw_opt_ref=ds.opt_ref,
            gate_raw=ds.gate_raw,
            fs=fs,
        )
        n_eval = run_res["n_eval"]
        clean_bp = clean_bp_full[:n_eval]
        raw_bp = run_res["raw_bp"]
        outputs = run_res["outputs"]
        gates = run_res["gate_sub_traces"]

        peaks = find_blink_peaks(raw_bp, ds.blink_intervals, n_limit=n_eval, frontal_idx=(0, 1))
        core_mask, tail_mask = build_peak_referenced_masks(n_eval, peaks, fs=fs)
        quiet_time_mask = ~(core_mask | tail_mask)

        w_blink = float(np.mean(core_mask))
        w_tail = float(np.mean(tail_mask))
        w_quiet = float(np.mean(quiet_time_mask))
        assert abs((w_quiet + w_blink + w_tail) - 1.0) < 1e-12
        time_fracs["w_quiet"].append(w_quiet)
        time_fracs["w_blink"].append(w_blink)
        time_fracs["w_tail"].append(w_tail)

        # True quiet fixation mask (outside optical gate & outside blink/tail)
        true_quiet_mask = quiet_time_mask & (gates["event_gated_og_rls"] == 0.0)
        if int(np.sum(true_quiet_mask)) < 1024:
            true_quiet_mask = gates["event_gated_og_rls"] == 0.0

        raw_core_rmse = float(
            np.sqrt(np.mean((raw_bp[core_mask][:, frontal_idx] - clean_bp[core_mask][:, frontal_idx]) ** 2))
        )
        raw_tail_rmse = float(
            np.sqrt(np.mean((raw_bp[tail_mask][:, frontal_idx] - clean_bp[tail_mask][:, frontal_idx]) ** 2))
        )

        # Signal metrics for all 5 pipelines
        for m in ALL_V300_METHODS:
            out_m = outputs[m]
            g_m = gates[m]

            fix_f = compute_fixation_metrics(out_m, raw_bp, true_quiet_mask, fs=fs, ch_indices=frontal_idx)
            fix_all = compute_fixation_metrics(out_m, raw_bp, true_quiet_mask, fs=fs, ch_indices=all64_idx)

            c_rmse = float(
                np.sqrt(np.mean((out_m[core_mask][:, frontal_idx] - clean_bp[core_mask][:, frontal_idx]) ** 2))
            )
            t_rmse = float(
                np.sqrt(np.mean((out_m[tail_mask][:, frontal_idx] - clean_bp[tail_mask][:, frontal_idx]) ** 2))
            )
            c_att = float(20.0 * np.log10(raw_core_rmse / max(c_rmse, 1e-12)))
            t_att = float(20.0 * np.log10(raw_tail_rmse / max(t_rmse, 1e-12)))
            b_jump = compute_boundary_max_step_jump(out_m, g_m, channel_indices=frontal_idx)
            duty_pct = float(100.0 * np.mean(g_m > 0.0))

            sig_acc[m]["frontal_quiet_distortion_pct"].append(fix_f["fixation_band_distortion_pct"])
            sig_acc[m]["frontal_quiet_rmse_uv"].append(fix_f["fixation_rmse_uv"])
            sig_acc[m]["all64_quiet_distortion_pct"].append(fix_all["fixation_band_distortion_pct"])
            sig_acc[m]["frontal_core_rmse_uv"].append(c_rmse)
            sig_acc[m]["frontal_core_att_db"].append(c_att)
            sig_acc[m]["frontal_tail_rmse_uv"].append(t_rmse)
            sig_acc[m]["frontal_tail_att_db"].append(t_att)
            sig_acc[m]["frontal_boundary_jump_uv"].append(b_jump)
            sig_acc[m]["active_filter_duty_cycle_pct"].append(duty_pct)

        # Gate detection metrics (Optical Gate vs EOG Threshold Gate)
        for g_name, det_arr in (
            ("event_gated_og_rls", run_res["gate_raw_opt"] > 0),
            ("eog_threshold_og_rls", run_res["gate_raw_eog"] > 0),
        ):
            dm = compute_blink_detection_metrics(det_arr, peaks, true_quiet_mask, fs=fs)
            for k in ("quiet_fp_rate_pct", "blink_recall", "blink_precision", "blink_f1"):
                gate_det_acc[g_name][k].append(dm[k])

        # Real Frozen Meta FAIR UBM Tri-Region + Exact Time-Weighted Session Score
        sel = select_triregion_patch_starts(n_eval, peaks, true_quiet_mask, fs=fs)
        n_fix = len(sel["quiet_fixation"])
        n_core = len(sel["blink_core"])
        n_te = len(sel["tail_early"])
        n_tl = len(sel["tail_late"])
        patch_counts["quiet_fixation"] += n_fix
        patch_counts["blink_core"] += n_core
        patch_counts["tail_early"] += n_te
        patch_counts["tail_late"] += n_tl

        all_starts = sel["quiet_fixation"] + sel["blink_core"] + sel["tail_early"] + sel["tail_late"]
        med_ref, iqr_ref = fit_reference_robust_scaler(clean_bp)

        p200_clean = extract_ubm_patches_200hz(clean_bp, all_starts, med_ref, iqr_ref)
        emb_clean = encoder.encode_patches(p200_clean, mni_pos, batch_size=batch_size)

        p200_raw = extract_ubm_patches_200hz(outputs["raw_bp"], all_starts, med_ref, iqr_ref)
        emb_raw = encoder.encode_patches(p200_raw, mni_pos, batch_size=batch_size)

        s_fix = slice(0, n_fix)
        s_core = slice(n_fix, n_fix + n_core)
        s_tail = slice(n_fix + n_core, n_fix + n_core + n_te + n_tl)

        for m in ALL_V300_METHODS:
            if m == "raw_bp":
                emb_m = emb_raw
            else:
                p200_m = extract_ubm_patches_200hz(outputs[m], all_starts, med_ref, iqr_ref)
                emb_m = _encode_with_exact_dedup(encoder, mni_pos, p200_m, p200_raw, emb_raw, batch_size=batch_size)

            cos_q_raw = float(np.mean(cosine_similarity_rows(emb_m[s_fix], emb_raw[s_fix])))
            cos_q_gt = float(np.mean(cosine_similarity_rows(emb_m[s_fix], emb_clean[s_fix])))
            cos_c_gt = float(np.mean(cosine_similarity_rows(emb_m[s_core], emb_clean[s_core])))
            cos_t_gt = float(np.mean(cosine_similarity_rows(emb_m[s_tail], emb_clean[s_tail])))
            max_diff = float(np.max(np.abs(emb_m[s_fix] - emb_raw[s_fix])))

            cos_sess = w_quiet * cos_q_gt + w_blink * cos_c_gt + w_tail * cos_t_gt

            ubm_acc[m]["quiet_vs_raw_bp"].append(cos_q_raw)
            ubm_acc[m]["quiet_vs_clean_gt"].append(cos_q_gt)
            ubm_acc[m]["blink_core_vs_clean_gt"].append(cos_c_gt)
            ubm_acc[m]["tail_combined_vs_clean_gt"].append(cos_t_gt)
            ubm_acc[m]["session_weighted_vs_clean_gt"].append(cos_sess)
            ubm_acc[m]["quiet_max_abs_emb_diff_vs_raw"].append(max_diff)

        del ds, clean_bp_full, run_res, emb_clean, emb_raw
        gc.collect()
        if (idx_t + 1) % 5 == 0 or (idx_t + 1) == len(seeds):
            print(
                f"  [v3.0 Semi] trial {idx_t + 1}/{len(seeds)} (seed={seed}) "
                f"peak_rss={_get_peak_rss_mb():.1f} MB",
                flush=True,
            )

    mean_wq = float(np.mean(time_fracs["w_quiet"]))
    mean_wb = float(np.mean(time_fracs["w_blink"]))
    mean_wt = float(np.mean(time_fracs["w_tail"]))

    methods_summary: Dict[str, Any] = {}
    for m in ALL_V300_METHODS:
        methods_summary[m] = {
            "signal_metrics": {k: summarize_values(v) for k, v in sig_acc[m].items()},
            "ubm_metrics": {k: summarize_values(v) for k, v in ubm_acc[m].items()},
        }
        if m in gate_det_acc:
            methods_summary[m]["gate_detection_metrics"] = {
                k: summarize_values(v) for k, v in gate_det_acc[m].items()
            }

    return {
        "data_tier": "deterministic_semi_synthetic_ground_truth",
        "n_trials": len(seeds),
        "seeds": [int(s) for s in seeds],
        "duration_sec_per_trial": float(duration_sec),
        "sampling_rate_hz": float(fs),
        "empirical_time_fractions": {
            "w_quiet": summarize_values(time_fracs["w_quiet"]),
            "w_blink": summarize_values(time_fracs["w_blink"]),
            "w_tail": summarize_values(time_fracs["w_tail"]),
            "mean_sum_check": mean_wq + mean_wb + mean_wt,
        },
        "patch_counts": patch_counts,
        "methods": methods_summary,
    }


# ---------------------------------------------------------------------------
# Unified Real Deduplicated EEGEyeNet (N=24/23) Signal + Time-Weighted UBM
# ---------------------------------------------------------------------------


def evaluate_real_eegeyenet_v300(
    encoder: torch.nn.Module,
    mni_pos: np.ndarray,
    *,
    data_dir: Path = DATA_DIR,
    provenance_path: Path = PROVENANCE_PATH,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Run all 5 v3.0.0 pipelines on Real Deduplicated EEGEyeNet (N=24 fix / N=23 blink)."""
    cohort = get_deduplicated_eegeyenet_cohort(data_dir=data_dir, provenance_path=provenance_path)
    records = cohort["records"]
    frontal_idx = list(CHANNEL_GROUPS["frontal"])
    all64_idx = list(CHANNEL_GROUPS["all_64"])

    sig_fix_acc: Dict[str, Dict[str, List[float]]] = {
        m: {
            "frontal_quiet_distortion_pct": [],
            "frontal_quiet_rmse_uv": [],
            "all64_quiet_distortion_pct": [],
            "active_filter_duty_cycle_pct": [],
        }
        for m in ALL_V300_METHODS
    }
    sig_blink_acc: Dict[str, Dict[str, List[float]]] = {
        m: {
            "frontal_blink_to_fix_rms_ratio": [],
            "frontal_tail_to_fix_rms_ratio": [],
            "frontal_core_rms_reduction_db": [],
            "frontal_tail_rms_reduction_db": [],
            "frontal_boundary_jump_uv": [],
        }
        for m in ALL_V300_METHODS
    }

    ubm_all24_acc: Dict[str, Dict[str, List[float]]] = {
        m: {
            "quiet_vs_raw_bp": [],
            "session_weighted_ubm_cosine": [],
            "quiet_max_abs_emb_diff_vs_raw": [],
        }
        for m in ALL_V300_METHODS
    }
    ubm_blink23_acc: Dict[str, Dict[str, List[float]]] = {
        m: {
            "blink_core_vs_fix_centroid": [],
            "tail_combined_vs_fix_centroid": [],
            "session_weighted_ubm_cosine_blink_subjs": [],
        }
        for m in ALL_V300_METHODS
    }

    gate_det_fix_acc: Dict[str, List[float]] = {g: [] for g in ("event_gated_og_rls", "eog_threshold_og_rls")}
    gate_det_blink_acc: Dict[str, Dict[str, List[float]]] = {
        g: {"blink_recall": [], "blink_precision": [], "blink_f1": []}
        for g in ("event_gated_og_rls", "eog_threshold_og_rls")
    }

    time_fracs_all24: Dict[str, List[float]] = {"w_quiet": [], "w_blink": [], "w_tail": []}
    patch_counts = {"quiet_fixation": 0, "blink_core": 0, "tail_early": 0, "tail_late": 0}
    n_blink_subjs = 0

    for idx_s, rec_meta in enumerate(records):
        sid = str(rec_meta["subject_id"])
        rec: EEGEyeNetRecording = load_eegeyenet_recording(
            data_dir / rec_meta["filename"], trim_to_valid_et_span=True
        )
        has_blinks = len(rec.blink_events) > 0

        run_res = run_v300_pipelines(
            raw_eeg=rec.eeg,
            raw_opt_ref=rec.opt_ref,
            gate_raw=rec.gate_raw,
            fs=rec.fs,
        )
        n_eval = run_res["n_eval"]
        raw_bp = run_res["raw_bp"]
        outputs = run_res["outputs"]
        gates = run_res["gate_sub_traces"]

        peaks = find_blink_peaks(raw_bp, rec.blink_events, n_limit=n_eval, frontal_idx=(0, 1)) if has_blinks else []
        core_mask, tail_mask = build_peak_referenced_masks(n_eval, peaks, fs=rec.fs)
        quiet_time_mask = ~(core_mask | tail_mask)

        w_blink = float(np.mean(core_mask))
        w_tail = float(np.mean(tail_mask))
        w_quiet = float(np.mean(quiet_time_mask))
        assert abs((w_quiet + w_blink + w_tail) - 1.0) < 1e-12
        time_fracs_all24["w_quiet"].append(w_quiet)
        time_fracs_all24["w_blink"].append(w_blink)
        time_fracs_all24["w_tail"].append(w_tail)

        true_quiet_mask = quiet_time_mask & (gates["event_gated_og_rls"] == 0.0)
        if int(np.sum(true_quiet_mask)) < UBM_PATCH_SAMPLES_500HZ:
            true_quiet_mask = gates["event_gated_og_rls"] == 0.0
        if int(np.sum(true_quiet_mask)) < 64:
            true_quiet_mask = np.ones(n_eval, dtype=bool)

        valid_blink = bool(has_blinks and np.any(core_mask) and np.any(tail_mask))
        rf_rms = float(np.sqrt(np.mean(raw_bp[true_quiet_mask][:, frontal_idx] ** 2)))
        rc_rms = float(np.sqrt(np.mean(raw_bp[core_mask][:, frontal_idx] ** 2))) if valid_blink else 0.0
        rt_rms = float(np.sqrt(np.mean(raw_bp[tail_mask][:, frontal_idx] ** 2))) if valid_blink else 0.0

        for m in ALL_V300_METHODS:
            out_m = outputs[m]
            g_m = gates[m]

            fix_f = compute_fixation_metrics(out_m, raw_bp, true_quiet_mask, fs=rec.fs, ch_indices=frontal_idx)
            fix_all = compute_fixation_metrics(out_m, raw_bp, true_quiet_mask, fs=rec.fs, ch_indices=all64_idx)

            sig_fix_acc[m]["frontal_quiet_distortion_pct"].append(fix_f["fixation_band_distortion_pct"])
            sig_fix_acc[m]["frontal_quiet_rmse_uv"].append(fix_f["fixation_rmse_uv"])
            sig_fix_acc[m]["all64_quiet_distortion_pct"].append(fix_all["fixation_band_distortion_pct"])
            sig_fix_acc[m]["active_filter_duty_cycle_pct"].append(float(100.0 * np.mean(g_m > 0.0)))

            if valid_blink:
                c_rms = float(np.sqrt(np.mean(out_m[core_mask][:, frontal_idx] ** 2)))
                t_rms = float(np.sqrt(np.mean(out_m[tail_mask][:, frontal_idx] ** 2)))
                sig_blink_acc[m]["frontal_blink_to_fix_rms_ratio"].append(float(c_rms / max(rf_rms, 1e-12)))
                sig_blink_acc[m]["frontal_tail_to_fix_rms_ratio"].append(float(t_rms / max(rf_rms, 1e-12)))
                sig_blink_acc[m]["frontal_core_rms_reduction_db"].append(
                    float(20.0 * np.log10(rc_rms / max(c_rms, 1e-12)))
                )
                sig_blink_acc[m]["frontal_tail_rms_reduction_db"].append(
                    float(20.0 * np.log10(rt_rms / max(t_rms, 1e-12)))
                )
                sig_blink_acc[m]["frontal_boundary_jump_uv"].append(
                    compute_boundary_max_step_jump(out_m, g_m, channel_indices=frontal_idx)
                )

        # Gate detection metrics
        for g_name, det_arr in (
            ("event_gated_og_rls", run_res["gate_raw_opt"] > 0),
            ("eog_threshold_og_rls", run_res["gate_raw_eog"] > 0),
        ):
            dm = compute_blink_detection_metrics(det_arr, peaks, true_quiet_mask, fs=rec.fs)
            gate_det_fix_acc[g_name].append(dm["quiet_fp_rate_pct"])
            if valid_blink:
                for k in ("blink_recall", "blink_precision", "blink_f1"):
                    gate_det_blink_acc[g_name][k].append(dm[k])

        # Real Frozen Meta FAIR UBM
        sel = select_triregion_patch_starts(n_eval, peaks, true_quiet_mask, fs=rec.fs)
        n_fix = len(sel["quiet_fixation"])
        n_core = len(sel["blink_core"]) if valid_blink else 0
        n_te = len(sel["tail_early"]) if valid_blink else 0
        n_tl = len(sel["tail_late"]) if valid_blink else 0
        patch_counts["quiet_fixation"] += n_fix
        patch_counts["blink_core"] += n_core
        patch_counts["tail_early"] += n_te
        patch_counts["tail_late"] += n_tl
        if valid_blink and n_core > 0:
            n_blink_subjs += 1

        all_starts = (
            sel["quiet_fixation"]
            + (sel["blink_core"] if valid_blink else [])
            + (sel["tail_early"] if valid_blink else [])
            + (sel["tail_late"] if valid_blink else [])
        )
        med_ref, iqr_ref = fit_reference_robust_scaler(raw_bp, mask=true_quiet_mask)

        p200_raw = extract_ubm_patches_200hz(outputs["raw_bp"], all_starts, med_ref, iqr_ref)
        emb_raw = encoder.encode_patches(p200_raw, mni_pos, batch_size=batch_size)

        s_fix = slice(0, n_fix)
        s_core = slice(n_fix, n_fix + n_core)
        s_tail = slice(n_fix + n_core, n_fix + n_core + n_te + n_tl)
        fix_centroid = np.mean(emb_raw[s_fix], axis=0, keepdims=True)

        for m in ALL_V300_METHODS:
            if m == "raw_bp":
                emb_m = emb_raw
            else:
                p200_m = extract_ubm_patches_200hz(outputs[m], all_starts, med_ref, iqr_ref)
                emb_m = _encode_with_exact_dedup(encoder, mni_pos, p200_m, p200_raw, emb_raw, batch_size=batch_size)

            cos_q = float(np.mean(cosine_similarity_rows(emb_m[s_fix], emb_raw[s_fix])))
            max_diff = float(np.max(np.abs(emb_m[s_fix] - emb_raw[s_fix])))

            if valid_blink and n_core > 0 and (n_te + n_tl) > 0:
                cos_c = float(
                    np.mean(cosine_similarity_rows(emb_m[s_core], np.repeat(fix_centroid, n_core, axis=0)))
                )
                cos_t = float(
                    np.mean(cosine_similarity_rows(emb_m[s_tail], np.repeat(fix_centroid, n_te + n_tl, axis=0)))
                )
                cos_sess = w_quiet * cos_q + w_blink * cos_c + w_tail * cos_t
                ubm_blink23_acc[m]["blink_core_vs_fix_centroid"].append(cos_c)
                ubm_blink23_acc[m]["tail_combined_vs_fix_centroid"].append(cos_t)
                ubm_blink23_acc[m]["session_weighted_ubm_cosine_blink_subjs"].append(cos_sess)
            else:
                # Zero-blink subject: w_quiet == 1.0, w_blink == 0.0, w_tail == 0.0
                cos_sess = cos_q

            ubm_all24_acc[m]["quiet_vs_raw_bp"].append(cos_q)
            ubm_all24_acc[m]["session_weighted_ubm_cosine"].append(cos_sess)
            ubm_all24_acc[m]["quiet_max_abs_emb_diff_vs_raw"].append(max_diff)

        del rec, run_res, emb_raw
        gc.collect()
        if (idx_s + 1) % 6 == 0 or (idx_s + 1) == len(records):
            print(
                f"  [v3.0 Real] subject {idx_s + 1}/{len(records)} ({sid}) "
                f"peak_rss={_get_peak_rss_mb():.1f} MB",
                flush=True,
            )

    mean_wq = float(np.mean(time_fracs_all24["w_quiet"]))
    mean_wb = float(np.mean(time_fracs_all24["w_blink"]))
    mean_wt = float(np.mean(time_fracs_all24["w_tail"]))

    methods_summary: Dict[str, Any] = {}
    for m in ALL_V300_METHODS:
        sig_m = {k: summarize_values(v) for k, v in sig_fix_acc[m].items()}
        sig_m.update({k: summarize_values(v) for k, v in sig_blink_acc[m].items()})
        ubm_m = {k: summarize_values(v) for k, v in ubm_all24_acc[m].items()}
        ubm_m.update({k: summarize_values(v) for k, v in ubm_blink23_acc[m].items()})
        methods_summary[m] = {"signal_metrics": sig_m, "ubm_metrics": ubm_m}
        if m in gate_det_fix_acc:
            g_dict = {"quiet_fp_rate_pct": summarize_values(gate_det_fix_acc[m])}
            g_dict.update({k: summarize_values(v) for k, v in gate_det_blink_acc[m].items()})
            methods_summary[m]["gate_detection_metrics"] = g_dict

    return {
        "data_tier": "real_open_access_eegeyenet",
        "cohort_provenance": {
            "total_downloaded_files": cohort["total_downloaded_files"],
            "excluded_duplicate_subject_ids": cohort["excluded_duplicate_subject_ids"],
            "n_unique_subjects_fixation": cohort["n_unique_subjects_fixation"],
            "n_blink_bearing_subjects": n_blink_subjs,
            "zero_blink_subject_ids": cohort["zero_blink_subject_ids"],
        },
        "empirical_time_fractions": {
            "w_quiet": summarize_values(time_fracs_all24["w_quiet"]),
            "w_blink": summarize_values(time_fracs_all24["w_blink"]),
            "w_tail": summarize_values(time_fracs_all24["w_tail"]),
            "mean_sum_check": mean_wq + mean_wb + mean_wt,
        },
        "patch_counts": patch_counts,
        "methods": methods_summary,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator -> Writes Both v3.0.0 Verified JSONs
# ---------------------------------------------------------------------------


def run_v300_benchmarks(
    core4_out: Path = CORE4_OUTPUT_PATH,
    gate_out: Path = GATE_OUTPUT_PATH,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Execute full v3.0.0 benchmark suite and write verified JSON artifacts."""
    t0 = time.perf_counter()

    print("[v3.0.0] Loading frozen Meta FAIR facebook/universal-brain-base (2 threads, batch_size=8)...")
    encoder, provenance = load_ubm_or_fallback(model_dir=MODEL_DIR, num_threads=2)
    if not provenance.get("is_real_ubm", False):
        raise RuntimeError(f"Real UBM failed to load: {provenance.get('ubm_attempt_error')}")
    if int(provenance.get("loaded_eeg_tensors", 0)) != 132:
        raise RuntimeError(f"Expected 132/132 UBM tensors, got {provenance.get('loaded_eeg_tensors')}")
    print(
        f"[v3.0.0] Loaded real UBM ({provenance['loaded_eeg_tensors']}/132 tensors, "
        f"peak_rss={_get_peak_rss_mb():.1f} MB)."
    )

    mni_pos = get_montage_64_mni305_meters()

    print("[v3.0.0] Step 1/3: Semi-Synthetic Ground Truth (N=20, Core 4 + EOG Gate, Signal + Real UBM)...")
    t_s = time.perf_counter()
    semi_all = evaluate_semi_synthetic_v300(encoder, mni_pos, batch_size=8)
    e_s = time.perf_counter() - t_s
    print(f"[v3.0.0] Step 1/3 complete in {e_s:.1f}s (peak_rss={_get_peak_rss_mb():.1f} MB).")

    print("[v3.0.0] Step 2/3: Real Deduplicated EEGEyeNet (N=24/23, Core 4 + EOG Gate, Signal + Real UBM)...")
    t_r = time.perf_counter()
    real_all = evaluate_real_eegeyenet_v300(encoder, mni_pos, batch_size=8)
    e_r = time.perf_counter() - t_r
    print(f"[v3.0.0] Step 2/3 complete in {e_r:.1f}s (peak_rss={_get_peak_rss_mb():.1f} MB).")

    # Release PyTorch model before CPU profiling
    del encoder
    gc.collect()

    print("[v3.0.0] Step 3/3: Single-Core Pi 5 Compute Efficiency Profiler (Core 4 + EOG Gate)...")
    t_p = time.perf_counter()
    pi5_prof = profile_pi5_core4_and_eog_gate(n_samples=20000, warmup_samples=1000, fs=500.0)
    e_p = time.perf_counter() - t_p
    print(f"[v3.0.0] Step 3/3 complete in {e_p:.1f}s.")

    total_sec = time.perf_counter() - t0
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Payload 1: Core 4 Pipelines ONLY
    core4_payload: Dict[str, Any] = {
        "schema_version": "3.0.0",
        "experiment": "v300_core4_pipelines_time_weighted_ubm_and_pi5_compute",
        "generated_utc": ts_utc,
        "is_real_ubm": True,
        "zero_nan_verified": True,
        "core4_methods": list(CORE4_METHODS),
        "encoder_provenance": provenance,
        "wall_clock_sec": {
            "semi_synthetic": round(e_s, 3),
            "real_eegeyenet": round(e_r, 3),
            "pi5_profiler": round(e_p, 3),
            "total": round(total_sec, 3),
        },
        "semi_synthetic": {
            **{k: v for k, v in semi_all.items() if k != "methods"},
            "methods": {m: semi_all["methods"][m] for m in CORE4_METHODS},
        },
        "real_eegeyenet": {
            **{k: v for k, v in real_all.items() if k != "methods"},
            "methods": {m: real_all["methods"][m] for m in CORE4_METHODS},
        },
        "pi5_compute_efficiency": {
            "platform": pi5_prof["platform"],
            "profiler_config": pi5_prof["profiler_config"],
            "pipelines": {m: pi5_prof["pipelines"][m] for m in CORE4_METHODS},
        },
    }

    # Payload 2: Optical Gate (80 ms FIFO) vs. EOG Threshold Gate (0 ms electrical trigger)
    gate_payload: Dict[str, Any] = {
        "schema_version": "3.0.0",
        "experiment": "v300_optical_vs_eog_threshold_gate_ablation",
        "generated_utc": ts_utc,
        "is_real_ubm": True,
        "zero_nan_verified": True,
        "encoder_provenance": provenance,
        "gate_definitions": {
            "optical_gate": {
                "pipeline_key": "event_gated_og_rls",
                "trigger_modality": "Purely optical eye-tracker blink flag (zero EEG leakage)",
                "subtraction_reference": "7-D front-end-conditioned optical reference",
                "algorithmic_latency_ms": 80.0,
                "causal_ring_buffer_samples": 40,
            },
            "eog_threshold_gate": {
                "pipeline_key": "eog_threshold_og_rls",
                "trigger_modality": "Strictly causal peri-ocular EEG (Fp1/Fp2 mean, 0.5-8 Hz 2nd-order Butterworth envelope, trailing 5 s MAD-normalized hysteresis threshold)",
                "subtraction_reference": "Identical 7-D front-end-conditioned optical reference (isolating gating mechanism)",
                "algorithmic_latency_ms": 0.0,
                "causal_ring_buffer_samples": 0,
            },
        },
        "semi_synthetic": {
            **{k: v for k, v in semi_all.items() if k != "methods"},
            "optical_gate": semi_all["methods"]["event_gated_og_rls"],
            "eog_threshold_gate": semi_all["methods"]["eog_threshold_og_rls"],
        },
        "real_eegeyenet": {
            **{k: v for k, v in real_all.items() if k != "methods"},
            "optical_gate": real_all["methods"]["event_gated_og_rls"],
            "eog_threshold_gate": real_all["methods"]["eog_threshold_og_rls"],
        },
        "pi5_latency_comparison": {
            "platform": pi5_prof["platform"],
            "optical_gate": pi5_prof["pipelines"]["event_gated_og_rls"],
            "eog_threshold_gate": pi5_prof["pipelines"]["eog_threshold_og_rls"],
        },
    }

    assert_all_finite_json(core4_payload)
    assert_all_finite_json(gate_payload)

    core4_out.parent.mkdir(parents=True, exist_ok=True)
    core4_out.write_text(json.dumps(core4_payload, indent=2) + "\n", encoding="utf-8")
    gate_out.write_text(json.dumps(gate_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[v3.0.0] Saved verified JSONs:\n  - {core4_out}\n  - {gate_out}")
    return core4_payload, gate_payload


if __name__ == "__main__":
    run_v300_benchmarks()
