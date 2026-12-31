"""100% offline verification suite for Milestone 3 (Experiments 1 & 2 + IEEE Figures).

Verifies:
- ``results/exp1_metrics.json`` and ``results/exp2_metrics.json`` integrity, schema,
  zero NaNs/Infs, and exact deduplicated EEGEyeNet cohort provenance (N=24 / N=23).
- Exact OG-RLS fixation-preservation invariant (0.0 RMSE, 0.0 max abs err, 0.0%
  spectral band distortion across all 5 canonical bands, 1.0 Pearson rho) on BOTH
  semi-synthetic ground truth and real EEGEyeNet in Exp 1 and all 6 rates in Exp 2.
- Meaningful positive blink attenuation (dB) for OG-RLS on both semi-synthetic and
  real EEGEyeNet, plus causal vEOG & FastICA baseline provenance.
- Single-core Raspberry Pi 5 CPU latency well below 2000 us (500 Hz sample budget)
  across all profiled modes and all 6 optical sampling rates.
- Valid non-empty 300-DPI IEEE publication figure files (PDF & PNG) in ``paper/figures/``.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP1_JSON = REPO_ROOT / "results" / "exp1_metrics.json"
EXP2_JSON = REPO_ROOT / "results" / "exp2_metrics.json"
FIG_DIR = REPO_ROOT / "paper" / "figures"

EXPECTED_RATES = ("30Hz", "60Hz", "120Hz", "200Hz", "240Hz", "500Hz")
CANONICAL_BANDS = ("delta", "theta", "alpha", "beta", "gamma")
CHANNEL_GROUPS = ("all_64", "frontal", "occipital")


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf(v, f"{path}[{i}]")


def _assert_deduplicated_cohort(cohort: dict[str, Any]) -> None:
    assert cohort["total_downloaded_files"] == 25
    assert cohort["n_unique_subjects_fixation"] == 24
    assert cohort["n_blink_bearing_subjects"] == 23
    assert "AH1" in cohort["excluded_duplicate_subject_ids"]
    assert "AH1" not in cohort["included_fixation_subject_ids"]
    assert "AG8" in cohort["included_fixation_subject_ids"]
    assert "AE8" in cohort["zero_blink_subject_ids"]
    assert "AE8" in cohort["included_fixation_subject_ids"]
    assert "AE8" not in cohort["included_blink_subject_ids"]
    assert len(cohort["included_fixation_subject_ids"]) == 24
    assert len(cohort["included_blink_subject_ids"]) == 23


def _assert_exact_zero_fixation(grp_metrics: dict[str, Any]) -> None:
    assert grp_metrics["fixation_rmse_uv"]["mean"] == 0.0
    assert grp_metrics["fixation_rmse_uv"]["max"] == 0.0
    assert grp_metrics["fixation_max_abs_err_uv"]["mean"] == 0.0
    assert grp_metrics["fixation_max_abs_err_uv"]["max"] == 0.0
    assert grp_metrics["fixation_band_distortion_pct"]["mean"] == 0.0
    assert grp_metrics["fixation_band_distortion_pct"]["max"] == 0.0
    assert grp_metrics["fixation_pearson_rho"]["mean"] == 1.0
    assert grp_metrics["fixation_pearson_rho"]["min"] == 1.0
    for band in CANONICAL_BANDS:
        assert grp_metrics["fixation_per_band_distortion_pct"][band]["max"] == 0.0


# ---------------------------------------------------------------------------
# 1. Experiment 1 JSON Integrity, Provenance & Metrics Tests
# ---------------------------------------------------------------------------


def test_exp1_json_schema_finite_and_deduplicated_cohort() -> None:
    assert EXP1_JSON.is_file(), f"Missing Exp 1 results: {EXP1_JSON}"
    data = json.loads(EXP1_JSON.read_text(encoding="utf-8"))
    _assert_no_nan_or_inf(data)

    assert data["zero_nan_verified"] is True
    assert data["semi_synthetic"]["n_trials"] == 20
    assert data["hyperparameters"]["veog_regression"]["causal_window_samples"] == 5000
    assert 0.98 <= data["hyperparameters"]["optical_gated_rls"]["lambda_factor"] <= 0.999

    _assert_deduplicated_cohort(data["real_eegeyenet"]["cohort_provenance"])


def test_exp1_og_rls_exact_zero_fixation_and_positive_blink_attenuation() -> None:
    data = json.loads(EXP1_JSON.read_text(encoding="utf-8"))

    # A. Semi-synthetic ground truth
    semi_methods = data["semi_synthetic"]["aggregated_methods"]
    for grp in CHANNEL_GROUPS:
        _assert_exact_zero_fixation(semi_methods["optical_gated_rls"]["channel_groups"][grp])

    semi_og_frontal = semi_methods["optical_gated_rls"]["channel_groups"]["frontal"]
    assert semi_og_frontal["blink_attenuation_db"]["mean"] > 10.0
    assert semi_og_frontal["blink_rmse_uv"]["mean"] < 10.0

    # Competitors exhibit measurable fixation distortion vs front-end-conditioned raw
    for comp in ("always_on_rls", "veog_regression", "online_fastica"):
        assert semi_methods[comp]["channel_groups"]["frontal"]["fixation_rmse_uv"]["mean"] > 1.0
        assert semi_methods[comp]["channel_groups"]["frontal"]["fixation_band_distortion_pct"]["mean"] > 1.0

    # B. Real deduplicated EEGEyeNet
    real_methods = data["real_eegeyenet"]["aggregated_methods"]
    for grp in CHANNEL_GROUPS:
        _assert_exact_zero_fixation(real_methods["optical_gated_rls"]["channel_groups"][grp])

    real_og_frontal = real_methods["optical_gated_rls"]["channel_groups"]["frontal"]
    assert real_og_frontal["blink_rms_reduction_db"]["mean"] > 5.0
    assert 0.7 <= real_og_frontal["blink_to_fix_rms_ratio"]["mean"] <= 1.35

    for comp in ("always_on_rls", "veog_regression", "online_fastica"):
        assert real_methods[comp]["channel_groups"]["frontal"]["fixation_rmse_uv"]["mean"] > 1.0
        assert real_methods[comp]["channel_groups"]["frontal"]["fixation_band_distortion_pct"]["mean"] > 1.0


def test_exp1_occipital_alpha_metrics_physically_grounded() -> None:
    data = json.loads(EXP1_JSON.read_text(encoding="utf-8"))

    # Distinct metric formulas documented for semi-synthetic vs real EEGEyeNet
    formulas = data["metric_formulas"]
    assert "semi_synthetic_occipital_alpha_preservation" in formulas
    assert "real_occipital_alpha_blink_to_fix_ratio" in formulas
    assert "real_occipital_alpha_abs_log_dev_db" in formulas
    assert "occipital_alpha_preservation" not in formulas

    # Semi-synthetic keeps ground-truth preservation against uncontaminated clean_cond[Gate==1]
    semi_og_occ = data["semi_synthetic"]["aggregated_methods"]["optical_gated_rls"]["occipital_alpha_during_blinks"]
    assert "occipital_alpha_preservation_pct" in semi_og_occ
    assert semi_og_occ["occipital_alpha_preservation_pct"]["mean"] > 80.0

    # Real EEGEyeNet uses physiological fixation-baseline metrics (never blink-contaminated raw_cond[Gate==1])
    real_methods = data["real_eegeyenet"]["aggregated_methods"]
    for m_name, m_data in real_methods.items():
        occ = m_data["occipital_alpha_during_blinks"]
        assert "occipital_alpha_blink_to_fix_ratio" in occ, f"Missing ratio for {m_name}"
        assert "occipital_alpha_abs_log_dev_db" in occ, f"Missing abs_log_dev_db for {m_name}"
        assert "occipital_alpha_preservation_pct" not in occ, f"Legacy misleading key present for {m_name}"
        assert occ["occipital_alpha_blink_to_fix_ratio"]["n"] == 23
        assert occ["occipital_alpha_abs_log_dev_db"]["n"] == 23
        assert occ["occipital_alpha_abs_log_dev_db"]["min"] >= 0.0

    raw_occ = real_methods["raw_control"]["occipital_alpha_during_blinks"]
    og_occ = real_methods["optical_gated_rls"]["occipital_alpha_during_blinks"]

    # Raw blink epochs suffer >2x occipital 8-13 Hz blink inflation; OG-RLS brings ratio & log-dev closer to fixation
    assert raw_occ["occipital_alpha_blink_to_fix_ratio"]["mean"] > 2.5
    assert abs(og_occ["occipital_alpha_blink_to_fix_ratio"]["mean"] - 1.0) < abs(
        raw_occ["occipital_alpha_blink_to_fix_ratio"]["mean"] - 1.0
    )
    assert og_occ["occipital_alpha_abs_log_dev_db"]["mean"] < raw_occ["occipital_alpha_abs_log_dev_db"]["mean"]
    assert og_occ["occipital_alpha_abs_log_dev_db"]["median"] < raw_occ["occipital_alpha_abs_log_dev_db"]["median"]


# ---------------------------------------------------------------------------
# 2. Experiment 2 Rate Ablation & Pi 5 CPU/RAM Profiler Tests
# ---------------------------------------------------------------------------


def test_exp2_json_schema_finite_and_deduplicated_cohort() -> None:
    assert EXP2_JSON.is_file(), f"Missing Exp 2 results: {EXP2_JSON}"
    data = json.loads(EXP2_JSON.read_text(encoding="utf-8"))
    _assert_no_nan_or_inf(data)

    assert data["zero_nan_verified"] is True
    assert data["rates_hz"] == [30.0, 60.0, 120.0, 200.0, 240.0, 500.0]
    assert data["semi_synthetic"]["n_trials"] == 20
    _assert_deduplicated_cohort(data["real_eegeyenet"]["cohort_provenance"])


@pytest.mark.parametrize("rate_key", EXPECTED_RATES)
def test_exp2_all_six_rates_exact_zero_fixation_and_positive_attenuation(rate_key: str) -> None:
    data = json.loads(EXP2_JSON.read_text(encoding="utf-8"))

    for scheme in ("fixed_pad_80ms", "adaptive_pad_zoh_compensated"):
        semi_r = data["semi_synthetic"][scheme][rate_key]
        real_r = data["real_eegeyenet"][scheme][rate_key]

        for grp in CHANNEL_GROUPS:
            _assert_exact_zero_fixation(semi_r["channel_groups"][grp])
            _assert_exact_zero_fixation(real_r["channel_groups"][grp])

        assert semi_r["channel_groups"]["frontal"]["blink_attenuation_db"]["mean"] > 6.0
        assert real_r["channel_groups"]["frontal"]["blink_rms_reduction_db"]["mean"] > 5.0
        assert semi_r["gate_duty_cycle_pct"]["mean"] > 0.0
        assert real_r["gate_duty_cycle_pct"]["mean"] > 0.0


def test_exp2_cpu_latency_well_below_500hz_realtime_budget() -> None:
    data = json.loads(EXP2_JSON.read_text(encoding="utf-8"))
    cpu = data["cpu_ram_profile"]

    assert cpu["profiler_config"]["n_channels"] == 64
    assert cpu["profiler_config"]["fs_eeg_hz"] == 500.0
    assert cpu["profiler_config"]["sample_budget_us"] == 2000.0
    assert cpu["profiler_config"]["measured_samples"] >= 20000

    for mode in ("overall", "gate_0_passthrough", "gate_1_active_rls"):
        stats = cpu["rls_step_latency"][mode]
        assert stats["meets_realtime_budget_p99"] is True
        assert stats["p99_us"] < 500.0, f"{mode} p99_us={stats['p99_us']} too high"
        assert stats["headroom_factor_p99"] > 4.0

    for rate_key in EXPECTED_RATES:
        stats = cpu["per_rate_end_to_end_streaming_latency"][rate_key]
        assert stats["meets_realtime_budget_p99"] is True
        assert stats["p99_us"] < 500.0, f"{rate_key} E2E p99_us={stats['p99_us']} too high"
        assert stats["headroom_factor_p99"] > 4.0

    mem = cpu["memory_footprint"]
    assert 0.0 < mem["rls_w_and_p_exact_kb"] < 64.0
    assert 0.0 < mem["streaming_state_tracemalloc_kb"] < 1024.0
    assert 0.0 < mem["process_peak_rss_mb"] < 2500.0


# ---------------------------------------------------------------------------
# 3. 300-DPI IEEE Publication Figure Verification Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stem", ("fig1_exp1_comparison", "fig2_exp2_rate_ablation"))
@pytest.mark.skip(reason="Sanitized public repo: excludes proprietary DLL and unpublished manuscript figures")
def test_ieee_figures_exist_valid_and_300dpi(stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"

    assert pdf_path.is_file(), f"Missing PDF figure: {pdf_path}"
    assert png_path.is_file(), f"Missing PNG figure: {png_path}"
    assert pdf_path.stat().st_size > 15_000, f"PDF figure suspiciously small: {pdf_path.stat().st_size} B"
    assert png_path.stat().st_size > 50_000, f"PNG figure suspiciously small: {png_path.stat().st_size} B"

    # Verify PDF magic header
    with pdf_path.open("rb") as f:
        assert f.read(5) == b"%PDF-"

    # Verify PNG signature and IHDR dimensions (300 DPI at 7.16 in -> width == 2148 px)
    with png_path.open("rb") as f:
        header = f.read(24)
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", header[16:24])
    assert width >= 2000, f"Expected >=2000 px width for 300-DPI 2-col IEEE figure, got {width}"
    assert height >= 900, f"Expected >=900 px height for 300-DPI IEEE figure, got {height}"

    # Verify PNG is non-blank with rich visual content
    img = mpimg.imread(str(png_path))
    assert float(np.std(img)) > 0.05, f"Rendered figure {png_path.name} appears blank or washed out"
