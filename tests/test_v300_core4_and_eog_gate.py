"""Milestone v3.0.0 Verification Suite — Core 4, Time-Weighted UBM, Optical vs EOG Gate, and 3 Figures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from research.exp1_benchmark import assert_all_finite_json
from research.v300_eog_gate_and_metrics import (
    CORE4_METHODS,
    CORE4_OUTPUT_PATH,
    GATE_OUTPUT_PATH,
    CausalEOGThresholdGate,
    EOGThresholdGatedOGRLS,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "paper" / "figures"
HW_SHA_PATH = REPO_ROOT / "HARDWARE_SHA256.txt"

V300_FIGURE_STEMS = (
    "fig1_v300_concept_and_waveform",
    "fig2_v300_distortion_and_compute",
    "fig3_v300_ubm_flagship",
)


def test_causal_eog_threshold_gate_strict_zero_ms_causality() -> None:
    """Perturbing future EEG/optical samples at t >= t0 must have ZERO effect on outputs t < t0."""
    rng = np.random.default_rng(300)
    n_samples, n_ch, ref_dim = 4000, 64, 7
    eeg = rng.normal(0.0, 8.0, size=(n_samples, n_ch))
    # Inject a synthetic blink around sample 1500
    t_ax = np.arange(n_samples)
    blink = 120.0 * np.exp(-0.5 * ((t_ax - 1500.0) / 35.0) ** 2)
    eeg[:, 0] += blink
    eeg[:, 1] += blink
    opt = rng.normal(0.0, 0.5, size=(n_samples, ref_dim))
    opt[:, -1] = 1.0

    gate = CausalEOGThresholdGate(fs=500.0)
    assert gate.delay_samples == 0

    eng = EOGThresholdGatedOGRLS(n_channels=n_ch, ref_dim=ref_dim, fs=500.0)
    assert eng.delay_samples == 0

    out1, gr1, gu1, gs1 = eng.process_batch(eeg, opt, reset=True)

    # Perturb everything from t0 = 2000 onward massively
    t0 = 2000
    eeg_pert = eeg.copy()
    opt_pert = opt.copy()
    eeg_pert[t0:] += 5000.0
    opt_pert[t0:, :-1] -= 250.0

    out2, gr2, gu2, gs2 = eng.process_batch(eeg_pert, opt_pert, reset=True)

    assert np.array_equal(out1[:t0], out2[:t0]), "Future perturbation leaked into past EOG-gated EEG output!"
    assert np.array_equal(gr1[:t0], gr2[:t0]), "Future perturbation leaked into past raw EOG gate!"
    assert np.array_equal(gu1[:t0], gu2[:t0]), "Future perturbation leaked into past update gate!"
    assert np.array_equal(gs1[:t0], gs2[:t0]), "Future perturbation leaked into past subtract gate!"


def test_v300_core4_metrics_json_integrity_and_invariants() -> None:
    """Verify results/v300_core4_metrics.json schema, finite values, real UBM, time weights, and 0.000% passthrough."""
    assert CORE4_OUTPUT_PATH.exists(), f"Missing {CORE4_OUTPUT_PATH}"
    data = json.loads(CORE4_OUTPUT_PATH.read_text(encoding="utf-8"))
    assert_all_finite_json(data)

    assert data["schema_version"] == "3.0.0"
    assert data["zero_nan_verified"] is True
    assert data["is_real_ubm"] is True
    assert data["encoder_provenance"]["is_real_ubm"] is True
    assert int(data["encoder_provenance"]["loaded_eeg_tensors"]) == 132
    assert tuple(data["core4_methods"]) == CORE4_METHODS

    for tier in ("semi_synthetic", "real_eegeyenet"):
        tf = data[tier]["empirical_time_fractions"]
        w_sum = tf["w_quiet"]["mean"] + tf["w_blink"]["mean"] + tf["w_tail"]["mean"]
        assert abs(w_sum - 1.0) < 1e-6, f"{tier} time weights do not sum to 1.0: {w_sum}"
        assert abs(tf["mean_sum_check"] - 1.0) < 1e-6

        og = data[tier]["methods"]["event_gated_og_rls"]
        assert og["signal_metrics"]["frontal_quiet_distortion_pct"]["mean"] == pytest.approx(0.0, abs=1e-9)
        assert og["signal_metrics"]["frontal_quiet_rmse_uv"]["mean"] == pytest.approx(0.0, abs=1e-9)
        assert og["ubm_metrics"]["quiet_vs_raw_bp"]["mean"] == pytest.approx(1.0, abs=1e-6)
        assert og["ubm_metrics"]["quiet_max_abs_emb_diff_vs_raw"]["mean"] == pytest.approx(0.0, abs=1e-9)

    # Pi 5 compute efficiency present for all 4 core pipelines
    pi5_pipes = data["pi5_compute_efficiency"]["pipelines"]
    for m in CORE4_METHODS:
        assert m in pi5_pipes
        assert pi5_pipes[m]["latency"]["mean_us"] > 0.0
        assert pi5_pipes[m]["latency"]["p99_us"] >= pi5_pipes[m]["latency"]["mean_us"]


def test_v300_optical_vs_eog_gate_json_integrity() -> None:
    """Verify results/v300_optical_vs_eog_gate.json schema, real UBM, latency contrast, and metrics."""
    assert GATE_OUTPUT_PATH.exists(), f"Missing {GATE_OUTPUT_PATH}"
    data = json.loads(GATE_OUTPUT_PATH.read_text(encoding="utf-8"))
    assert_all_finite_json(data)

    assert data["schema_version"] == "3.0.0"
    assert data["zero_nan_verified"] is True
    assert data["is_real_ubm"] is True
    assert data["gate_definitions"]["optical_gate"]["algorithmic_latency_ms"] == pytest.approx(80.0)
    assert data["gate_definitions"]["eog_threshold_gate"]["algorithmic_latency_ms"] == pytest.approx(0.0)

    for tier in ("semi_synthetic", "real_eegeyenet"):
        tf = data[tier]["empirical_time_fractions"]
        w_sum = tf["w_quiet"]["mean"] + tf["w_blink"]["mean"] + tf["w_tail"]["mean"]
        assert abs(w_sum - 1.0) < 1e-6

        opt = data[tier]["optical_gate"]
        eog = data[tier]["eog_threshold_gate"]
        assert opt["signal_metrics"]["frontal_quiet_distortion_pct"]["mean"] == pytest.approx(0.0, abs=1e-9)
        assert opt["ubm_metrics"]["quiet_vs_raw_bp"]["mean"] == pytest.approx(1.0, abs=1e-6)
        assert "quiet_fp_rate_pct" in opt["gate_detection_metrics"]
        assert "quiet_fp_rate_pct" in eog["gate_detection_metrics"]
        assert "blink_recall" in eog["gate_detection_metrics"]
        assert "blink_f1" in eog["gate_detection_metrics"]


@pytest.mark.skip(reason="Sanitized public repo: excludes proprietary DLL and unpublished manuscript figures")
def test_v300_three_figures_exist_with_valid_headers() -> None:
    """Verify all 3 v3.0.0 publication figures exist in PDF + PNG with valid magic headers."""
    for stem in V300_FIGURE_STEMS:
        pdf_p = FIG_DIR / f"{stem}.pdf"
        png_p = FIG_DIR / f"{stem}.png"
        assert pdf_p.exists() and pdf_p.stat().st_size > 10_000, f"Missing/tiny PDF: {pdf_p}"
        assert png_p.exists() and png_p.stat().st_size > 30_000, f"Missing/tiny PNG: {png_p}"
        assert pdf_p.read_bytes()[:5] == b"%PDF-", f"Invalid PDF header in {pdf_p}"
        assert png_p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in {png_p}"


@pytest.mark.skip(reason="Sanitized public repo: excludes proprietary DLL and unpublished manuscript figures")
def test_hardware_sha256_untouched() -> None:
    """Verify all 7 frozen v2.0.2 hardware files match HARDWARE_SHA256.txt verbatim."""
    assert HW_SHA_PATH.exists(), f"Missing {HW_SHA_PATH}"
    checked = 0
    for line in HW_SHA_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected_sha, rel_path = line.split(None, 1)
        rel_path = rel_path.lstrip("*").strip()
        fpath = REPO_ROOT / rel_path
        assert fpath.exists(), f"Frozen hardware file missing: {fpath}"
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch for frozen file {rel_path}"
        checked += 1
    assert checked == 7, f"Expected 7 frozen hardware files, checked {checked}"
