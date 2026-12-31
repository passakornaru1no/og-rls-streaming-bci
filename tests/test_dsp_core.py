"""100% offline verification suite for Milestone 2 (v2.4.0 DSP Core & Data Harness).

Runs completely offline with zero physical USB hardware and zero network calls.
Tests:
- ``research.multimodal_sync`` (causal ZOH, gate padding, consumer-rate decimation, NaN guard)
- ``research.optical_gated_rls`` (shared front-end, OG-RLS invariants, 4-way baselines)
- ``research.semi_synthetic_benchmark`` (determinism, spatial blink gradient, spectral realism)
- ``research.eegeyenet_loader`` (offline parser + verification of local downloaded EEGEyeNet subset)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.io
from scipy.signal import welch

from research.eegeyenet_loader import (
    EGI129_TO_64_INDICES,
    load_eegeyenet_recording,
    sha256_file,
)
from research.multimodal_sync import (
    CausalGateRingBuffer,
    align_optical_to_eeg_zoh,
    downsample_optical_zoh,
    get_supported_consumer_rates,
    pad_blink_gate,
)
from research.optical_gated_rls import (
    AlwaysOnRLSBaseline,
    OnlineSlidingWindowFastICA,
    RawControlBaseline,
    SharedEEGFrontEnd,
    StatefulOpticalGatedRLS,
    VEOGLinearRegressionBaseline,
)
from research.semi_synthetic_benchmark import (
    FRONTAL_INDICES_64,
    MONTAGE_64_10_10,
    OCCIPITAL_INDICES_64,
    generate_semi_synthetic_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EEGEYENET_DIR = REPO_ROOT / "data" / "eegeyenet"
PROVENANCE_PATH = REPO_ROOT / "results" / "eegeyenet_provenance.json"


# ---------------------------------------------------------------------------
# 1. Multimodal Synchronization & Causal ZOH Tests
# ---------------------------------------------------------------------------


def test_zoh_strictly_causal_no_lookahead() -> None:
    """Verify ZOH alignment strictly obeys r(t) = r_opt(t_k) for t_k <= s(t) < t_{k+1}."""
    fs = 500.0
    n_eeg = 1000  # 2.0 s
    eeg_ts = np.arange(n_eeg, dtype=np.float64) / fs

    # 50 Hz optical stream stepping from 0.0 to 10.0 at t = 1.000 s
    opt_ts = np.arange(0.0, 2.0, 0.02, dtype=np.float64)
    opt_vals = np.zeros((opt_ts.size, 2), dtype=np.float64)
    opt_vals[opt_ts >= 1.0 - 1e-12, 0] = 10.0
    opt_vals[opt_ts >= 1.0 - 1e-12, 1] = -5.0

    synced = align_optical_to_eeg_zoh(
        eeg_timestamps=eeg_ts,
        opt_timestamps=opt_ts,
        opt_values=opt_vals,
        pad_ms=0.0,
        fs_eeg=fs,
    )

    assert synced.opt_ref.shape == (n_eeg, 2)
    assert np.array_equal(synced.eeg_timestamps, eeg_ts)

    # Strictly before 1.0 s: zero lookahead allowed
    before = eeg_ts < 1.0 - 1e-12
    after = eeg_ts >= 1.0 - 1e-12
    assert np.all(synced.opt_ref[before, 0] == 0.0)
    assert np.all(synced.opt_ref[after, 0] == 10.0)
    assert np.all(synced.opt_ref[after, 1] == -5.0)

    # Perturb future optical samples strictly after t = 1.2 s -> prefix <= 1.198 s must be identical
    opt_perturbed = opt_vals.copy()
    opt_perturbed[opt_ts > 1.2, :] = 999.0
    synced_pert = align_optical_to_eeg_zoh(
        eeg_timestamps=eeg_ts,
        opt_timestamps=opt_ts,
        opt_values=opt_perturbed,
        pad_ms=0.0,
        fs_eeg=fs,
    )
    prefix = eeg_ts <= 1.198
    assert np.array_equal(synced.opt_ref[prefix], synced_pert.opt_ref[prefix])


def test_gate_padding_symmetric_causal_and_ring_buffer() -> None:
    """Verify +-80 ms (+-40 samples @ 500 Hz) symmetric, causal, and ring-buffer gating."""
    fs = 500.0
    n_samples = 500
    raw = np.zeros(n_samples, dtype=np.int8)
    raw[200:210] = 1

    sym_gate, pad_n = pad_blink_gate(raw, pad_ms=80.0, fs_eeg=fs, mode="symmetric")
    assert pad_n == 40
    assert sym_gate.shape == (n_samples,)
    assert np.all(sym_gate[160:250] == 1)
    assert np.all(sym_gate[:160] == 0)
    assert np.all(sym_gate[250:] == 0)

    causal_gate, pad_c = pad_blink_gate(raw, pad_ms=80.0, fs_eeg=fs, mode="causal")
    assert pad_c == 40
    # Causal mode must NEVER trigger before sample 200
    assert np.all(causal_gate[:200] == 0)
    assert np.all(causal_gate[200:250] == 1)
    assert np.all(causal_gate[250:] == 0)

    # Streaming CausalGateRingBuffer reproduces exact symmetric padding with 40-sample delay
    rb = CausalGateRingBuffer(pad_ms=80.0, fs_eeg=fs)
    assert rb.pad_samples == 40
    streamed_gates = []
    for t in range(n_samples):
        res = rb.push(np.array([float(t)]), np.array([1.0]), int(raw[t]))
        if res is not None:
            delayed_eeg, _, g_out = res
            assert delayed_eeg[0] == float(t - 40)
            streamed_gates.append(g_out)
    # Compare delayed region [0 : n_samples - 40] against offline symmetric gate
    assert np.array_equal(np.array(streamed_gates, dtype=np.int8), sym_gate[: n_samples - 40])


@pytest.mark.parametrize("rate_hz", get_supported_consumer_rates())
def test_downsample_optical_zoh_consumer_rates(rate_hz: float) -> None:
    """Verify ZOH decimation onto 500 Hz EEG grid across 30, 60, 120, 200, 240, 500 Hz."""
    fs = 500.0
    n_samples = 2500  # 5 s
    t = np.arange(n_samples, dtype=np.float64) / fs
    opt_500 = np.column_stack([np.sin(2.0 * np.pi * 1.5 * t), np.cos(2.0 * np.pi * 0.7 * t)])
    gate_500 = np.zeros(n_samples, dtype=np.int8)
    gate_500[1000:1120] = 1

    synced = downsample_optical_zoh(
        opt_values_500hz=opt_500,
        target_rate_hz=rate_hz,
        fs_eeg=fs,
        gate_raw_500hz=gate_500,
        pad_ms=80.0,
        padding_mode="symmetric",
    )
    assert synced.opt_ref.shape == (n_samples, 2)
    assert synced.gate.shape == (n_samples,)
    assert synced.target_rate_hz == pytest.approx(rate_hz)
    assert np.all(np.isfinite(synced.opt_ref))
    assert set(np.unique(synced.gate)).issubset({0, 1})
    assert np.sum(synced.gate == 1) >= 80  # Blink + padding captured at every consumer rate

    if abs(rate_hz - fs) < 1e-9:
        assert np.allclose(synced.opt_ref, opt_500)


def test_optical_nan_and_confidence_dropout_guard() -> None:
    """Verify NaNs/Infs/low-confidence dropouts never leak into r(t) and trigger cautious gate."""
    fs = 500.0
    n_samples = 500
    eeg_ts = np.arange(n_samples, dtype=np.float64) / fs
    opt_ts = np.arange(0.0, 1.0, 1.0 / 100.0, dtype=np.float64)  # 100 Hz
    opt_vals = np.column_stack([np.linspace(1.0, 2.0, opt_ts.size), np.linspace(-1.0, -2.0, opt_ts.size)])
    conf = np.ones(opt_ts.size, dtype=np.float64)

    # Inject NaN, Inf, and low confidence dropouts
    opt_vals[20:24, 0] = np.nan
    opt_vals[40, 1] = np.inf
    conf[60:63] = 0.2

    synced = align_optical_to_eeg_zoh(
        eeg_timestamps=eeg_ts,
        opt_timestamps=opt_ts,
        opt_values=opt_vals,
        confidence=conf,
        confidence_threshold=0.6,
        pad_ms=0.0,
        fs_eeg=fs,
        trigger_gate_on_dropout=True,
    )

    assert np.all(np.isfinite(synced.opt_ref))
    # During NaN window [0.20, 0.24) s, last valid optical sample (index 19) must be held verbatim
    nan_win = (eeg_ts >= 0.20) & (eeg_ts < 0.24)
    assert np.allclose(synced.opt_ref[nan_win], opt_vals[19])
    assert np.all(synced.gate_raw[nan_win] == 1)
    assert np.all(synced.dropout_mask[nan_win])

    # Low-confidence window [0.60, 0.63) s must also trigger cautious gate and hold last reliable sample
    low_win = (eeg_ts >= 0.60) & (eeg_ts < 0.63)
    assert np.allclose(synced.opt_ref[low_win], opt_vals[59])
    assert np.all(synced.gate_raw[low_win] == 1)


# ---------------------------------------------------------------------------
# 2. Shared Front-End, OG-RLS Invariants, and Four-Way Baseline Tests
# ---------------------------------------------------------------------------


def test_shared_eeg_frontend_filtering_and_stateful_streaming() -> None:
    """Verify 50 Hz notch attenuation, 10 Hz alpha preservation, and chunked streaming identity."""
    fs = 500.0
    t = np.arange(5000, dtype=np.float64) / fs  # 10 s
    sig_10hz = 15.0 * np.sin(2.0 * np.pi * 10.0 * t)
    sig_50hz = 20.0 * np.sin(2.0 * np.pi * 50.0 * t)
    eeg = np.column_stack([sig_10hz + sig_50hz, sig_10hz, sig_50hz])

    fe_batch = SharedEEGFrontEnd(fs=fs)
    out_batch = fe_batch.process(eeg, reset=True)

    # Chunked streaming must match batch output to floating-point precision
    fe_stream = SharedEEGFrontEnd(fs=fs)
    chunks = [fe_stream.process(eeg[i : i + 250]) for i in range(0, eeg.shape[0], 250)]
    out_stream = np.vstack(chunks)
    assert np.max(np.abs(out_batch - out_stream)) < 1e-12
    assert out_batch.shape == eeg.shape
    assert np.all(np.isfinite(out_batch))

    # Steady-state (after 2 s warmup): 50 Hz strongly attenuated, 10 Hz preserved
    rms_50_in = float(np.sqrt(np.mean(eeg[1000:, 2] ** 2)))
    rms_50_out = float(np.sqrt(np.mean(out_batch[1000:, 2] ** 2)))
    atten_50_db = 20.0 * np.log10(rms_50_in / max(rms_50_out, 1e-12))
    assert atten_50_db > 25.0

    rms_10_in = float(np.sqrt(np.mean(eeg[1000:, 1] ** 2)))
    rms_10_out = float(np.sqrt(np.mean(out_batch[1000:, 1] ** 2)))
    assert abs(rms_10_out / rms_10_in - 1.0) < 0.05


def test_og_rls_exact_zero_fixation_distortion_and_state_freeze() -> None:
    """Hard Invariant: Gate == 0 freezes (W, P) bit-for-bit and yields exact 0.0% distortion."""
    rng = np.random.default_rng(123)
    n_samples, n_ch, ref_dim = 4000, 64, 4
    eeg = rng.normal(0.0, 12.0, size=(n_samples, n_ch))
    opt_ref = rng.normal(0.0, 1.0, size=(n_samples, ref_dim))
    opt_ref[:, -1] = 1.0

    gate = np.zeros(n_samples, dtype=np.int8)
    gate[500:750] = 1
    gate[2000:2300] = 1

    # Reject lambda outside [0.98, 0.999]
    with pytest.raises(ValueError):
        StatefulOpticalGatedRLS(n_channels=64, ref_dim=4, lambda_factor=0.95)
    with pytest.raises(ValueError):
        StatefulOpticalGatedRLS(n_channels=64, ref_dim=4, lambda_factor=1.0)

    rls = StatefulOpticalGatedRLS(n_channels=n_ch, ref_dim=ref_dim, lambda_factor=0.995, eps=1e-2)
    cleaned = rls.process(eeg, opt_ref, gate)

    assert cleaned.shape == eeg.shape
    assert np.all(np.isfinite(cleaned))

    fix_mask = gate == 0
    diff_fix = cleaned[fix_mask] - eeg[fix_mask]
    max_abs_err = float(np.max(np.abs(diff_fix)))
    rmse_fix = float(np.sqrt(np.mean(diff_fix**2)))
    assert max_abs_err == 0.0
    assert rmse_fix == 0.0

    # Pearson correlation across all 64 channels on fixation samples must be exact 1.0
    for ch in range(n_ch):
        rho = float(np.corrcoef(cleaned[fix_mask, ch], eeg[fix_mask, ch])[0, 1])
        assert rho == pytest.approx(1.0, abs=1e-15)

    # Verify bit-for-bit state freeze during Gate == 0 and step() == process() identity
    rls_step = StatefulOpticalGatedRLS(n_channels=n_ch, ref_dim=ref_dim, lambda_factor=0.995, eps=1e-2)
    out_step = np.empty_like(eeg)
    for t in range(n_samples):
        if t == 800:
            w_before, p_before = rls_step.get_state()
        out_step[t] = rls_step.step(eeg[t], opt_ref[t], int(gate[t]))
        if t == 1999:
            w_after, p_after = rls_step.get_state()
            assert np.array_equal(w_before, w_after)
            assert np.array_equal(p_before, p_after)

    assert np.array_equal(cleaned, out_step)
    assert np.array_equal(rls.W, rls_step.W)
    assert np.array_equal(rls.P, rls_step.P)

    # Verify P(t) exact symmetry and strict positive-definiteness
    assert float(np.max(np.abs(rls.P - rls.P.T))) == 0.0
    eigvals = np.linalg.eigvalsh(rls.P)
    assert float(np.min(eigvals)) > 0.0


def test_og_rls_and_baselines_on_semi_synthetic_ground_truth() -> None:
    """Verify OG-RLS blink suppression, 0.0% fixation distortion, and all 4 baselines NaN-free."""
    ds = generate_semi_synthetic_benchmark(duration_sec=20.0, fs=500.0, seed=7, include_line_noise_50hz=False)
    fe_clean = SharedEEGFrontEnd(fs=ds.fs)
    fe_cont = SharedEEGFrontEnd(fs=ds.fs)
    clean_cond = fe_clean.process(ds.clean_eeg, reset=True)
    raw_cond = fe_cont.process(ds.contaminated_eeg, reset=True)

    gate, _ = pad_blink_gate(ds.gate_raw, pad_ms=80.0, fs_eeg=ds.fs, mode="symmetric")
    blink_mask = gate == 1
    fix_mask = gate == 0
    fp_idx = list(FRONTAL_INDICES_64[:3])

    # 1. Raw Control
    raw_out = RawControlBaseline().process(raw_cond)
    # 2. Always-On RLS (optical) & vEOG Linear Regression
    opt_cond = fe_cont.condition_optical_reference(ds.opt_ref, include_raw=True, include_bias=True)
    always_on_out = AlwaysOnRLSBaseline(n_channels=64, ref_dim=opt_cond.shape[1]).process(raw_cond, opt_cond)
    veog_out = VEOGLinearRegressionBaseline(frontal_indices=(0, 1), posterior_indices=(60, 62)).process(raw_cond)
    # 3. Online Sliding-Window FastICA
    ica_out = OnlineSlidingWindowFastICA(fs=ds.fs, window_sec=4.0, step_sec=1.0, random_state=42).process(raw_cond, gate)
    # 4. Proposed Optical-Gated RLS (both raw optical reference & front-end phase-conditioned optical reference)
    og_rls_raw_opt = StatefulOpticalGatedRLS(n_channels=64, ref_dim=ds.opt_ref.shape[1], lambda_factor=0.995, eps=1e-2)
    og_out_raw_opt = og_rls_raw_opt.process(raw_cond, ds.opt_ref, gate)
    og_rls = StatefulOpticalGatedRLS(n_channels=64, ref_dim=opt_cond.shape[1], lambda_factor=0.995, eps=1e-2)
    og_out = og_rls.process(raw_cond, opt_cond, gate)

    for name, arr in (
        ("raw", raw_out),
        ("always_on", always_on_out),
        ("veog", veog_out),
        ("fastica", ica_out),
        ("og_rls_raw_opt", og_out_raw_opt),
        ("og_rls", og_out),
    ):
        assert arr.shape == raw_cond.shape, f"{name} shape mismatch"
        assert np.all(np.isfinite(arr)), f"{name} produced NaN/Inf"

    # Prefrontal blink RMSE: OG-RLS achieves strong attenuation vs uncleaned raw
    raw_blink_rmse = float(np.sqrt(np.mean((raw_out[blink_mask][:, fp_idx] - clean_cond[blink_mask][:, fp_idx]) ** 2)))
    og_raw_opt_rmse = float(np.sqrt(np.mean((og_out_raw_opt[blink_mask][:, fp_idx] - clean_cond[blink_mask][:, fp_idx]) ** 2)))
    og_blink_rmse = float(np.sqrt(np.mean((og_out[blink_mask][:, fp_idx] - clean_cond[blink_mask][:, fp_idx]) ** 2)))
    atten_raw_opt_db = 20.0 * np.log10(raw_blink_rmse / max(og_raw_opt_rmse, 1e-12))
    atten_db = 20.0 * np.log10(raw_blink_rmse / max(og_blink_rmse, 1e-12))
    assert atten_raw_opt_db > 6.0
    assert og_blink_rmse < 0.25 * raw_blink_rmse
    assert atten_db > 14.0

    # Fixation distortion relative to front-end-conditioned raw:
    # OG-RLS == EXACT 0.0, while Always-On RLS and vEOG Regression exhibit non-zero fixation leakage
    og_fix_dist = float(np.max(np.abs(og_out[fix_mask] - raw_cond[fix_mask])))
    og_raw_opt_fix_dist = float(np.max(np.abs(og_out_raw_opt[fix_mask] - raw_cond[fix_mask])))
    always_fix_rmse = float(np.sqrt(np.mean((always_on_out[fix_mask] - raw_cond[fix_mask]) ** 2)))
    veog_fix_rmse = float(np.sqrt(np.mean((veog_out[fix_mask] - raw_cond[fix_mask]) ** 2)))
    assert og_fix_dist == 0.0
    assert og_raw_opt_fix_dist == 0.0
    assert always_fix_rmse > 0.0
    assert veog_fix_rmse > 0.5  # Bidirectional cortical leakage on prefrontal channels

    # P(t) SPD & symmetry
    assert float(np.max(np.abs(og_rls.P - og_rls.P.T))) == 0.0
    assert float(np.min(np.linalg.eigvalsh(og_rls.P))) > 0.0


def test_online_fastica_degenerate_input_nan_free_fallback() -> None:
    """Verify OnlineSlidingWindowFastICA handles constant/rank-deficient inputs without NaNs."""
    zeros = np.zeros((1000, 16), dtype=np.float64)
    ica = OnlineSlidingWindowFastICA(fs=500.0, window_sec=1.0, step_sec=0.5, n_components=8, random_state=42)
    out = ica.process(zeros)
    assert out.shape == zeros.shape
    assert np.all(np.isfinite(out))
    assert np.array_equal(out, zeros)


# ---------------------------------------------------------------------------
# 3. Semi-Synthetic Benchmark Tests
# ---------------------------------------------------------------------------


def test_semi_synthetic_determinism_spatial_gradient_and_spectrum() -> None:
    """Verify deterministic generation, realistic frontal>occipital gradient, and 1/f + alpha."""
    ds1 = generate_semi_synthetic_benchmark(duration_sec=20.0, fs=500.0, seed=101, include_line_noise_50hz=False)
    ds2 = generate_semi_synthetic_benchmark(duration_sec=20.0, fs=500.0, seed=101, include_line_noise_50hz=False)
    ds3 = generate_semi_synthetic_benchmark(duration_sec=20.0, fs=500.0, seed=202, include_line_noise_50hz=False)

    assert np.array_equal(ds1.clean_eeg, ds2.clean_eeg)
    assert np.array_equal(ds1.ocular_artifact, ds2.ocular_artifact)
    assert np.array_equal(ds1.opt_ref, ds2.opt_ref)
    assert np.array_equal(ds1.gate_raw, ds2.gate_raw)
    assert not np.array_equal(ds1.clean_eeg, ds3.clean_eeg)

    # Canonical 64-channel montage
    assert len(ds1.channel_names) == 64
    assert len(set(ds1.channel_names)) == 64
    assert ds1.channel_names == MONTAGE_64_10_10
    for ch in ("Fp1", "Fp2", "AF7", "AF8", "Cz", "O1", "Oz", "O2"):
        assert ch in ds1.channel_names

    # Realistic prefrontal amplitude (80-180 uV) and strong frontal > occipital gradient
    fp_peak = float(np.max(np.abs(ds1.ocular_artifact[:, list(FRONTAL_INDICES_64[:3])])))
    occ_peak = float(np.max(np.abs(ds1.ocular_artifact[:, list(OCCIPITAL_INDICES_64[:3])])))
    assert 80.0 <= fp_peak <= 220.0
    assert fp_peak > 5.0 * occ_peak

    # Clean spectral structure: 1/f rolloff (low freq > gamma) & occipital Alpha > frontal Alpha
    freqs, psd = welch(ds1.clean_eeg, fs=ds1.fs, nperseg=1024, axis=0)
    delta_pow = float(np.mean(psd[(freqs >= 1.0) & (freqs <= 4.0)]))
    gamma_pow = float(np.mean(psd[(freqs >= 30.0) & (freqs <= 44.0)]))
    assert delta_pow > 3.0 * gamma_pow

    alpha_mask = (freqs >= 8.0) & (freqs <= 13.0)
    occ_alpha = float(np.mean(psd[alpha_mask][:, list(OCCIPITAL_INDICES_64[:3])]))
    fp_alpha = float(np.mean(psd[alpha_mask][:, list(FRONTAL_INDICES_64[:3])]))
    assert occ_alpha > 1.5 * fp_alpha


# ---------------------------------------------------------------------------
# 4. EEGEyeNet Offline Parser & Local Provenance Subset Tests
# ---------------------------------------------------------------------------


def test_eegeyenet_loader_offline_mat_roundtrip(tmp_path: Path) -> None:
    """Verify EEGEyeNet sEEG .mat parser offline on a synthetic minimal EEGLAB struct."""
    rng = np.random.default_rng(77)
    n_pnts = 2500
    n_ch = 133
    data = rng.normal(0.0, 10.0, size=(n_ch, n_pnts))

    # Populate EyeLink channels at indices 129..132 with leading/trailing TIME==0 trim zones
    time_vec = np.arange(n_pnts, dtype=np.float64) * 2.0 + 1000.0
    time_vec[:100] = 0.0
    time_vec[-50:] = 0.0
    gaze_x = 500.0 + 20.0 * np.sin(np.linspace(0, 10, n_pnts))
    gaze_y = 400.0 + 15.0 * np.cos(np.linspace(0, 8, n_pnts))
    pupil = np.full(n_pnts, 1500.0, dtype=np.float64)
    # Inject two optical pupil-dropout blinks at samples [600:660] and [1400:1470]
    pupil[600:660] = 0.0
    gaze_x[600:660] = 0.0
    gaze_y[600:660] = 0.0
    pupil[1400:1470] = 0.0

    data[129] = time_vec
    data[130] = gaze_x
    data[131] = gaze_y
    data[132] = pupil

    labels = [f"E{i}" for i in range(1, 129)] + ["Cz", "TIME", "L-GAZE-X", "L-GAZE-Y", "L-AREA"]
    chanlocs = np.array([(lbl,) for lbl in labels], dtype=[("labels", object)])
    events = np.array(
        [("L_blink", 601, 60), ("L_blink", 1401, 70)],
        dtype=[("type", object), ("latency", float), ("duration", float)],
    )
    seeg = {"data": data, "srate": 500.0, "chanlocs": chanlocs, "event": events}
    mat_path = tmp_path / "SUB01_TEST_EEG.mat"
    scipy.io.savemat(str(mat_path), {"sEEG": seeg})

    rec = load_eegeyenet_recording(mat_path, trim_to_valid_et_span=True)
    assert rec.subject_id == "SUB01"
    assert rec.fs == 500.0
    assert rec.eeg.shape == (n_pnts - 150, 64)
    assert rec.opt_ref.shape == (n_pnts - 150, 4)
    assert rec.egi_source_indices == EGI129_TO_64_INDICES
    assert np.all(np.isfinite(rec.eeg))
    assert np.all(np.isfinite(rec.opt_ref))
    assert len(rec.blink_events) == 2
    assert int(np.sum(rec.gate_raw == 1)) >= 130


@pytest.mark.skip(reason="Requires local EEGEyeNet .mat dataset download (not bundled in public repo)")
def test_eegeyenet_local_subset_and_provenance_verified() -> None:
    """Verify the real downloaded 20-30 subject EEGEyeNet subset and provenance JSON offline."""
    assert PROVENANCE_PATH.is_file(), f"Missing provenance file: {PROVENANCE_PATH}"
    prov = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))

    summary = prov["summary"]
    recordings = prov["recordings"]
    assert 20 <= summary["n_recordings"] <= 30
    assert summary["n_recordings"] == len(recordings)
    assert summary["n_unique_subjects"] >= 20
    assert summary["sampling_rate_hz"] == 500.0
    assert summary["mapped_eeg_channels"] == 64
    assert summary["total_eyelink_blinks"] > 100

    # Verify every file listed in provenance exists locally under data/eegeyenet/ with matching size & SHA-256
    for rec_info in recordings:
        fpath = EEGEYENET_DIR / rec_info["filename"]
        assert fpath.is_file(), f"Missing downloaded EEGEyeNet file: {fpath}"
        assert fpath.stat().st_size == rec_info["size_bytes"]
        assert sha256_file(fpath) == rec_info["sha256"]

    # Spot-load the first real EEGEyeNet subject offline and verify OG-RLS zero-distortion invariant on real data
    first_path = EEGEYENET_DIR / recordings[0]["filename"]
    real_rec = load_eegeyenet_recording(first_path, trim_to_valid_et_span=True, max_duration_sec=30.0)
    assert real_rec.fs == 500.0
    assert real_rec.eeg.shape[1] == 64
    assert real_rec.opt_ref.shape == (real_rec.eeg.shape[0], 4)
    assert np.all(np.isfinite(real_rec.opt_ref))

    fe = SharedEEGFrontEnd(fs=real_rec.fs)
    raw_cond = fe.process(real_rec.eeg, reset=True)
    gate, _ = pad_blink_gate(real_rec.gate_raw, pad_ms=80.0, fs_eeg=real_rec.fs, mode="symmetric")
    rls = StatefulOpticalGatedRLS(n_channels=64, ref_dim=real_rec.opt_ref.shape[1], lambda_factor=0.995)
    cleaned = rls.process(raw_cond, real_rec.opt_ref, gate)

    assert cleaned.shape == raw_cond.shape
    assert np.all(np.isfinite(cleaned))
    fix_mask = gate == 0
    assert np.any(fix_mask)
    assert float(np.max(np.abs(cleaned[fix_mask] - raw_cond[fix_mask]))) == 0.0
