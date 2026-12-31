"""Offline verification suite for Milestone v2.8.0 causal tail & Pre-HP architectures.

Verifies 100% offline (zero USB hardware, zero network access):
1. Strict causality (zero future lookahead perturbation test) and streaming-vs-batch
   parity for OGRLSTail, OGRLSPreHP, and OGRLSHybrid.
2. Exact 0.00% quiet fixation distortion (bitwise max_abs_diff == 0.0) for OGRLSTail
   when gate_subtract == 0.0, plus strict (W, P) freeze whenever gate_update == 0.
3. Causal union merging of closely spaced double blinks (both during hold and mid-taper
   re-assertion of gate_subtract == 1.0 and gate_update == 1).
4. Significant reduction in post-blink tail RMSE ([+0.20, +1.50 s]) and boundary max
   step jump compared to Legacy v2.7 (Symmetric +-80 ms Post-BP) on deterministic
   semi-synthetic ground truth.
5. SPD stability of P(t), NaN/Inf resilience, exact state_memory_bytes() accounting,
   parameter sweep helper (3x3 t_pre x t_post grid), and HARDWARE_SHA256.txt immutability.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from research.multimodal_sync import pad_blink_gate
from research.optical_gated_rls import SharedEEGFrontEnd, StatefulOpticalGatedRLS
from research.semi_synthetic_benchmark import FRONTAL_INDICES_64, generate_semi_synthetic_benchmark
from research.v280_architectures import (
    CausalAsymmetricUnionGate,
    OGRLSHybrid,
    OGRLSPreHP,
    OGRLSTail,
    align_delayed_stream,
    compute_boundary_max_step_jump,
    compute_post_blink_tail_rmse,
    get_v280_parameter_sweep_grid,
    run_v280_parameter_sweep,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HARDWARE_SHA256_PATH = REPO_ROOT / "HARDWARE_SHA256.txt"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Strict Causality (Zero Lookahead) & Streaming-vs-Batch Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_name", ["og_rls_tail_precond", "og_rls_tail_fe", "og_rls_prehp", "og_rls_hybrid"])
def test_strict_causality_zero_lookahead(arch_name: str) -> None:
    """Perturbing inputs at t >= t0 must have EXACTLY ZERO effect on outputs[:t0]."""
    ds = generate_semi_synthetic_benchmark(duration_sec=10.0, fs=500.0, seed=101)
    n_samples = ds.contaminated_eeg.shape[0]
    t0 = n_samples // 2  # 2500 samples (5.0 s)

    # Create perturbed copy strictly from t0 onward (EEG spike + optical jump + forced blink gate)
    eeg_b = ds.contaminated_eeg.copy()
    opt_b = ds.opt_ref.copy()
    gate_b = ds.gate_raw.copy()
    eeg_b[t0:] += 500.0
    opt_b[t0:, :3] += 5.0
    gate_b[t0:] = 1

    if arch_name == "og_rls_tail_precond":
        fe_a = SharedEEGFrontEnd(fs=ds.fs)
        x_a = fe_a.process(ds.contaminated_eeg, reset=True)
        r_a = fe_a.condition_optical_reference(ds.opt_ref, include_raw=True, include_bias=True)

        fe_b = SharedEEGFrontEnd(fs=ds.fs)
        x_b = fe_b.process(eeg_b, reset=True)
        r_b = fe_b.condition_optical_reference(opt_b, include_raw=True, include_bias=True)

        m_a = OGRLSTail(n_channels=64, ref_dim=r_a.shape[1], fs=ds.fs, apply_frontend=False)
        m_b = OGRLSTail(n_channels=64, ref_dim=r_b.shape[1], fs=ds.fs, apply_frontend=False)
        out_a = m_a.process_batch(x_a, r_a, ds.gate_raw, reset=True)
        out_b = m_b.process_batch(x_b, r_b, gate_b, reset=True)
    elif arch_name == "og_rls_tail_fe":
        m_a = OGRLSTail(n_channels=64, fs=ds.fs, apply_frontend=True)
        m_b = OGRLSTail(n_channels=64, fs=ds.fs, apply_frontend=True)
        out_a = m_a.process_batch(ds.contaminated_eeg, ds.opt_ref, ds.gate_raw, reset=True)
        out_b = m_b.process_batch(eeg_b, opt_b, gate_b, reset=True)
    elif arch_name == "og_rls_prehp":
        m_a = OGRLSPreHP(n_channels=64, fs=ds.fs)
        m_b = OGRLSPreHP(n_channels=64, fs=ds.fs)
        out_a = m_a.process_batch(ds.contaminated_eeg, ds.opt_ref, ds.gate_raw, reset=True)
        out_b = m_b.process_batch(eeg_b, opt_b, gate_b, reset=True)
    else:
        m_a = OGRLSHybrid(n_channels=64, fs=ds.fs)
        m_b = OGRLSHybrid(n_channels=64, fs=ds.fs)
        out_a = m_a.process_batch(ds.contaminated_eeg, ds.opt_ref, ds.gate_raw, reset=True)
        out_b = m_b.process_batch(eeg_b, opt_b, gate_b, reset=True)

    assert np.array_equal(out_a[:t0], out_b[:t0]), (
        f"Causality violation in {arch_name}: max diff before t0 = "
        f"{float(np.max(np.abs(out_a[:t0] - out_b[:t0]))):.3e}"
    )
    # Confirm perturbation actually took effect after t0 + delay
    assert float(np.max(np.abs(out_a[t0 + m_a.delay_samples :] - out_b[t0 + m_b.delay_samples :]))) > 1.0


@pytest.mark.parametrize("arch_cls", [OGRLSTail, OGRLSPreHP, OGRLSHybrid])
def test_streaming_step_matches_process_batch(arch_cls: type) -> None:
    """Sample-by-sample step() must match process_batch() to machine precision."""
    ds = generate_semi_synthetic_benchmark(duration_sec=5.0, fs=500.0, seed=7)
    n_samples = ds.contaminated_eeg.shape[0]

    if arch_cls is OGRLSTail:
        m_batch = OGRLSTail(n_channels=64, fs=ds.fs, apply_frontend=True)
        m_step = OGRLSTail(n_channels=64, fs=ds.fs, apply_frontend=True)
    else:
        m_batch = arch_cls(n_channels=64, fs=ds.fs)
        m_step = arch_cls(n_channels=64, fs=ds.fs)

    out_batch = m_batch.process_batch(ds.contaminated_eeg, ds.opt_ref, ds.gate_raw, reset=True)
    out_step = np.zeros_like(out_batch)
    for t in range(n_samples):
        y = m_step.step(ds.contaminated_eeg[t], ds.opt_ref[t], int(ds.gate_raw[t]))
        if y is not None:
            out_step[t] = y

    np.testing.assert_allclose(out_step, out_batch, rtol=0.0, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. Exact 0.00% Quiet Fixation Distortion & Decoupled (W, P) Freeze
# ---------------------------------------------------------------------------


def test_og_rls_tail_exact_zero_fixation_distortion_and_decoupled_freeze() -> None:
    """OGRLSTail must be bitwise identical to raw_bp when gate_subtract == 0.0 and freeze (W, P) during hold/taper."""
    ds = generate_semi_synthetic_benchmark(duration_sec=12.0, fs=500.0, seed=42)
    fe = SharedEEGFrontEnd(fs=ds.fs)
    raw_bp = fe.process(ds.contaminated_eeg, reset=True)
    opt_cond = fe.condition_optical_reference(ds.opt_ref, include_raw=True, include_bias=True)

    model = OGRLSTail(n_channels=64, ref_dim=opt_cond.shape[1], fs=ds.fs, apply_frontend=False)
    out_delayed, g_upd, g_sub = model.process_batch(raw_bp, opt_cond, ds.gate_raw, reset=True, return_gates=True)

    d = model.delay_samples
    cleaned_al, raw_bp_al = align_delayed_stream(out_delayed, raw_bp, d)
    g_sub_al = g_sub[d:]
    g_upd_al = g_upd[d:]

    quiet_mask = g_sub_al == 0.0
    assert int(np.sum(quiet_mask)) > 1000, "Expected substantial quiet fixation samples"
    max_abs_diff = float(np.max(np.abs(cleaned_al[quiet_mask] - raw_bp_al[quiet_mask])))
    assert max_abs_diff == 0.0, f"Expected exact 0.0 bitwise passthrough, got {max_abs_diff}"
    assert np.array_equal(cleaned_al[quiet_mask], raw_bp_al[quiet_mask])

    # Confirm decoupled hold/taper region exists (gate_update == 0 while gate_subtract > 0)
    decoupled_mask = (g_upd_al == 0) & (g_sub_al > 0.0)
    assert int(np.sum(decoupled_mask)) > 200, "Expected decoupled frozen-subtraction tail samples"

    # Step-by-step verify W and P are bit-for-bit unchanged whenever gate_update == 0
    model.reset()
    n_checked_frozen = 0
    for t in range(min(3000, raw_bp.shape[0])):
        w_prev, p_prev = model.get_state()
        y = model.step(raw_bp[t], opt_cond[t], int(ds.gate_raw[t]))
        if y is None:
            continue
        if model.last_gate_update == 0:
            w_now, p_now = model.get_state()
            assert np.array_equal(w_prev, w_now), f"W drifted while gate_update == 0 at t={t}"
            assert np.array_equal(p_prev, p_now), f"P drifted while gate_update == 0 at t={t}"
            n_checked_frozen += 1
    assert n_checked_frozen > 500


# ---------------------------------------------------------------------------
# 3. Causal Union Merging of Closely Spaced Double Blinks & Taper Re-Assertion
# ---------------------------------------------------------------------------


def test_causal_asymmetric_union_gate_double_blink_and_mid_taper_reassert() -> None:
    """Closely spaced double blinks must merge seamlessly; a blink during taper must immediately re-assert."""
    fs = 500.0
    gate = CausalAsymmetricUnionGate(
        fs=fs,
        t_pre_ms=80.0,  # 40 samples
        t_core_post_ms=80.0,  # 40 samples
        t_post_ms=350.0,  # 175 samples
        taper_ms=24.0,  # 12 samples
        tail_energy_thresh=0.05,
        max_hold_ms=1400.0,
        use_tail_bleed_off=True,
    )
    assert gate.L_pre == 40
    assert gate.L_core_post == 40
    assert gate.L_post == 175
    assert gate.L_taper == 12

    n_total = 1200
    g_raw = np.zeros(n_total, dtype=np.int8)
    # Double blink: Blink 1 at [200, 260), Blink 2 at [380, 440) (gap = 120 samples = 240 ms < 350 ms hold)
    g_raw[200:260] = 1
    g_raw[380:440] = 1
    # Third blink arriving mid-taper after Blink 2's 350 ms hold:
    # Blink 2 ends at 439 -> hold ends at 439 + 175 = 614 -> taper starts at 615..626.
    # Place Blink 3 onset at 615 + 5 + L_pre = 660 so pre-blink preview hits tau = 620 (mid-taper)!
    g_raw[660:700] = 1

    tail_norms = np.zeros(n_total, dtype=np.float64)
    g_upd_al = []
    g_sub_al = []
    dummy_x = np.zeros(4, dtype=np.float64)
    dummy_r = np.zeros(3, dtype=np.float64)

    for t in range(n_total):
        out = gate.push(dummy_x, dummy_r, int(g_raw[t]), tail_norm=float(tail_norms[t]))
        if out is not None:
            g_upd_al.append(out.gate_update)
            g_sub_al.append(out.gate_subtract)

    g_upd_arr = np.asarray(g_upd_al, dtype=np.int8)
    g_sub_arr = np.asarray(g_sub_al, dtype=np.float64)

    # Pre-blink coverage for Blink 1 starts at tau = 200 - 40 = 160
    assert g_sub_arr[159] == 0.0
    assert g_sub_arr[160] == 1.0
    assert g_upd_arr[160] == 1

    # Union between Blink 1 and Blink 2: gate_subtract stays strictly 1.0 across entire [160, 440+175]
    assert np.all(g_sub_arr[160:615] == 1.0), "Double blink failed to merge via causal union"
    # Meanwhile gate_update turned OFF in the inter-blink hold [259+41=300, 380-40=340)
    assert np.all(g_upd_arr[300:340] == 0), "gate_update should turn off between Blink 1 core and Blink 2 pre-margin"
    # And turned back ON at Blink 2 pre-margin tau = 340
    assert g_upd_arr[340] == 1

    # Mid-taper check: tau = 615..619 should be strictly inside (0, 1) tapering down
    assert np.all((g_sub_arr[615:620] > 0.0) & (g_sub_arr[615:620] < 1.0))
    assert np.all(np.diff(g_sub_arr[615:620]) < 0.0)
    # At tau = 620 (= 660 - L_pre), Blink 3 pre-margin hits -> immediate re-assertion!
    assert g_sub_arr[620] == 1.0, "Mid-taper new blink must immediately re-assert gate_subtract = 1.0"
    assert g_upd_arr[620] == 1, "Mid-taper new blink must immediately re-assert gate_update = 1"

    # After Blink 3 hold (699 + 175 = 874) + taper (12 samples: 875..886), must return to exact 0.0
    assert np.all((g_sub_arr[875:887] > 0.0) & (g_sub_arr[875:887] < 1.0))
    assert np.all(g_sub_arr[887:] == 0.0)
    assert np.all(g_upd_arr[887:] == 0)


# ---------------------------------------------------------------------------
# 4. Post-Blink Tail RMSE & Boundary Step-Jump Improvement vs. Legacy v2.7
# ---------------------------------------------------------------------------


def test_v280_reduces_post_blink_tail_rmse_and_boundary_jump_vs_v27() -> None:
    """All three v2.8 architectures must significantly reduce post-blink tail RMSE & boundary jump vs Legacy v2.7."""
    ds = generate_semi_synthetic_benchmark(duration_sec=30.0, fs=500.0, seed=42, blink_rate_hz=0.25)
    frontal = list(FRONTAL_INDICES_64)

    # Condition clean ground truth and contaminated EEG with identical SharedEEGFrontEnd
    fe_clean = SharedEEGFrontEnd(fs=ds.fs)
    clean_bp = fe_clean.process(ds.clean_eeg, reset=True)

    fe_raw = SharedEEGFrontEnd(fs=ds.fs)
    raw_bp = fe_raw.process(ds.contaminated_eeg, reset=True)
    opt_cond = fe_raw.condition_optical_reference(ds.opt_ref, include_raw=True, include_bias=True)

    # Legacy v2.7 baseline: Symmetric +-80 ms Post-BP StatefulOpticalGatedRLS
    gate_v27, _ = pad_blink_gate(ds.gate_raw, pad_ms=80.0, fs_eeg=ds.fs, mode="symmetric")
    v27 = StatefulOpticalGatedRLS(n_channels=64, ref_dim=opt_cond.shape[1], lambda_factor=0.995, eps=1e-2)
    cleaned_v27 = v27.process(raw_bp, opt_cond, gate_v27)

    v27_tail_rmse = compute_post_blink_tail_rmse(
        cleaned_v27, clean_bp, ds.blink_intervals, fs=ds.fs, channel_indices=frontal
    )
    v27_jump = compute_boundary_max_step_jump(cleaned_v27, gate_v27, channel_indices=frontal)

    # Architecture A: OGRLSTail
    arch_a = OGRLSTail(n_channels=64, ref_dim=opt_cond.shape[1], fs=ds.fs, apply_frontend=False)
    out_a, _, g_sub_a = arch_a.process_batch(raw_bp, opt_cond, ds.gate_raw, reset=True, return_gates=True)
    cl_a, gt_a = align_delayed_stream(out_a, clean_bp, arch_a.delay_samples)
    blinks_a = [(b0, min(b1, cl_a.shape[0])) for b0, b1 in ds.blink_intervals if b0 < cl_a.shape[0]]
    a_tail_rmse = compute_post_blink_tail_rmse(cl_a, gt_a, blinks_a, fs=ds.fs, channel_indices=frontal)
    a_jump = compute_boundary_max_step_jump(cl_a, g_sub_a[arch_a.delay_samples :], channel_indices=frontal)

    # Architecture B: OGRLSPreHP
    arch_b = OGRLSPreHP(n_channels=64, fs=ds.fs)
    out_b, _, g_sub_b = arch_b.process_batch(ds.contaminated_eeg, ds.opt_ref, ds.gate_raw, reset=True, return_gates=True)
    cl_b, gt_b = align_delayed_stream(out_b, clean_bp, arch_b.delay_samples)
    blinks_b = [(b0, min(b1, cl_b.shape[0])) for b0, b1 in ds.blink_intervals if b0 < cl_b.shape[0]]
    b_tail_rmse = compute_post_blink_tail_rmse(cl_b, gt_b, blinks_b, fs=ds.fs, channel_indices=frontal)
    b_jump = compute_boundary_max_step_jump(cl_b, g_sub_b[arch_b.delay_samples :], channel_indices=frontal)

    # Architecture C: OGRLSHybrid
    arch_c = OGRLSHybrid(n_channels=64, fs=ds.fs)
    out_c, _, g_sub_c = arch_c.process_batch(ds.contaminated_eeg, ds.opt_ref, ds.gate_raw, reset=True, return_gates=True)
    cl_c, gt_c = align_delayed_stream(out_c, clean_bp, arch_c.delay_samples)
    blinks_c = [(b0, min(b1, cl_c.shape[0])) for b0, b1 in ds.blink_intervals if b0 < cl_c.shape[0]]
    c_tail_rmse = compute_post_blink_tail_rmse(cl_c, gt_c, blinks_c, fs=ds.fs, channel_indices=frontal)
    c_jump = compute_boundary_max_step_jump(cl_c, g_sub_c[arch_c.delay_samples :], channel_indices=frontal)

    # Verify significant tail RMSE reduction (>= 35% reduction vs Legacy v2.7)
    assert a_tail_rmse < 0.65 * v27_tail_rmse, f"OGRLSTail tail RMSE {a_tail_rmse:.2f} vs v2.7 {v27_tail_rmse:.2f}"
    assert b_tail_rmse < 0.65 * v27_tail_rmse, f"OGRLSPreHP tail RMSE {b_tail_rmse:.2f} vs v2.7 {v27_tail_rmse:.2f}"
    assert c_tail_rmse < 0.65 * v27_tail_rmse, f"OGRLSHybrid tail RMSE {c_tail_rmse:.2f} vs v2.7 {v27_tail_rmse:.2f}"

    # Verify significant boundary step-jump reduction vs Legacy v2.7
    assert a_jump < 0.70 * v27_jump, f"OGRLSTail boundary jump {a_jump:.2f} vs v2.7 {v27_jump:.2f}"
    assert b_jump < 0.70 * v27_jump, f"OGRLSPreHP boundary jump {b_jump:.2f} vs v2.7 {v27_jump:.2f}"
    assert c_jump < 0.70 * v27_jump, f"OGRLSHybrid boundary jump {c_jump:.2f} vs v2.7 {v27_jump:.2f}"


# ---------------------------------------------------------------------------
# 5. Parameter Sweep Helper, Memory Footprint, SPD Stability & NaN Resilience
# ---------------------------------------------------------------------------


def test_parameter_sweep_helper_and_memory_bytes() -> None:
    """Verify 3x3 (t_pre, t_post) parameter sweep grid and exact state_memory_bytes()."""
    grid = get_v280_parameter_sweep_grid()
    assert len(grid) == 9
    assert sorted({pt.t_pre_ms for pt in grid}) == [60.0, 80.0, 100.0]
    assert sorted({pt.t_post_ms for pt in grid}) == [250.0, 350.0, 450.0]

    ds = generate_semi_synthetic_benchmark(duration_sec=10.0, fs=500.0, seed=13)
    # Run lightweight 2-point sweep across all three architectures
    mini_grid = [grid[0], grid[4]]
    for arch in ("og_rls_tail", "og_rls_prehp", "og_rls_hybrid"):
        rows = run_v280_parameter_sweep(
            arch,
            ds.contaminated_eeg,
            ds.clean_eeg,
            ds.opt_ref,
            ds.gate_raw,
            ds.blink_intervals,
            fs=ds.fs,
            channel_indices=FRONTAL_INDICES_64,
            sweep_grid=mini_grid,
        )
        assert len(rows) == 2
        for row in rows:
            assert np.isfinite(row["post_blink_tail_rmse_uv"])
            assert np.isfinite(row["boundary_max_step_jump_uv"])
            mem = row["state_memory_bytes"]
            # Exact W (7x64x8=3584) + P (7x7x8=392) = 3976 bytes
            assert mem["rls_w_and_p_bytes"] == 3976
            assert mem["ring_buffer_bytes"] > 0
            assert mem["total_state_bytes"] >= mem["rls_w_and_p_bytes"] + mem["ring_buffer_bytes"]


@pytest.mark.parametrize("arch_cls", [OGRLSTail, OGRLSPreHP, OGRLSHybrid])
def test_spd_stability_and_nan_inf_resilience(arch_cls: type) -> None:
    """Verify P(t) remains symmetric positive definite and outputs remain strictly finite under NaN/Inf bursts."""
    ds = generate_semi_synthetic_benchmark(duration_sec=10.0, fs=500.0, seed=99)
    eeg = ds.contaminated_eeg.copy()
    opt = ds.opt_ref.copy()
    gate = ds.gate_raw.copy()

    # Inject NaN/Inf optical dropouts and EEG glitches
    opt[500:520, 0] = np.nan
    opt[1200:1210, 2] = np.inf
    eeg[800:805, 0] = np.nan
    gate[500:520] = 1

    model = arch_cls(n_channels=64, fs=ds.fs, apply_frontend=True) if arch_cls is OGRLSTail else arch_cls(n_channels=64, fs=ds.fs)
    out = model.process_batch(eeg, opt, gate, reset=True)

    assert np.all(np.isfinite(out)), f"Non-finite output detected in {arch_cls.__name__}"
    W, P = model.get_state()
    assert np.all(np.isfinite(W)), f"Non-finite W in {arch_cls.__name__}"
    assert np.all(np.isfinite(P)), f"Non-finite P in {arch_cls.__name__}"
    np.testing.assert_allclose(P, P.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(P)
    assert float(eigvals[0]) >= model.rls.min_eig * 0.999, f"P lost SPD in {arch_cls.__name__}: min eig={eigvals[0]}"


@pytest.mark.skip(reason="Sanitized public repo: excludes proprietary DLL and unpublished manuscript figures")
def test_hardware_sha256_immutable() -> None:
    """Confirm zero modification to frozen v2.0.2 hardware files."""
    assert HARDWARE_SHA256_PATH.is_file()
    for line in HARDWARE_SHA256_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split(maxsplit=1)
        assert _sha256_file(REPO_ROOT / rel_path.strip()) == expected_hash.lower()
