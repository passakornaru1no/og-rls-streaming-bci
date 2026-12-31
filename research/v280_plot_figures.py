"""Generate 300-DPI IEEE Publication Figures for Milestone v2.8.0 (4 Figures: PDF + PNG).

Reads strictly from verified deterministic JSON outputs:
  - ``results/v280_exp1_metrics.json``
  - ``results/v280_exp2_metrics.json``
  - ``results/v280_exp3_ubm_metrics.json``
and deterministic semi-synthetic seed 100 (for Fig. 1 diagnostic waveform trace).

Produces both vector PDF and 300-DPI PNG outputs under ``paper/figures/``:
  1. ``paper/figures/fig1_v280_waveform_tail_diagnostic.{pdf,png}``
  2. ``paper/figures/fig2_v280_exp1_ablation.{pdf,png}``
  3. ``paper/figures/fig3_v280_exp2_rate_latency.{pdf,png}``
  4. ``paper/figures/fig4_v280_exp3_ubm_triregion.{pdf,png}``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from research.optical_gated_rls import SharedEEGFrontEnd
from research.semi_synthetic_benchmark import generate_semi_synthetic_benchmark
from research.v280_exp1_exp2_benchmark import (
    ALL_8_METHODS,
    EXP2_GATED_METHODS,
    EXP2_RATES_HZ,
    find_blink_peaks,
    run_all_8_pipelines,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP1_JSON = REPO_ROOT / "results" / "v280_exp1_metrics.json"
EXP2_JSON = REPO_ROOT / "results" / "v280_exp2_metrics.json"
EXP3_JSON = REPO_ROOT / "results" / "v280_exp3_ubm_metrics.json"
FIG_DIR = REPO_ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito extended palette
COLORS: Dict[str, str] = {
    "clean_gt": "#111111",
    "raw_bp": "#888888",
    "always_on_rls": "#E69F00",
    "veog_regression": "#CC79A7",
    "online_fastica": "#56B4E9",
    "og_rls_v27_legacy": "#D55E00",
    "og_rls_tail": "#0072B2",
    "og_rls_prehp": "#009E73",
    "og_rls_hybrid": "#6A3D9A",
}

SHORT_LABELS: Dict[str, str] = {
    "clean_gt": "Clean GT",
    "raw_bp": "Raw+BP",
    "always_on_rls": "Always-On RLS",
    "veog_regression": "vEOG Reg.",
    "online_fastica": "Online FastICA",
    "og_rls_v27_legacy": "v2.7 Legacy",
    "og_rls_tail": "OG-RLS-Tail",
    "og_rls_prehp": "OG-RLS-PreHP",
    "og_rls_hybrid": "OG-RLS-Hybrid",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> Tuple[Path, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# Figure 1: Extended-Horizon Waveform, Post-Blink Tail Error & Dual-Switch Gate
# ---------------------------------------------------------------------------


def generate_fig1_waveform_diagnostic() -> Tuple[Path, Path]:
    ds = generate_semi_synthetic_benchmark(
        duration_sec=45.0, fs=500.0, seed=100,
        blink_rate_hz=0.30, include_saccades=True, include_line_noise_50hz=True,
    )
    fe_clean = SharedEEGFrontEnd(fs=ds.fs)
    clean_bp_full = fe_clean.process(ds.clean_eeg, reset=True)
    run_res = run_all_8_pipelines(ds.contaminated_eeg, ds.opt_ref, ds.gate_raw, fs=ds.fs)

    n_eval = run_res["n_eval"]
    clean_bp = clean_bp_full[:n_eval]
    outputs = run_res["outputs"]
    gates = run_res["gate_traces"]
    g_upd = run_res["gate_update_traces"]

    peaks = find_blink_peaks(run_res["raw_bp"], ds.blink_intervals, n_limit=n_eval, frontal_idx=(0, 1))
    # Select a mid-recording isolated blink with >= 2.1 s before the next blink peak
    chosen_pk = peaks[min(4, len(peaks) - 1)]
    for i in range(2, len(peaks) - 1):
        pk = peaks[i]
        gap_prev = (pk - peaks[i - 1]) / ds.fs
        gap_next = (peaks[i + 1] - pk) / ds.fs
        if gap_prev >= 1.5 and gap_next >= 2.2 and pk >= int(1.0 * ds.fs) and pk + int(2.1 * ds.fs) < n_eval:
            chosen_pk = pk
            break

    s0 = chosen_pk - int(0.50 * ds.fs)
    s1 = chosen_pk + int(2.00 * ds.fs)
    t_rel = (np.arange(s0, s1) - chosen_pk) / ds.fs  # [-0.5 s, +2.0 s]

    # Zoomed tail window [+0.15 s, +2.00 s]
    z0 = chosen_pk + int(0.15 * ds.fs)
    z1 = s1
    t_tail = (np.arange(z0, z1) - chosen_pk) / ds.fs

    fp1 = 0  # Fp1 index

    fig = plt.figure(figsize=(7.6, 8.2))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.25, 1.15, 0.75], hspace=0.45)

    # Panel A: Extended-horizon [-0.5, +2.0 s] FP1 waveform
    ax_a = fig.add_subplot(gs[0])
    ax_a.axvspan(-0.15, 0.20, color="#FEE2E2", alpha=0.45, label="Blink Core [-0.15, +0.20 s]")
    ax_a.axvspan(0.20, 1.50, color="#FEF3C7", alpha=0.35, label="Post-Blink Tail [+0.20, +1.50 s]")

    ax_a.plot(t_rel, outputs["raw_bp"][s0:s1, fp1], color=COLORS["raw_bp"], lw=0.85, alpha=0.55, label=SHORT_LABELS["raw_bp"])
    ax_a.plot(t_rel, outputs["always_on_rls"][s0:s1, fp1], color=COLORS["always_on_rls"], lw=0.85, ls=":", label=SHORT_LABELS["always_on_rls"])
    ax_a.plot(t_rel, outputs["veog_regression"][s0:s1, fp1], color=COLORS["veog_regression"], lw=0.85, ls="-.", label=SHORT_LABELS["veog_regression"])
    ax_a.plot(t_rel, outputs["online_fastica"][s0:s1, fp1], color=COLORS["online_fastica"], lw=0.85, ls="--", label=SHORT_LABELS["online_fastica"])
    ax_a.plot(t_rel, outputs["og_rls_v27_legacy"][s0:s1, fp1], color=COLORS["og_rls_v27_legacy"], lw=1.25, label=SHORT_LABELS["og_rls_v27_legacy"])
    ax_a.plot(t_rel, outputs["og_rls_tail"][s0:s1, fp1], color=COLORS["og_rls_tail"], lw=1.35, label=SHORT_LABELS["og_rls_tail"])
    ax_a.plot(t_rel, outputs["og_rls_prehp"][s0:s1, fp1], color=COLORS["og_rls_prehp"], lw=1.35, label=SHORT_LABELS["og_rls_prehp"])
    ax_a.plot(t_rel, outputs["og_rls_hybrid"][s0:s1, fp1], color=COLORS["og_rls_hybrid"], lw=1.15, ls="--", label=SHORT_LABELS["og_rls_hybrid"])
    ax_a.plot(t_rel, clean_bp[s0:s1, fp1], color=COLORS["clean_gt"], lw=1.35, ls="-", label=SHORT_LABELS["clean_gt"])

    ax_a.set_xlim(-0.50, 2.00)
    ax_a.set_ylabel("Fp1 Amplitude ($\\mu$V)")
    ax_a.set_title("(a) Extended-Horizon Fp1 Blink Epoch [-0.5 s, +2.0 s] Across All 8 Pipelines", pad=42)
    ax_a.grid(True)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, columnspacing=0.9, handlelength=1.7, fontsize=6.4)

    # Panel B: Zoomed Post-Blink Tail Instantaneous Error (cleaned - truth)
    ax_b = fig.add_subplot(gs[1])
    ax_b.axhline(0.0, color="#111111", lw=0.8, ls=":")
    ax_b.axvspan(0.20, 1.50, color="#FEF3C7", alpha=0.25)

    for m, lw, ls in (
        ("raw_bp", 0.9, ":"),
        ("og_rls_v27_legacy", 1.45, "-"),
        ("og_rls_tail", 1.45, "-"),
        ("og_rls_prehp", 1.45, "-"),
        ("og_rls_hybrid", 1.25, "--"),
    ):
        err = outputs[m][z0:z1, fp1] - clean_bp[z0:z1, fp1]
        ax_b.plot(t_tail, err, color=COLORS[m], lw=lw, ls=ls, label=SHORT_LABELS[m])

    # Annotate v2.7 release discontinuity
    v27_g = gates["og_rls_v27_legacy"][z0:z1] > 0.0
    fall_idx = np.where(v27_g[:-1] & (~v27_g[1:]))[0]
    if fall_idx.size > 0:
        t_rel_jump = float(t_tail[fall_idx[0]])
        err_jump = float(outputs["og_rls_v27_legacy"][z0 + fall_idx[0] + 1, fp1] - clean_bp[z0 + fall_idx[0] + 1, fp1])
        ax_b.annotate(
            f"v2.7 release jump\n(t=+{t_rel_jump:.2f} s)",
            xy=(t_rel_jump, err_jump),
            xytext=(min(1.35, t_rel_jump + 0.22), err_jump * 0.72 if abs(err_jump) > 5 else 15.0),
            arrowprops=dict(arrowstyle="->", color=COLORS["og_rls_v27_legacy"], lw=0.9),
            fontsize=6.8,
            color=COLORS["og_rls_v27_legacy"],
            fontweight="bold",
        )

    ax_b.set_xlim(0.15, 2.00)
    ax_b.set_ylabel("Error: Cleaned $-$ GT ($\\mu$V)")
    ax_b.set_title("(b) Zoomed Post-Blink Recovery Tail Error [+0.15 s, +2.0 s] (Ringing & Boundary Discontinuity)")
    ax_b.grid(True)
    ax_b.legend(loc="upper right", ncol=3, fontsize=6.6)

    # Panel C: Decoupled Dual-Switch Gate Timeline
    ax_c = fig.add_subplot(gs[2])
    ax_c.plot(t_rel, gates["og_rls_v27_legacy"][s0:s1], color=COLORS["og_rls_v27_legacy"], lw=1.25, ls=":", label="v2.7 Binary Gate ($\\pm$80 ms)")
    ax_c.plot(t_rel, g_upd["og_rls_tail"][s0:s1], color="#333333", lw=1.2, ls="--", label="v2.8 $Gate_{update}(t)$ (Blink Core)")
    ax_c.plot(t_rel, gates["og_rls_tail"][s0:s1], color=COLORS["og_rls_tail"], lw=1.5, label="OG-RLS-Tail $Gate_{subtract}(t)$ (Bleed-Off + Taper)")
    ax_c.plot(t_rel, gates["og_rls_prehp"][s0:s1], color=COLORS["og_rls_prehp"], lw=1.25, ls="-.", label="OG-RLS-PreHP $Gate_{subtract}(t)$ (350 ms + Taper)")

    ax_c.set_xlim(-0.50, 2.00)
    ax_c.set_ylim(-0.08, 1.18)
    ax_c.set_yticks([0.0, 0.5, 1.0])
    ax_c.set_xlabel("Time Relative to Blink Peak (s)")
    ax_c.set_ylabel("Gate Weight")
    ax_c.set_title("(c) Decoupled Dual-Switch Causal Gate Timeline ($Gate_{update}$ vs. Tapered $Gate_{subtract}$)")
    ax_c.grid(True)
    ax_c.legend(loc="upper right", ncol=2, fontsize=6.5)

    return _save_fig(fig, "fig1_v280_waveform_tail_diagnostic")


# ---------------------------------------------------------------------------
# Figure 2: Exp 1 8-Pipeline Ablation (Core vs Tail, Boundary Jump, Fixation, Real)
# ---------------------------------------------------------------------------


def generate_fig2_exp1_ablation(exp1: Dict[str, Any]) -> Tuple[Path, Path]:
    semi = exp1["semi_synthetic"]["aggregated_methods"]
    real = exp1["real_eegeyenet"]["aggregated_methods"]
    clean_jump = exp1["semi_synthetic"]["clean_gt_boundary_step_jump_uv"]["mean"]

    x = np.arange(len(ALL_8_METHODS))
    xlabels = [SHORT_LABELS[m] for m in ALL_8_METHODS]

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2))
    plt.subplots_adjust(wspace=0.28, hspace=0.46)

    # Panel A: Semi-Synthetic Core vs Post-Blink Tail RMSE (Frontal)
    ax = axes[0, 0]
    w = 0.36
    core_m = [semi[m]["channel_groups"]["frontal"]["core_blink_rmse_uv"]["mean"] for m in ALL_8_METHODS]
    core_s = [semi[m]["channel_groups"]["frontal"]["core_blink_rmse_uv"]["std"] for m in ALL_8_METHODS]
    tail_m = [semi[m]["channel_groups"]["frontal"]["tail_rmse_uv"]["mean"] for m in ALL_8_METHODS]
    tail_s = [semi[m]["channel_groups"]["frontal"]["tail_rmse_uv"]["std"] for m in ALL_8_METHODS]

    ax.bar(x - w / 2, core_m, width=w, yerr=core_s, capsize=2.0, color="#0072B2", alpha=0.90, label="Blink Core [-0.15, +0.20 s]")
    ax.bar(x + w / 2, tail_m, width=w, yerr=tail_s, capsize=2.0, color="#E69F00", alpha=0.90, label="Post-Blink Tail [+0.20, +1.50 s]")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=28, ha="right")
    ax.set_ylabel("Frontal RMSE vs. Clean GT ($\\mu$V)")
    ax.set_title("(a) Semi-Synthetic Core vs. Tail RMSE (N=20)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=6.6)

    # Panel B: Gate Boundary Max Step Jump (Semi-Synthetic vs Clean GT)
    ax = axes[0, 1]
    bj_m = [semi[m]["channel_groups"]["frontal"]["boundary_max_step_jump_uv"]["mean"] for m in ALL_8_METHODS]
    bj_s = [semi[m]["channel_groups"]["frontal"]["boundary_max_step_jump_uv"]["std"] for m in ALL_8_METHODS]
    bar_colors = [COLORS[m] for m in ALL_8_METHODS]
    bars = ax.bar(x, bj_m, width=0.62, yerr=bj_s, capsize=2.0, color=bar_colors, alpha=0.90)
    ax.axhline(clean_jump, color="#111111", lw=1.1, ls="--", label=f"Clean GT Baseline ({clean_jump:.1f} $\\mu$V)")
    for b, v, s in zip(bars, bj_m, bj_s):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=28, ha="right")
    ax.set_ylabel("Boundary Step Jump ($\\mu$V)")
    ax.set_title("(b) Gate-Release Boundary Discontinuity (Frontal)")
    ax.set_ylim(0, max(bj_m) * 1.28)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=6.6)

    # Panel C: Quiet Fixation 5-Band Spectral Distortion (%) — Semi & Real
    ax = axes[1, 0]
    fd_semi = [semi[m]["channel_groups"]["frontal"]["quiet_fixation_band_distortion_pct"]["mean"] for m in ALL_8_METHODS]
    fd_real = [real[m]["channel_groups"]["frontal"]["quiet_fixation_band_distortion_pct"]["mean"] for m in ALL_8_METHODS]
    ax.bar(x - w / 2, [max(v, 1e-3) for v in fd_semi], width=w, color="#009E73", alpha=0.90, label="Semi-Synthetic (N=20)")
    ax.bar(x + w / 2, [max(v, 1e-3) for v in fd_real], width=w, color="#6A3D9A", alpha=0.85, label="Real EEGEyeNet (N=24)")
    ax.set_yscale("log")
    ax.set_ylim(5e-4, max(max(fd_semi), max(fd_real)) * 3.0)
    for i, (vs, vr) in enumerate(zip(fd_semi, fd_real)):
        if vs == 0.0 and vr == 0.0:
            ax.text(i, 1.3e-3, "0.00%", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#0072B2")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=28, ha="right")
    ax.set_ylabel("Quiet Fixation 5-Band Distortion (%)")
    ax.set_title("(c) Quiet Fixation Distortion (Log Scale; 0.00% = Exact)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=6.6)

    # Panel D: Real EEGEyeNet Core B/F Ratio vs Tail T/F Ratio (Ideal = 1.0)
    ax = axes[1, 1]
    bf_m = [real[m]["channel_groups"]["frontal"]["blink_to_fix_rms_ratio"]["mean"] for m in ALL_8_METHODS]
    tf_m = [real[m]["channel_groups"]["frontal"]["tail_to_fix_rms_ratio"]["mean"] for m in ALL_8_METHODS]
    ax.bar(x - w / 2, bf_m, width=w, color="#0072B2", alpha=0.90, label="Blink Core / Fix Ratio (B/F)")
    ax.bar(x + w / 2, tf_m, width=w, color="#D55E00", alpha=0.88, label="Post-Blink Tail / Fix Ratio (T/F)")
    ax.axhline(1.0, color="#111111", lw=1.1, ls="--", label="Ideal Physiological Floor (1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=28, ha="right")
    ax.set_ylabel("Frontal RMS Ratio to Quiet Fixation")
    ax.set_title("(d) Real EEGEyeNet (N=23) Core & Tail Ratios")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=6.5)

    return _save_fig(fig, "fig2_v280_exp1_ablation")


# ---------------------------------------------------------------------------
# Figure 3: Exp 2 30-500 Hz ZOH Sweep & Single-Core Pi 5 Latency / RAM Profile
# ---------------------------------------------------------------------------


def generate_fig3_exp2_rate_latency(exp2: Dict[str, Any]) -> Tuple[Path, Path]:
    rates_asc = sorted(EXP2_RATES_HZ)  # [30, 60, 120, 240, 500]
    rkeys = [f"{int(r)}Hz" for r in rates_asc]

    semi_f = exp2["semi_synthetic"]["frontal"]
    real_f = exp2["real_eegeyenet"]["frontal"]
    prof = exp2["pi5_cpu_ram_profile"]["architectures"]

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5))
    plt.subplots_adjust(wspace=0.36)

    markers = {
        "og_rls_v27_legacy": "o",
        "og_rls_tail": "s",
        "og_rls_prehp": "^",
        "og_rls_hybrid": "D",
    }

    # Panel A: Semi-Synthetic Post-Blink Tail RMSE across 30-500 Hz ZOH
    ax = axes[0]
    for m in EXP2_GATED_METHODS:
        ys = [semi_f[m][rk]["tail_rmse_uv"]["mean"] for rk in rkeys]
        es = [semi_f[m][rk]["tail_rmse_uv"]["std"] for rk in rkeys]
        ax.errorbar(rates_asc, ys, yerr=es, marker=markers[m], lw=1.5, ms=4.5, capsize=2.2, color=COLORS[m], label=SHORT_LABELS[m])
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xticks(rates_asc)
    ax.set_xticklabels([str(int(r)) for r in rates_asc])
    ax.set_xlabel("Optical Camera Rate $f_{opt}$ (Hz, ZOH)")
    ax.set_ylabel("Post-Blink Tail RMSE ($\\mu$V)")
    ax.set_title("(a) Semi-Synthetic Tail RMSE")
    ax.grid(True)
    ax.legend(loc="center right", fontsize=6.3)

    # Panel B: Real EEGEyeNet Core RMS Reduction & Tail-to-Fix Ratio across 30-500 Hz ZOH
    ax = axes[1]
    for m in EXP2_GATED_METHODS:
        ys = [real_f[m][rk]["tail_to_fix_rms_ratio"]["mean"] for rk in rkeys]
        ax.plot(rates_asc, ys, marker=markers[m], lw=1.5, ms=4.5, color=COLORS[m], label=SHORT_LABELS[m])
    ax.axhline(1.0, color="#111111", lw=1.0, ls="--", label="Ideal T/F = 1.0")
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xticks(rates_asc)
    ax.set_xticklabels([str(int(r)) for r in rates_asc])
    ax.set_xlabel("Optical Camera Rate $f_{opt}$ (Hz, ZOH)")
    ax.set_ylabel("Real Tail / Fixation RMS Ratio (T/F)")
    ax.set_title("(b) Real EEGEyeNet Tail Ratio")
    ax.grid(True)
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.72), fontsize=6.2)

    # Panel C: Single-Core Raspberry Pi 5 Latency (mean & p99 us) + RAM KB
    ax = axes[2]
    xm = np.arange(len(EXP2_GATED_METHODS))
    w = 0.34
    mean_us = [prof[m]["latency"]["mean_us"] for m in EXP2_GATED_METHODS]
    p99_us = [prof[m]["latency"]["p99_us"] for m in EXP2_GATED_METHODS]
    ram_kb = [prof[m]["state_memory_bytes"]["total_state_bytes"] / 1024.0 for m in EXP2_GATED_METHODS]

    b1 = ax.bar(xm - w / 2, mean_us, width=w, color="#0072B2", alpha=0.90, label="Mean ($\\mu$s/sample)")
    b2 = ax.bar(xm + w / 2, p99_us, width=w, color="#D55E00", alpha=0.88, label="p99 ($\\mu$s/sample)")
    ax.axhline(2000.0, color="#111111", lw=1.0, ls="--", label="500 Hz Budget (2000 $\\mu$s)")
    ax.set_yscale("log")
    ax.set_ylim(5.0, 6000.0)
    for i, (m_u, p_u, rk_b) in enumerate(zip(mean_us, p99_us, ram_kb)):
        ax.text(i, p_u * 1.24, f"{p_u:.0f}$\\mu$s\n({rk_b:.1f}KB)", ha="center", va="bottom", fontsize=6.0)
    ax.set_xticks(xm)
    ax.set_xticklabels([SHORT_LABELS[m] for m in EXP2_GATED_METHODS], rotation=22, ha="right")
    ax.set_ylabel("Single-Core Pi 5 Latency ($\\mu$s, Log)")
    ax.set_title("(c) Pi 5 Latency & RAM State")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=6.1)

    return _save_fig(fig, "fig3_v280_exp2_rate_latency")


# ---------------------------------------------------------------------------
# Figure 4: Exp 3 Real Frozen Meta FAIR UBM Tri-Region Latent Fidelity
# ---------------------------------------------------------------------------


def generate_fig4_exp3_ubm_triregion(exp3: Dict[str, Any]) -> Tuple[Path, Path]:
    semi = exp3["semi_synthetic"]["methods"]
    real = exp3["real_eegeyenet"]["methods"]

    x = np.arange(len(ALL_8_METHODS))
    xlabels = [SHORT_LABELS[m] for m in ALL_8_METHODS]
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.1))
    plt.subplots_adjust(wspace=0.26, top=0.80)

    # Panel A: Semi-Synthetic Tri-Region UBM Cosine Similarity
    ax = axes[0]
    q_s = [semi[m]["quiet_fixation_vs_raw_bp"]["cosine_similarity"]["mean"] for m in ALL_8_METHODS]
    c_s = [semi[m]["blink_core_vs_clean_gt"]["cosine_similarity"]["mean"] for m in ALL_8_METHODS]
    t_s = [semi[m]["tail_combined_vs_clean_gt"]["cosine_similarity"]["mean"] for m in ALL_8_METHODS]

    ax.bar(x - w, q_s, width=w, color="#009E73", alpha=0.92, label="Quiet Fixation (vs. Raw+BP)")
    ax.bar(x, c_s, width=w, color="#0072B2", alpha=0.92, label="Blink Core (vs. GT / Centroid)")
    ax.bar(x + w, t_s, width=w, color="#E69F00", alpha=0.92, label="Post-Blink Tail +0.25–1.25 s")

    ymin_a = max(0.0, min(min(q_s), min(c_s), min(t_s)) - 0.025)
    ax.set_ylim(ymin_a, 1.012)
    ax.axhline(1.0, color="#111111", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=28, ha="right")
    ax.set_ylabel("Frozen Meta FAIR UBM Cosine Similarity")
    ax.set_title("(a) Semi-Synthetic Tri-Region UBM (N=20)")
    ax.grid(True, axis="y")

    # Panel B: Real Deduplicated EEGEyeNet Tri-Region UBM Cosine Similarity
    ax = axes[1]
    q_r = [real[m]["quiet_fixation_vs_raw_bp"]["cosine_similarity"]["mean"] for m in ALL_8_METHODS]
    c_r = [real[m]["blink_core_vs_fix_centroid"]["cosine_similarity"]["mean"] for m in ALL_8_METHODS]
    t_r = [real[m]["tail_combined_vs_fix_centroid"]["cosine_similarity"]["mean"] for m in ALL_8_METHODS]

    ax.bar(x - w, q_r, width=w, color="#009E73", alpha=0.92)
    ax.bar(x, c_r, width=w, color="#0072B2", alpha=0.92)
    ax.bar(x + w, t_r, width=w, color="#E69F00", alpha=0.92)

    ymin_b = max(0.0, min(min(q_r), min(c_r), min(t_r)) - 0.025)
    ax.set_ylim(ymin_b, 1.012)
    ax.axhline(1.0, color="#111111", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=28, ha="right")
    ax.set_ylabel("Frozen Meta FAIR UBM Cosine Similarity")
    ax.set_title("(b) Real EEGEyeNet Tri-Region UBM (N=24/23)")
    ax.grid(True, axis="y")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=7.2)

    return _save_fig(fig, "fig4_v280_exp3_ubm_triregion")


def generate_all_v280_figures() -> List[Path]:
    _configure_style()
    exp1 = json.loads(EXP1_JSON.read_text(encoding="utf-8"))
    exp2 = json.loads(EXP2_JSON.read_text(encoding="utf-8"))
    exp3 = json.loads(EXP3_JSON.read_text(encoding="utf-8"))

    paths: List[Path] = []
    for name, fn in (
        ("Fig 1 (Waveform & Tail Diagnostic)", generate_fig1_waveform_diagnostic),
        ("Fig 2 (Exp 1 8-Way Ablation)", lambda: generate_fig2_exp1_ablation(exp1)),
        ("Fig 3 (Exp 2 ZOH & Pi 5 Latency)", lambda: generate_fig3_exp2_rate_latency(exp2)),
        ("Fig 4 (Exp 3 UBM Tri-Region)", lambda: generate_fig4_exp3_ubm_triregion(exp3)),
    ):
        pdf_p, png_p = fn()
        print(f"[v2.8 Figures] Generated {name}: {pdf_p.name}, {png_p.name}")
        paths.extend([pdf_p, png_p])
    return paths


if __name__ == "__main__":
    generate_all_v280_figures()
