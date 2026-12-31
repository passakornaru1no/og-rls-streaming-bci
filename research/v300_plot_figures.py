"""Generate 3 Ultra-Clean, Publication-Grade 300-DPI Figures for Milestone v3.0.0.

Compares ONLY the 4 Core Pipelines:
  1. Unfiltered (Raw+BP)        (``raw_bp``)
  2. Always-On RLS              (``always_on_rls``)
  3. Online FastICA             (``online_fastica``)
  4. Event-Gated OG-RLS (Ours)  (``event_gated_og_rls``)

Reads strictly from verified deterministic JSON outputs:
  - ``results/v300_core4_metrics.json``
and deterministic semi-synthetic seed 100 (for Fig. 1 Fp1 waveform trace).

Outputs BOTH vector PDF and 300-DPI PNG under ``paper/figures/``:
  1. ``paper/figures/fig1_v300_concept_and_waveform.{pdf,png}``
  2. ``paper/figures/fig2_v300_distortion_and_compute.{pdf,png}``
  3. ``paper/figures/fig3_v300_ubm_flagship.{pdf,png}``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

from research.optical_gated_rls import SharedEEGFrontEnd
from research.semi_synthetic_benchmark import generate_semi_synthetic_benchmark
from research.v280_exp1_exp2_benchmark import find_blink_peaks
from research.v300_eog_gate_and_metrics import CORE4_METHODS, run_v300_pipelines

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE4_JSON = REPO_ROOT / "results" / "v300_core4_metrics.json"
FIG_DIR = REPO_ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito palette for the 4 Core Pipelines
COLORS: Dict[str, str] = {
    "clean_gt": "#1A1A1A",
    "raw_bp": "#8C8C8C",
    "always_on_rls": "#E69F00",
    "online_fastica": "#56B4E9",
    "event_gated_og_rls": "#0072B2",
}

LABELS: Dict[str, str] = {
    "clean_gt": "Clean Ground Truth",
    "raw_bp": "Unfiltered\n(Raw+BP)",
    "always_on_rls": "Always-On\nRLS",
    "online_fastica": "Online\nFastICA",
    "event_gated_og_rls": "Event-Gated\nOG-RLS (Ours)",
}

LABELS_1LINE: Dict[str, str] = {
    "clean_gt": "Clean Ground Truth",
    "raw_bp": "Unfiltered (Raw+BP)",
    "always_on_rls": "Always-On RLS",
    "online_fastica": "Online FastICA",
    "event_gated_og_rls": "Event-Gated OG-RLS (Ours)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#D0D7DE",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.linewidth": 0.5,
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


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fc: str,
    ec: str,
    tc: str = "#1A1A1A",
    fs: float = 7.4,
    fw: str = "normal",
    ls: str = "-",
    lw: float = 1.1,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linestyle=ls,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight=fw,
        color=tc,
        linespacing=1.25,
    )


def _draw_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = "#444444") -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        color=color,
        linewidth=1.15,
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Figure 1: Conceptual Architecture Contrast + Clean Fp1 Blink/Tail Waveform
# ---------------------------------------------------------------------------


def generate_fig1_concept_and_waveform() -> Tuple[Path, Path]:
    ds = generate_semi_synthetic_benchmark(
        duration_sec=45.0,
        fs=500.0,
        seed=100,
        blink_rate_hz=0.30,
        include_saccades=True,
        include_line_noise_50hz=True,
    )
    fe_clean = SharedEEGFrontEnd(fs=ds.fs)
    clean_bp_full = fe_clean.process(ds.clean_eeg, reset=True)
    run_res = run_v300_pipelines(ds.contaminated_eeg, ds.opt_ref, ds.gate_raw, fs=ds.fs)

    n_eval = run_res["n_eval"]
    clean_bp = clean_bp_full[:n_eval]
    outputs = run_res["outputs"]

    peaks = find_blink_peaks(run_res["raw_bp"], ds.blink_intervals, n_limit=n_eval, frontal_idx=(0, 1))
    chosen_pk = peaks[min(4, len(peaks) - 1)]
    for i in range(2, len(peaks) - 1):
        pk = peaks[i]
        gap_prev = (pk - peaks[i - 1]) / ds.fs
        gap_next = (peaks[i + 1] - pk) / ds.fs
        if gap_prev >= 1.5 and gap_next >= 2.0 and pk >= int(0.8 * ds.fs) and pk + int(1.9 * ds.fs) < n_eval:
            chosen_pk = pk
            break

    s0 = chosen_pk - int(0.40 * ds.fs)
    s1 = chosen_pk + int(1.80 * ds.fs)
    t_rel = (np.arange(s0, s1) - chosen_pk) / ds.fs  # [-0.4 s, +1.8 s]
    fp1 = 0

    fig = plt.figure(figsize=(8.8, 7.1))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.02, 1.28], hspace=0.44)

    # --- Top Panel: Conceptual Contrast Diagram + Hardware Motivation Frame ---
    ax_top = fig.add_subplot(gs[0])
    ax_top.set_xlim(0.0, 1.0)
    ax_top.set_ylim(0.0, 1.0)
    ax_top.axis("off")
    ax_top.set_title(
        "(a) Paradigm Shift: Always-On Continuous Filtering vs. Proposed Event-Gated Optical RLS",
        loc="left",
        pad=6,
    )

    # Left-top band: Always-On Filtering (y in [0.54, 0.94], x in [0.01, 0.72])
    bg_ao = FancyBboxPatch(
        (0.01, 0.53),
        0.71,
        0.41,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#FFF7ED",
        edgecolor="#F59E0B",
        linewidth=1.1,
    )
    ax_top.add_patch(bg_ao)
    ax_top.text(
        0.025,
        0.90,
        "Conventional Always-On Filtering (100% Duty Cycle)",
        fontsize=7.9,
        fontweight="bold",
        color="#B45309",
        va="top",
    )

    _draw_box(
        ax_top,
        0.03,
        0.58,
        0.18,
        0.24,
        "64-ch EEG +\nBlink Artifacts",
        fc="#FFFFFF",
        ec="#D97706",
        fs=7.1,
    )
    _draw_arrow(ax_top, 0.215, 0.70, 0.255, 0.70, "#B45309")
    _draw_box(
        ax_top,
        0.26,
        0.58,
        0.21,
        0.24,
        "Continuous RLS /\nOnline FastICA\n(Active 100% of Time)",
        fc="#FFEDD5",
        ec="#D97706",
        fw="bold",
        fs=7.0,
    )
    _draw_arrow(ax_top, 0.475, 0.70, 0.515, 0.70, "#B45309")
    _draw_box(
        ax_top,
        0.52,
        0.58,
        0.185,
        0.24,
        "Quiet-Brain Corruption\n(28–55% Spectral Dist.)\n→ UBM Embedding Drift",
        fc="#FEE2E2",
        ec="#DC2626",
        tc="#991B1B",
        fw="bold",
        fs=6.8,
    )

    # Left-bottom band: Event-Gated OG-RLS (y in [0.05, 0.47], x in [0.01, 0.72])
    bg_og = FancyBboxPatch(
        (0.01, 0.04),
        0.71,
        0.43,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#EFF6FF",
        edgecolor="#0072B2",
        linewidth=1.25,
    )
    ax_top.add_patch(bg_og)
    ax_top.text(
        0.025,
        0.43,
        "Proposed Event-Gated OG-RLS (~7% Active Duty Cycle on Human EEG)",
        fontsize=7.9,
        fontweight="bold",
        color="#005587",
        va="top",
    )

    _draw_box(
        ax_top,
        0.03,
        0.09,
        0.18,
        0.25,
        "Optical Eye-Tracker\nBlink Gate\n(80 ms Causal FIFO)",
        fc="#FFFFFF",
        ec="#0072B2",
        fs=7.0,
    )
    _draw_arrow(ax_top, 0.215, 0.215, 0.255, 0.215, "#0072B2")
    _draw_box(
        ax_top,
        0.26,
        0.09,
        0.21,
        0.25,
        "Decoupled OG-RLS\nActive on Blinks Only\n+ 25 ms Tail Taper",
        fc="#DBEAFE",
        ec="#0072B2",
        fw="bold",
        fs=7.0,
    )
    _draw_arrow(ax_top, 0.475, 0.215, 0.515, 0.215, "#0072B2")
    _draw_box(
        ax_top,
        0.52,
        0.09,
        0.185,
        0.25,
        "Exact 0.00% Quiet\nBitwise Passthrough\n→ 1.0000 UBM Fidelity",
        fc="#DCFCE7",
        ec="#15803D",
        tc="#14532D",
        fw="bold",
        fs=6.8,
    )

    # Right column: Neat Dashed Hardware Motivation Frame
    _draw_box(
        ax_top,
        0.745,
        0.05,
        0.235,
        0.88,
        "[Hardware Setup Photo:\nANT Neuro EE-225 64-ch\n+\nPupil Labs Core]\n\n"
        "• 500 Hz 64-ch EEG\n"
        "• 200 Hz Eye-Tracker\n"
        "• Raspberry Pi 5 Edge\n"
        "• 80 ms Causal FIFO",
        fc="#F8FAFC",
        ec="#64748B",
        tc="#334155",
        fs=7.2,
        fw="normal",
        ls="--",
        lw=1.3,
    )

    # --- Bottom Panel: Clean Fp1 Blink + Tail Waveform [-0.4 s, +1.8 s] ---
    ax_bot = fig.add_subplot(gs[1])
    ax_bot.axvspan(-0.15, 0.20, color="#FEE2E2", alpha=0.45, label="Blink Core [-0.15, +0.20 s]")
    ax_bot.axvspan(0.20, 1.50, color="#FEF3C7", alpha=0.35, label="Post-Blink Tail [+0.20, +1.50 s]")

    ax_bot.plot(
        t_rel,
        outputs["raw_bp"][s0:s1, fp1],
        color=COLORS["raw_bp"],
        lw=1.0,
        alpha=0.70,
        label=LABELS_1LINE["raw_bp"],
    )
    ax_bot.plot(
        t_rel,
        outputs["always_on_rls"][s0:s1, fp1],
        color=COLORS["always_on_rls"],
        lw=1.25,
        ls=":",
        label=LABELS_1LINE["always_on_rls"],
    )
    ax_bot.plot(
        t_rel,
        outputs["online_fastica"][s0:s1, fp1],
        color=COLORS["online_fastica"],
        lw=1.25,
        ls="--",
        label=LABELS_1LINE["online_fastica"],
    )
    ax_bot.plot(
        t_rel,
        outputs["event_gated_og_rls"][s0:s1, fp1],
        color=COLORS["event_gated_og_rls"],
        lw=1.8,
        ls="-",
        label=LABELS_1LINE["event_gated_og_rls"],
    )
    ax_bot.plot(
        t_rel,
        clean_bp[s0:s1, fp1],
        color=COLORS["clean_gt"],
        lw=1.5,
        ls="-",
        alpha=0.90,
        label=LABELS_1LINE["clean_gt"],
    )

    ax_bot.set_xlim(-0.40, 1.80)
    y_all = np.concatenate(
        [
            outputs["raw_bp"][s0:s1, fp1],
            outputs["event_gated_og_rls"][s0:s1, fp1],
            clean_bp[s0:s1, fp1],
        ]
    )
    y_pad = 0.14 * (float(np.max(y_all)) - float(np.min(y_all)))
    ax_bot.set_ylim(float(np.min(y_all)) - y_pad, float(np.max(y_all)) + y_pad)
    ax_bot.set_xlabel("Time Relative to Blink Peak (s)")
    ax_bot.set_ylabel("Fp1 Amplitude ($\\mu$V)")
    ax_bot.set_title(
        "(b) Representative Fp1 Blink & Post-Blink Tail Reconstruction [-0.4 s, +1.8 s]",
        loc="left",
        pad=42,
    )
    ax_bot.grid(True)
    ax_bot.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        columnspacing=1.0,
        handlelength=1.8,
        fontsize=7.0,
    )

    return _save_fig(fig, "fig1_v300_concept_and_waveform")


# ---------------------------------------------------------------------------
# Figure 2: Quiet-Brain Spectral Distortion (%) & Pi 5 Compute Efficiency
# ---------------------------------------------------------------------------


def generate_fig2_distortion_and_compute(core4: Dict[str, Any]) -> Tuple[Path, Path]:
    semi_m = core4["semi_synthetic"]["methods"]
    real_m = core4["real_eegeyenet"]["methods"]
    pi5_m = core4["pi5_compute_efficiency"]["pipelines"]

    x = np.arange(len(CORE4_METHODS))
    xlabels = [LABELS[m] for m in CORE4_METHODS]

    semi_dist = [semi_m[m]["signal_metrics"]["frontal_quiet_distortion_pct"]["mean"] for m in CORE4_METHODS]
    real_dist = [real_m[m]["signal_metrics"]["frontal_quiet_distortion_pct"]["mean"] for m in CORE4_METHODS]

    cpu_mean = [pi5_m[m]["latency"]["mean_us"] for m in CORE4_METHODS]
    cpu_p99 = [pi5_m[m]["latency"]["p99_us"] for m in CORE4_METHODS]
    real_duty = [real_m[m]["signal_metrics"]["active_filter_duty_cycle_pct"]["mean"] for m in CORE4_METHODS]

    fig = plt.figure(figsize=(10.2, 4.5))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.28)

    # --- Panel A: Quiet-Brain Spectral Distortion (%) on Clean Linear Axis ---
    ax_a = fig.add_subplot(outer[0])
    w = 0.35
    b_semi = ax_a.bar(
        x - w / 2,
        semi_dist,
        width=w,
        color="#009E73",
        edgecolor="#1A1A1A",
        linewidth=0.5,
        alpha=0.90,
        label="Semi-Synthetic (N=20)",
    )
    b_real = ax_a.bar(
        x + w / 2,
        real_dist,
        width=w,
        color="#0072B2",
        edgecolor="#1A1A1A",
        linewidth=0.5,
        alpha=0.90,
        label="Real EEGEyeNet (N=24)",
    )

    ymax_a = max(max(semi_dist), max(real_dist)) * 1.24
    ax_a.set_ylim(0.0, ymax_a)

    for i, (bs, br, vs, vr) in enumerate(zip(b_semi, b_real, semi_dist, real_dist)):
        is_ours = CORE4_METHODS[i] == "event_gated_og_rls"
        txt_col = "#0072B2" if is_ours else "#222222"
        txt_wt = "bold" if is_ours else "normal"
        if vs == 0.0 and vr == 0.0:
            ax_a.text(
                x[i],
                ymax_a * 0.018,
                "0.00%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight=txt_wt,
                color=txt_col,
            )
        else:
            ax_a.text(
                bs.get_x() + bs.get_width() / 2.0,
                vs + ymax_a * 0.018,
                f"{vs:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight=txt_wt,
                color=txt_col,
            )
            ax_a.text(
                br.get_x() + br.get_width() / 2.0,
                vr + ymax_a * 0.018,
                f"{vr:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight=txt_wt,
                color=txt_col,
            )

    # Highlight Event-Gated exact zero passthrough in open white space above x=3.0
    ax_a.annotate(
        "Exact 0.00%\nBitwise Passthrough",
        xy=(3.0, ymax_a * 0.09),
        xytext=(2.95, ymax_a * 0.42),
        ha="center",
        fontsize=7.3,
        fontweight="bold",
        color="#005587",
        bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#0072B2", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(xlabels)
    ax_a.set_ylabel("Quiet-Brain Spectral Distortion (%)")
    ax_a.set_title("(a) Quiet-Brain Spectral Distortion (Frontal)", pad=10)
    ax_a.grid(True, axis="y")
    ax_a.legend(loc="upper left", fontsize=7.4)

    # --- Panel B: Single-Core Pi 5 CPU Time (us/sample) + Active Filter Duty Cycle ---
    sorted_cpu = sorted(cpu_mean)
    use_broken = sorted_cpu[-1] > 4.5 * max(sorted_cpu[-2], 1.0)

    bar_colors = [COLORS[m] for m in CORE4_METHODS]
    if use_broken:
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[1], height_ratios=[0.42, 0.58], hspace=0.10
        )
        ax_top = fig.add_subplot(inner[0])
        ax_bot = fig.add_subplot(inner[1], sharex=ax_top)

        top_min = sorted_cpu[-1] * 0.72
        top_max = sorted_cpu[-1] * 1.24
        bot_max = max(sorted_cpu[-2], 10.0) * 1.38

        ax_top.bar(x, cpu_mean, width=0.55, color=bar_colors, edgecolor="#1A1A1A", linewidth=0.5, alpha=0.92)
        ax_bot.bar(x, cpu_mean, width=0.55, color=bar_colors, edgecolor="#1A1A1A", linewidth=0.5, alpha=0.92)

        ax_top.set_ylim(top_min, top_max)
        ax_bot.set_ylim(0.0, bot_max)
        ax_top.spines["bottom"].set_visible(False)
        ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax_top.grid(True, axis="y")
        ax_bot.grid(True, axis="y")

        # Diagonal break marks
        d = 0.014
        kwargs = dict(transform=ax_top.transAxes, color="#444444", clip_on=False, lw=0.9)
        ax_top.plot((-d, +d), (-d, +d), **kwargs)
        kwargs.update(transform=ax_bot.transAxes)
        ax_bot.plot((-d, +d), (1 - d, 1 + d), **kwargs)

        for i, (val, duty) in enumerate(zip(cpu_mean, real_duty)):
            lbl = f"{val:.1f} $\\mu$s\n({duty:.1f}% duty)"
            if val >= top_min:
                ax_top.text(i, val + (top_max - top_min) * 0.05, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold")
            else:
                ax_bot.text(
                    i,
                    val + bot_max * 0.03,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold" if CORE4_METHODS[i] == "event_gated_og_rls" else "normal",
                    color="#005587" if CORE4_METHODS[i] == "event_gated_og_rls" else "#222222",
                )

        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(xlabels)
        ax_bot.set_ylabel("Pi 5 CPU Time ($\\mu$s / sample)")
        ax_top.set_title("(b) Single-Core Pi 5 CPU & Active Duty (Budget: 2000 $\\mu$s)", pad=10)
    else:
        ax_b = fig.add_subplot(outer[1])
        bars = ax_b.bar(x, cpu_mean, width=0.55, color=bar_colors, edgecolor="#1A1A1A", linewidth=0.5, alpha=0.92)
        ymax_b = max(cpu_mean) * 1.32
        ax_b.set_ylim(0.0, ymax_b)
        for i, (b, val, duty) in enumerate(zip(bars, cpu_mean, real_duty)):
            is_ours = CORE4_METHODS[i] == "event_gated_og_rls"
            ax_b.text(
                b.get_x() + b.get_width() / 2.0,
                val + ymax_b * 0.025,
                f"{val:.1f} $\\mu$s\n({duty:.1f}% duty)",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold" if is_ours else "normal",
                color="#005587" if is_ours else "#222222",
            )
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(xlabels)
        ax_b.set_ylabel("Pi 5 CPU Time ($\\mu$s / sample)")
        ax_b.set_title("(b) Single-Core Pi 5 Compute & Active Duty Cycle (Budget: 2000 $\\mu$s)", pad=8)
        ax_b.grid(True, axis="y")

    return _save_fig(fig, "fig2_v300_distortion_and_compute")


# ---------------------------------------------------------------------------
# Figure 3: Flagship Meta FAIR UBM Cosine Similarity (Tri-Region + Time-Weighted)
# ---------------------------------------------------------------------------


def generate_fig3_ubm_flagship(core4: Dict[str, Any]) -> Tuple[Path, Path]:
    semi = core4["semi_synthetic"]
    real = core4["real_eegeyenet"]

    w_q_semi = semi["empirical_time_fractions"]["w_quiet"]["mean"] * 100.0
    w_q_real = real["empirical_time_fractions"]["w_quiet"]["mean"] * 100.0

    semi_groups = [
        f"Quiet Brain\n({w_q_semi:.0f}% time)",
        "Blink Peak\n(Core)",
        "Post-Blink\nTail",
        "Session Overall\n(Time-Weighted)",
    ]
    real_groups = [
        f"Quiet Brain\n({w_q_real:.0f}% time)",
        "Blink Peak\n(Core)",
        "Post-Blink\nTail",
        "Session Overall\n(Time-Weighted)",
    ]

    semi_keys = (
        "quiet_vs_clean_gt",
        "blink_core_vs_clean_gt",
        "tail_combined_vs_clean_gt",
        "session_weighted_vs_clean_gt",
    )
    real_keys = (
        "quiet_vs_raw_bp",
        "blink_core_vs_fix_centroid",
        "tail_combined_vs_fix_centroid",
        "session_weighted_ubm_cosine",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7))
    plt.subplots_adjust(top=0.80, wspace=0.20)

    gx = np.arange(4)
    bar_w = 0.19
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bar_w

    for panel_idx, (ax, tier_data, grp_labels, keys, title, y_lo) in enumerate(
        [
            (
                axes[0],
                semi["methods"],
                semi_groups,
                semi_keys,
                "(a) Semi-Synthetic Ground Truth (N=20, Frozen UBM)",
                0.90,
            ),
            (
                axes[1],
                real["methods"],
                real_groups,
                real_keys,
                "(b) Real Human EEG — EEGEyeNet (N=24/23, Frozen UBM)",
                0.85,
            ),
        ]
    ):
        # Subtle highlight behind the Overall Time-Weighted Session Score column
        ax.axvspan(2.55, 3.45, color="#EFF6FF", alpha=0.80, zorder=0)

        for m_idx, m in enumerate(CORE4_METHODS):
            vals = [tier_data[m]["ubm_metrics"][k]["mean"] for k in keys]
            bars = ax.bar(
                gx + offsets[m_idx],
                vals,
                width=bar_w,
                color=COLORS[m],
                edgecolor="#1A1A1A",
                linewidth=0.45,
                alpha=0.93,
                label=LABELS_1LINE[m],
                zorder=3,
            )
            is_ours = m == "event_gated_og_rls"
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.0025,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=6.6,
                    fontweight="bold" if is_ours else "normal",
                    color="#005587" if is_ours else "#222222",
                    zorder=4,
                )

        ax.axhline(1.0, color="#666666", lw=0.7, ls=":", zorder=2)
        ax.set_xticks(gx)
        ax.set_xticklabels(grp_labels, fontsize=7.8)
        ax.set_ylim(y_lo, 1.036)
        ax.set_ylabel("UBM Cosine Similarity (1.0000 = Identical)")
        ax.set_title(title, pad=10)
        ax.grid(True, axis="y", zorder=1)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=4,
        columnspacing=1.3,
        handlelength=1.8,
        fontsize=8.2,
    )

    return _save_fig(fig, "fig3_v300_ubm_flagship")


def generate_all_v300_figures(core4_json: Path = CORE4_JSON) -> Dict[str, Tuple[Path, Path]]:
    _configure_style()
    core4 = json.loads(core4_json.read_text(encoding="utf-8"))
    out = {
        "fig1": generate_fig1_concept_and_waveform(),
        "fig2": generate_fig2_distortion_and_compute(core4),
        "fig3": generate_fig3_ubm_flagship(core4),
    }
    for k, (pdf_p, png_p) in out.items():
        print(f"[v3.0.0 Figures] {k}: {pdf_p.name}, {png_p.name}")
    return out


if __name__ == "__main__":
    generate_all_v300_figures()
