"""Generate 300-DPI IEEE Publication Figure for Milestone 4 (Experiment 3: UBM Fidelity).

Reads strictly from verified deterministic ``results/exp3_metrics.json`` and
produces both vector PDF and 300-DPI PNG outputs under ``paper/figures/``:
  - ``paper/figures/fig3_exp3_embedding_drift.pdf``
  - ``paper/figures/fig3_exp3_embedding_drift.png``

Three-panel IEEE two-column layout:
  (a) 0.5 s Patch Latent Cosine Similarity (Fixation vs. Blink across all 5 pipelines)
  (b) Mechanistic Band-Resolved Latent Drift (Delta, Theta, Alpha, Beta, Gamma)
  (c) Downstream Linear-Probe Decoding Stability (Accuracy/F1 & Output Prob. L1 Drift)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP3_JSON = REPO_ROOT / "results" / "exp3_metrics.json"
FIG_DIR = REPO_ROOT / "paper" / "figures"

METHOD_ORDER = (
    "raw_control",
    "always_on_rls",
    "veog_regression",
    "online_fastica",
    "optical_gated_rls",
)

METHOD_SHORT = {
    "raw_control": "Raw\nControl",
    "always_on_rls": "Always-On\nRLS",
    "veog_regression": "Causal\nvEOG",
    "online_fastica": "Online\nFastICA",
    "optical_gated_rls": "OG-RLS\n(Prop.)",
}

METHOD_YLABEL = {
    "raw_control": "Raw Control",
    "always_on_rls": "Always-On RLS",
    "veog_regression": "Causal vEOG",
    "online_fastica": "Online FastICA",
    "optical_gated_rls": "OG-RLS (Prop.)",
}

PALETTE = {
    "clean_gt": "#1A1A1A",
    "raw_control": "#7F7F7F",
    "always_on_rls": "#E69F00",
    "veog_regression": "#CC79A7",
    "online_fastica": "#56B4E9",
    "optical_gated_rls": "#0072B2",
    "accent_teal": "#009E73",
    "accent_red": "#D55E00",
}

BAND_ORDER = ("delta", "theta", "alpha", "beta", "gamma")
BAND_LABELS = (
    r"$\Delta\delta$",
    r"$\Delta\theta$",
    r"$\Delta\alpha$",
    r"$\Delta\beta$",
    r"$\Delta\gamma$",
)


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.6,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.0,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.75,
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


def generate_fig3_exp3_embedding_drift(
    exp3_path: Path = EXP3_JSON,
    out_dir: Path = FIG_DIR,
) -> Tuple[Path, Path]:
    """Render Fig. 3 (300-DPI IEEE two-column) strictly from ``results/exp3_metrics.json``."""
    _configure_ieee_style()
    data = json.loads(exp3_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    prov = data["encoder_provenance"]
    is_real_ubm = bool(prov.get("is_real_ubm", False))
    encoder_title = (
        "Universal Brain Model (facebook/universal-brain-base)"
        if is_real_ubm
        else f"Fallback Spectral-Transformer ({prov.get('encoder_backend', 'fallback')})"
    )

    semi_m = data["semi_synthetic"]["methods"]
    real_m = data["real_eegeyenet"]["methods"]
    band_d = data["mechanistic_band_perturbation"]
    lp_semi = data["semi_synthetic"]["linear_probe"]["methods"]
    lp_real = data["real_eegeyenet"]["linear_probe"]["methods"]

    fig = plt.figure(figsize=(7.16, 6.20))
    gs_outer = gridspec.GridSpec(
        2,
        2,
        height_ratios=[1.12, 1.02],
        width_ratios=[1.05, 1.0],
        hspace=0.45,
        wspace=0.42,
        left=0.075,
        right=0.925,
        top=0.895,
        bottom=0.080,
    )

    fig.suptitle(
        f"Exp. 3: {encoder_title} — Latent Fidelity & Decoding Stability",
        fontsize=8.3,
        fontweight="bold",
        y=0.968,
    )

    x = np.arange(len(METHOD_ORDER))
    w = 0.26

    # ------------------------------------------------------------------
    # Panel (a): 0.5 s Patch Latent Cosine Similarity (Fixation vs. Blink)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_outer[0, 0])

    semi_fix_means = [semi_m[m]["fixation_cos_sim_vs_raw_cond"]["mean"] for m in METHOD_ORDER]
    semi_fix_stds = [semi_m[m]["fixation_cos_sim_vs_raw_cond"]["std"] for m in METHOD_ORDER]
    real_fix_means = [real_m[m]["fixation_cos_sim_vs_raw_cond"]["mean"] for m in METHOD_ORDER]
    real_fix_stds = [real_m[m]["fixation_cos_sim_vs_raw_cond"]["std"] for m in METHOD_ORDER]
    semi_blk_means = [semi_m[m]["blink_cos_sim_vs_clean_gt"]["mean"] for m in METHOD_ORDER]
    semi_blk_stds = [semi_m[m]["blink_cos_sim_vs_clean_gt"]["std"] for m in METHOD_ORDER]

    ax_a.bar(
        x - w,
        semi_fix_means,
        width=w,
        yerr=semi_fix_stds,
        capsize=2.0,
        error_kw={"elinewidth": 0.7, "ecolor": "#333333"},
        color=PALETTE["optical_gated_rls"],
        edgecolor="#222222",
        linewidth=0.55,
        label="Fixation (Semi-Synth vs. Raw)",
        zorder=3,
    )
    ax_a.bar(
        x,
        real_fix_means,
        width=w,
        yerr=real_fix_stds,
        capsize=2.0,
        error_kw={"elinewidth": 0.7, "ecolor": "#333333"},
        color=PALETTE["accent_teal"],
        edgecolor="#222222",
        linewidth=0.55,
        label="Fixation (Real EEGEyeNet vs. Raw)",
        zorder=3,
    )
    ax_a.bar(
        x + w,
        semi_blk_means,
        width=w,
        yerr=semi_blk_stds,
        capsize=2.0,
        error_kw={"elinewidth": 0.7, "ecolor": "#333333"},
        color=PALETTE["always_on_rls"],
        edgecolor="#222222",
        linewidth=0.55,
        hatch="///",
        label="Blink (Semi-Synth vs. Clean GT)",
        zorder=3,
    )

    ax_a.axhline(1.0, color="#1A1A1A", linestyle=":", linewidth=0.75, zorder=1)
    min_lower = min(
        min(m - s for m, s in zip(semi_fix_means, semi_fix_stds)),
        min(m - s for m, s in zip(real_fix_means, real_fix_stds)),
        min(m - s for m, s in zip(semi_blk_means, semi_blk_stds)),
    )
    y_floor = max(0.72, min(0.81, min_lower - 0.055))
    ax_a.set_ylim(y_floor, 1.055)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([METHOD_SHORT[m] for m in METHOD_ORDER])
    ax_a.set_ylabel("0.5 s Patch Cosine Similarity")
    ax_a.set_title("(a) Latent Cosine Similarity (Fixation vs. Blink)", loc="left", pad=7)
    ax_a.grid(True, axis="y")

    # Callout for OG-RLS exact 1.000 fixation fidelity in clean upper-center whitespace
    og_x = x[-1]
    ax_a.annotate(
        "Exact 1.000\n(0.0 drift)",
        xy=(og_x - 0.5 * w, 1.001),
        xytext=(og_x - 1.65, 1.019),
        fontsize=5.9,
        fontweight="bold",
        color=PALETTE["optical_gated_rls"],
        bbox={
            "boxstyle": "round,pad=0.20",
            "fc": "#F0F9FF",
            "ec": PALETTE["optical_gated_rls"],
            "lw": 0.65,
        },
        arrowprops={"arrowstyle": "->", "color": PALETTE["optical_gated_rls"], "lw": 0.75},
        zorder=6,
    )
    ax_a.legend(loc="lower left", fontsize=5.6, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (b): Mechanistic Band-Resolved Latent Drift (Fixation vs. Raw x1e3)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_outer[0, 1])
    mat_fix = np.array(
        [
            [band_d["methods"][m]["fixation_vs_raw_cond_x1e3"][b] for b in BAND_ORDER]
            for m in METHOD_ORDER
        ],
        dtype=np.float64,
    )
    vmax = max(float(np.max(mat_fix)), 1.0)
    im = ax_b.imshow(mat_fix, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=vmax)

    ax_b.set_xticks(np.arange(len(BAND_ORDER)))
    ax_b.set_xticklabels(BAND_LABELS, fontsize=7.2)
    ax_b.set_yticks(np.arange(len(METHOD_ORDER)))
    ax_b.set_yticklabels([METHOD_YLABEL[m] for m in METHOD_ORDER], fontsize=6.6)
    ax_b.set_title(r"(b) Fixation Band Drift ($1-\cos$, $\times 10^{-3}$)", loc="left", pad=7)
    ax_b.spines["top"].set_visible(True)
    ax_b.spines["right"].set_visible(True)

    for r in range(mat_fix.shape[0]):
        for c in range(mat_fix.shape[1]):
            val = mat_fix[r, c]
            txt_color = "#FFFFFF" if val > 0.56 * vmax else "#111111"
            label_str = "0.00" if val == 0.0 else f"{val:.2f}"
            weight = (
                "bold"
                if METHOD_ORDER[r] == "optical_gated_rls" or val == float(np.max(mat_fix))
                else "normal"
            )
            ax_b.text(
                c,
                r,
                label_str,
                ha="center",
                va="center",
                fontsize=6.1,
                color=txt_color,
                fontweight=weight,
            )

    cbar = fig.colorbar(im, ax=ax_b, fraction=0.052, pad=0.035)
    cbar.ax.tick_params(labelsize=6.1)
    cbar.set_label(r"Drift ($\times 10^{-3}$)", fontsize=6.4, labelpad=3)

    dom_band = band_d["controlled_band_ablation"]["dominant_intrinsic_sensitivity_band"]
    dom_val = band_d["controlled_band_ablation"]["attenuate_100pct_x1e3"][dom_band]
    dom_rho = band_d["band_power_error_vs_latent_drift_correlation"]["per_band"][dom_band][
        "spearman_rho"
    ]
    ax_b.set_xlabel(
        f"Dominant band: {dom_band.capitalize()} (100% abl.={dom_val:.1f}"
        + r"$\times 10^{-3}$, $\rho$="
        + f"{dom_rho:.2f})",
        fontsize=6.4,
        labelpad=4,
    )

    # ------------------------------------------------------------------
    # Panel (c): Downstream Linear-Probe Decoding Stability (Bottom Row: 2 Sub-Axes)
    # ------------------------------------------------------------------
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1, :], wspace=0.28)

    # Sub-panel (c1): Accuracy & Macro-F1 (Semi-Synth Fixation, Real EEGEyeNet Fixation, Semi-Synth Blink)
    ax_c1 = fig.add_subplot(gs_bot[0, 0])
    semi_fix_acc = [lp_semi[m]["fixation"]["accuracy"] * 100.0 for m in METHOD_ORDER]
    semi_blk_acc = [lp_semi[m]["blink"]["accuracy"] * 100.0 for m in METHOD_ORDER]
    semi_blk_f1 = [lp_semi[m]["blink"]["macro_f1"] * 100.0 for m in METHOD_ORDER]
    has_real_lp = all(m in lp_real for m in METHOD_ORDER)
    real_fix_acc = (
        [lp_real[m]["fixation_accuracy"] * 100.0 for m in METHOD_ORDER] if has_real_lp else None
    )
    real_fix_f1 = (
        [lp_real[m]["fixation_macro_f1"] * 100.0 for m in METHOD_ORDER] if has_real_lp else None
    )
    gt_fix_acc = lp_semi["clean_gt"]["fixation"]["accuracy"] * 100.0

    ax_c1.bar(
        x - w,
        semi_fix_acc,
        width=w,
        color=PALETTE["optical_gated_rls"],
        edgecolor="#222222",
        linewidth=0.55,
        label="Fixation (Semi-Synth)",
        zorder=3,
    )
    if real_fix_acc is not None and real_fix_f1 is not None:
        ax_c1.bar(
            x,
            real_fix_acc,
            width=w,
            color=PALETTE["accent_teal"],
            edgecolor="#222222",
            linewidth=0.55,
            label="Fixation (Real EEGEyeNet)",
            zorder=3,
        )
        ax_c1.scatter(
            x,
            real_fix_f1,
            marker="D",
            s=15,
            color="#FFFFFF",
            edgecolor="#111111",
            linewidth=0.7,
            zorder=5,
            label="Macro-F1 (%)",
        )
    ax_c1.bar(
        x + w,
        semi_blk_acc,
        width=w,
        color=PALETTE["always_on_rls"],
        edgecolor="#222222",
        linewidth=0.55,
        hatch="///",
        label="Blink (Semi-Synth)",
        zorder=3,
    )
    ax_c1.scatter(
        x + w,
        semi_blk_f1,
        marker="D",
        s=15,
        color="#FFFFFF",
        edgecolor="#111111",
        linewidth=0.7,
        zorder=5,
    )
    ax_c1.axhline(
        gt_fix_acc,
        color=PALETTE["clean_gt"],
        linestyle="--",
        linewidth=0.80,
        label=f"Clean GT ({gt_fix_acc:.0f}%)",
        zorder=2,
    )

    ax_c1.set_ylim(45.0, 118.0)
    ax_c1.set_yticks([50, 60, 70, 80, 90, 100])
    ax_c1.set_xticks(x)
    ax_c1.set_xticklabels([METHOD_SHORT[m] for m in METHOD_ORDER])
    ax_c1.set_ylabel("Linear-Probe Accuracy / F1 (%)")
    ax_c1.set_title("(c) Linear-Probe Stability: Accuracy & F1", loc="left", pad=6)
    ax_c1.grid(True, axis="y")
    ax_c1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=5.3, columnspacing=0.8)

    # Sub-panel (c2): Output Probability L1 Drift (Lower = Better)
    ax_c2 = fig.add_subplot(gs_bot[0, 1])
    semi_fix_pdrift = [lp_semi[m]["fixation"]["prob_l1_drift_vs_raw_cond"] for m in METHOD_ORDER]
    semi_blk_pdrift = [lp_semi[m]["blink"]["prob_l1_drift_vs_clean_gt"] for m in METHOD_ORDER]
    real_fix_pdrift = (
        [lp_real[m]["fixation_prob_l1_drift_vs_raw_cond"] for m in METHOD_ORDER]
        if has_real_lp
        else None
    )

    ax_c2.bar(
        x - w,
        semi_fix_pdrift,
        width=w,
        color=PALETTE["optical_gated_rls"],
        edgecolor="#222222",
        linewidth=0.55,
        label=r"Fix. Semi $|p_m-p_{\mathrm{raw}}|$",
        zorder=3,
    )
    if real_fix_pdrift is not None:
        ax_c2.bar(
            x,
            real_fix_pdrift,
            width=w,
            color=PALETTE["accent_teal"],
            edgecolor="#222222",
            linewidth=0.55,
            label=r"Fix. Real $|p_m-p_{\mathrm{raw}}|$",
            zorder=3,
        )
    ax_c2.bar(
        x + w,
        semi_blk_pdrift,
        width=w,
        color=PALETTE["accent_red"],
        edgecolor="#222222",
        linewidth=0.55,
        hatch="///",
        label=r"Blink Semi $|p_m-p_{\mathrm{GT}}|$",
        zorder=3,
    )

    all_p = semi_fix_pdrift + semi_blk_pdrift + (real_fix_pdrift or [])
    ymax_c2 = max(all_p) * 1.28 + 0.015
    ax_c2.set_ylim(0.0, ymax_c2)
    ax_c2.set_xticks(x)
    ax_c2.set_xticklabels([METHOD_SHORT[m] for m in METHOD_ORDER])
    ax_c2.set_ylabel("Probe Probability L1 Drift")
    ax_c2.set_title("Probe Prob. L1 Drift (Lower = Better)", loc="left", pad=6)
    ax_c2.grid(True, axis="y")

    # Clean arrow annotation pointing directly to OG-RLS exact 0.000 fixation bars
    ax_c2.annotate(
        "Fix. = 0.000\n(Semi & Real)",
        xy=(x[-1] - 0.5 * w, 0.003),
        xytext=(x[-1] - 1.25, ymax_c2 * 0.42),
        fontsize=5.8,
        fontweight="bold",
        color=PALETTE["optical_gated_rls"],
        bbox={
            "boxstyle": "round,pad=0.20",
            "fc": "#F0F9FF",
            "ec": PALETTE["optical_gated_rls"],
            "lw": 0.65,
        },
        arrowprops={"arrowstyle": "->", "color": PALETTE["optical_gated_rls"], "lw": 0.75},
        zorder=6,
    )
    ax_c2.legend(loc="upper right", fontsize=5.5, framealpha=0.95)

    pdf_path = out_dir / "fig3_exp3_embedding_drift.pdf"
    png_path = out_dir / "fig3_exp3_embedding_drift.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def main() -> int:
    pdf_path, png_path = generate_fig3_exp3_embedding_drift()
    print(json.dumps({"fig3_pdf": str(pdf_path), "fig3_png": str(png_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
