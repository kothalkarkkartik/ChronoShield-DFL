"""
Generate publication-grade figures (PDF + PNG) from ChronoShield-DFL experimental CSVs.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
FIGURES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
os.makedirs(FIGURES_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

AGG_LABELS = {
    "d_psgd": "D-PSGD",
    "coord_median": "CoordMedian",
    "trimmed_mean": "TrimmedMean",
    "multi_krum": "Multi-Krum",
    "balance": "BALANCE (CCS'24)",
    "chronoshield": "ChronoShield-DFL (Ours)",
}

AGG_COLORS = {
    "d_psgd": "#7f7f7f",
    "coord_median": "#1f77b4",
    "trimmed_mean": "#ff7f0e",
    "multi_krum": "#9467bd",
    "balance": "#d62728",
    "chronoshield": "#2ca02c",
}

AGG_STYLES = {
    "d_psgd": ":",
    "coord_median": "-.",
    "trimmed_mean": "--",
    "multi_krum": (0, (3, 1, 1, 1)),
    "balance": "--",
    "chronoshield": "-",
}


def save_fig(fig, name):
    fig.savefig(os.path.join(FIGURES_DIR, f"{name}.pdf"))
    fig.savefig(os.path.join(FIGURES_DIR, f"{name}.png"), dpi=250)
    plt.close(fig)


def plot_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    boxes = [
        (0.2, 2.3, 2.0, 1.3, "#e8f0fe", "#1a73e8", "1. Local Stream &\nDrift Detector\n(Val-Loss EMA +\nPage-Hinkley Gate)"),
        (2.7, 2.3, 2.2, 1.3, "#fef7e0", "#f9ab00", "2. Temporal Innovation\nAlignment\n$\\cos(\\Delta_{j\\to i}^{(t)},\\,\\delta_i^{(t)})$"),
        (5.4, 2.3, 2.2, 1.3, "#fce8e6", "#d93025", "3. Loss-Guided\nCross-Val Screening\n$F_i^{\\mathrm{val}}(\\frac{1}{2}(w_i+w_j))$"),
        (8.1, 2.3, 2.2, 1.3, "#e6f4ea", "#1e8e3e", "4. Drift-Adaptive MAD\n& Centered Clipping\n(Consensus Update)"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#202124")

    for x_start, x_end in [(2.25, 2.65), (4.95, 5.35), (7.65, 8.05)]:
        ax.annotate("", xy=(x_end, 2.95), xytext=(x_start, 2.95),
                    arrowprops=dict(arrowstyle="->", lw=1.8, color="#3c4043"))

    # Bottom decision outcomes
    out1 = mpatches.FancyBboxPatch((1.3, 0.4), 3.3, 1.1, boxstyle="round,pad=0.08", facecolor="#e6f4ea", edgecolor="#1e8e3e", lw=1.4)
    out2 = mpatches.FancyBboxPatch((5.8, 0.4), 3.4, 1.1, boxstyle="round,pad=0.08", facecolor="#fce8e6", edgecolor="#d93025", lw=1.4)
    ax.add_patch(out1)
    ax.add_patch(out2)
    ax.text(2.95, 0.95, "Honest Drifted Peer\n(High $\\cos$ + Bounded Val Loss)\n-> Rescued & Aggregated", ha="center", va="center", fontsize=8.5, color="#137333", fontweight="bold")
    ax.text(7.5, 0.95, "Byzantine Attacker\n(Orthogonal/Inverted or Val Spike)\n-> Clipped & Quarantined", ha="center", va="center", fontsize=8.5, color="#c5221f", fontweight="bold")

    ax.annotate("", xy=(2.95, 1.55), xytext=(4.2, 2.25), arrowprops=dict(arrowstyle="->", lw=1.4, color="#1e8e3e", ls="--"))
    ax.annotate("", xy=(7.5, 1.55), xytext=(6.5, 2.25), arrowprops=dict(arrowstyle="->", lw=1.4, color="#d93025", ls="--"))

    ax.set_title("ChronoShield-DFL Architecture: Disentangling Concept Drift from Byzantine Poisoning", fontsize=11.5, fontweight="bold", pad=8)
    save_fig(fig, "fig1_system_architecture")


def plot_sudden_drift_curves():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "suite_a_curves.csv"))
    attacks = ["none", "sign_flip", "gaussian", "alie", "ipm", "adaptive_mimic"]
    titles = {
        "none": "(a) No Attack (Clean)",
        "sign_flip": "(b) Sign-Flipping Attack",
        "gaussian": "(c) Gaussian Noise Attack",
        "alie": "(d) ALIE Attack (NeurIPS'19)",
        "ipm": "(e) Inner-Product Manipulation",
        "adaptive_mimic": "(f) Adaptive Mimicry Attack",
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharex=True, sharey=True)
    for idx, atk in enumerate(attacks):
        ax = axes[idx // 3, idx % 3]
        sub = df[df["attack"] == atk]
        for agg in AGG_LABELS:
            s_agg = sub[sub["aggregator"] == agg].groupby("round")["acc"]
            mean = s_agg.mean() * 100
            std = s_agg.std() * 100
            lw = 2.2 if agg == "chronoshield" else 1.4
            ax.plot(mean.index, mean.values, label=AGG_LABELS[agg], color=AGG_COLORS[agg], linestyle=AGG_STYLES[agg], linewidth=lw)
            ax.fill_between(mean.index, mean.values - std.values, mean.values + std.values, color=AGG_COLORS[agg], alpha=0.10)
        ax.axvline(48, color="#333333", linestyle=":", linewidth=1.2, alpha=0.8)
        ax.text(50, 26, "Drift $t=48$", fontsize=8, color="#333333")
        ax.set_title(titles[atk], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_ylim(18, 92)
        if idx // 3 == 1:
            ax.set_xlabel("Communication Round $t$")
        if idx % 3 == 0:
            ax.set_ylabel("Honest Test Accuracy (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Decentralized Accuracy Under Sudden Concept Drift ($t=48$) & 20% Byzantine Nodes (5 Seeds)", fontsize=12, fontweight="bold", y=1.01)
    save_fig(fig, "fig2_sudden_drift_curves")


def plot_fqr_bdr_lambda2():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "suite_a_curves.csv"))
    sub = df[df["attack"] == "alie"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), sharex=True)

    metrics = [
        ("fqr", "False Quarantine Rate (FQR, %)", "(a) Honest Peer False Quarantine", 100),
        ("bdr", "Byzantine Detection Rate (BDR, %)", "(b) Byzantine Detection Rate", 100),
        ("lambda2", "Algebraic Connectivity $\\lambda_2(\\mathcal{L}_{\\mathrm{eff}}^{(t)})$", "(c) Honest Subgraph Connectivity", 1),
    ]
    for idx, (col, ylabel, title, scale) in enumerate(metrics):
        ax = axes[idx]
        for agg in ["multi_krum", "trimmed_mean", "balance", "chronoshield"]:
            g = sub[sub["aggregator"] == agg].groupby("round")[col]
            mean = g.mean() * scale
            lw = 2.2 if agg == "chronoshield" else 1.5
            ax.plot(mean.index, mean.values, label=AGG_LABELS[agg], color=AGG_COLORS[agg], linestyle=AGG_STYLES[agg], linewidth=lw)
        ax.axvline(48, color="#333333", linestyle=":", linewidth=1.2)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Communication Round $t$")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Mechanism Analysis Under ALIE Attack + Sudden Concept Drift ($t=48$)", fontsize=11.5, fontweight="bold", y=1.03)
    save_fig(fig, "fig3_fqr_bdr_lambda2")


def plot_drift_regimes():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "suite_b_curves.csv"))
    drifts = ["sudden", "gradual", "recurring", "staggered"]
    titles = {
        "sudden": "(a) Sudden Drift ($t=48$)",
        "gradual": "(b) Gradual Drift ($t\\in[36,72]$)",
        "recurring": "(c) Recurring Drift ($t=30,60,90$)",
        "staggered": "(d) Staggered Regional Drift",
    }
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), sharex=True, sharey=True)
    for idx, dr in enumerate(drifts):
        ax = axes[idx // 2, idx % 2]
        sub = df[df["drift"] == dr]
        for agg in AGG_LABELS:
            g = sub[sub["aggregator"] == agg].groupby("round")["acc"]
            mean = g.mean() * 100
            std = g.std() * 100
            lw = 2.2 if agg == "chronoshield" else 1.4
            ax.plot(mean.index, mean.values, label=AGG_LABELS[agg], color=AGG_COLORS[agg], linestyle=AGG_STYLES[agg], linewidth=lw)
            ax.fill_between(mean.index, mean.values - std.values, mean.values + std.values, color=AGG_COLORS[agg], alpha=0.09)
        ax.set_title(titles[dr], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_ylim(20, 92)
        if idx // 2 == 1:
            ax.set_xlabel("Communication Round $t$")
        if idx % 2 == 0:
            ax.set_ylabel("Honest Test Accuracy (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=True, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Adaptability Across Four Concept Drift Regimes Under ALIE Attack (20% Byzantine)", fontsize=11.5, fontweight="bold", y=1.01)
    save_fig(fig, "fig4_drift_regimes")


def plot_topologies():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "suite_c_topologies.csv"))
    topos = ["erdos_renyi", "watts_strogatz", "barabasi_albert", "ring_k"]
    topo_names = ["Erdos-Renyi", "Watts-Strogatz", "Barabasi-Albert", "Ring-$k$"]
    aggs = ["multi_krum", "balance", "chronoshield"]

    x = np.arange(len(topos))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    for i, agg in enumerate(aggs):
        sub = df[df["aggregator"] == agg].set_index("topology").loc[topos]
        ax.bar(x + (i - 1) * width, sub["final_acc_mean"], width, yerr=sub["final_acc_std"],
               label=AGG_LABELS[agg], color=AGG_COLORS[agg], capsize=3, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(topo_names)
    ax.set_ylabel("Final Honest Test Accuracy (%)")
    ax.set_ylim(30, 92)
    ax.set_title("Performance Across Decentralized Graph Topologies (Staggered Drift + ALIE Attack)", fontweight="bold")
    ax.legend(frameon=True)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    save_fig(fig, "fig5_topologies")


def plot_sensitivity():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "suite_d_sensitivity.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    for idx, agg in enumerate(["balance", "chronoshield"]):
        ax = axes[idx]
        piv = df[df["aggregator"] == agg].pivot(index="byz_frac", columns="alpha", values="final_acc_mean")
        im = ax.imshow(piv.values, cmap="YlGn", vmin=25, vmax=88, aspect="auto")
        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels([f"$\\alpha={a}$" for a in piv.columns])
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels([f"{int(b*100)}%" for b in piv.index])
        ax.set_xlabel("Dirichlet Non-IID Parameter $\\alpha$")
        if idx == 0:
            ax.set_ylabel("Byzantine Fraction ($f/n$)")
        ax.set_title(AGG_LABELS[agg], fontweight="bold")
        for r in range(piv.shape[0]):
            for c in range(piv.shape[1]):
                val = piv.values[r, c]
                ax.text(c, r, f"{val:.1f}%", ha="center", va="center", color="black" if val > 50 else "white", fontweight="bold")

    fig.colorbar(im, ax=axes.ravel().tolist(), label="Final Accuracy (%)", shrink=0.85)
    fig.suptitle("Sensitivity to Non-IID Heterogeneity ($\\alpha$) & Byzantine Ratio ($f/n$) Under Adaptive Mimicry", fontsize=11, fontweight="bold", y=1.03)
    save_fig(fig, "fig6_sensitivity_heatmap")


def plot_ablation():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "suite_e_ablation.csv"))
    ab_order = ["full", "no_temporal", "no_val_screen", "no_adaptive_bound", "no_clipping"]
    ab_labels = ["Full\nChronoShield", "w/o Temporal\nInnovation", "w/o Val-Loss\nScreening", "w/o Adaptive\nMAD Bound", "w/o Centered\nClipping"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    x = np.arange(len(ab_order))
    width = 0.35

    for idx, atk in enumerate(["alie", "adaptive_mimic"]):
        ax = axes[idx]
        sub = df[df["attack"] == atk].set_index("ablation").loc[ab_order]
        ax.bar(x - width / 2, sub["final_acc_mean"], width, yerr=sub["final_acc_std"], label="Final Accuracy (%)", color="#2ca02c", capsize=3)
        ax.bar(x + width / 2, sub["fqr_pct"], width, label="False Quarantine (%)", color="#d62728", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(ab_labels, fontsize=8.2)
        ax.set_ylim(0, 95)
        ax.set_title(f"Ablation Under {'ALIE' if atk=='alie' else 'Adaptive Mimicry'} Attack", fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        if idx == 0:
            ax.set_ylabel("Percentage (%)")
            ax.legend(frameon=True)

    fig.suptitle("Ablation Study of ChronoShield-DFL Components (Sudden Drift, 5 Seeds)", fontsize=11.5, fontweight="bold", y=1.02)
    save_fig(fig, "fig7_ablation_study")


def main():
    plot_architecture()
    plot_sudden_drift_curves()
    plot_fqr_bdr_lambda2()
    plot_drift_regimes()
    plot_topologies()
    plot_sensitivity()
    plot_ablation()
    print("All 7 publication-grade figures generated successfully in", FIGURES_DIR)


if __name__ == "__main__":
    main()
