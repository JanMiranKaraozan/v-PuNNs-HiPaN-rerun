"""Generate publication-quality audit & reproduction figures from JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 200,
})


def save_fig(fig, out: Path) -> None:
    tmp = out.with_suffix(".tmp.png")
    fig.savefig(tmp, bbox_inches="tight")
    plt.close(fig)
    tmp.replace(out)
    print(f"Saved {out}")


def load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def make_fig1():
    exp1 = load_json("exp01_wordnet_gist.json")
    exp2 = load_json("exp02_wordnet_adam_baselines.json")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)

    # Panel A: Adam-VAPO WordNet
    ax = axes[0]
    labels = exp2["part_a_adam_vapo"]["depth_labels"]
    x = np.arange(len(labels))
    pd_a = exp2["part_a_adam_vapo"]["per_depth"]

    ax.plot(x, pd_a["published"], "o-", color="#1f77b4", lw=2.2, ms=5, label="Published (Leaky)")
    ax.plot(x, pd_a["rerun_leaky"], "--", color="#17becf", lw=1.8, label="Re-run (Leaky)")
    ax.plot(x, pd_a["random_0_10_leaky"], "s-", color="#d62728", lw=1.8, ms=4, label="Random Noise [0,10) (Leaky)")
    ax.plot(x, pd_a["bayes_markov_upper_bound"], "^--", color="#2ca02c", lw=1.5, ms=4, label="Bayes-Markov Upper Bound")
    ax.plot(x, pd_a["leak_free"], "d-", color="#9467bd", lw=1.8, ms=4, label="Leak-Free (other_predictor)")

    ax.set_title("A. WordNet HiPaN (Adam-VAPO): Leaky vs. Leak-Free")
    ax.set_xticks(x[::2])
    ax.set_xticklabels(labels[::2], rotation=45)
    ax.set_xlabel("Digit Depth (d18 = zero-padded MSB, d0 = leaf digit)")
    ax.set_ylabel("Per-Digit Accuracy")
    ax.set_ylim(-0.04, 1.07)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel B: GIST-VAPO WordNet
    ax = axes[1]
    labels_g = exp1["depth_labels"]
    xg = np.arange(len(labels_g))
    pd_g = exp1["per_depth"]

    ax.plot(xg, pd_g["published"], "o-", color="#1f77b4", lw=2.2, ms=5, label="Published = Re-run (Leaky, diff=0.0000)")
    ax.plot(xg, pd_g["random_uniform_0_10_leaky"], "s-", color="#d62728", lw=1.6, ms=4, label="Random Noise [0,10) (Leaky)")
    ax.plot(xg, pd_g["untrained_0epoch_leaky"], "x--", color="#ff7f0e", lw=1.8, ms=5, label="0-Epoch Untrained (= ZeroFrac)")
    ax.plot(xg, pd_g["bayes_markov_upper_bound"], "^--", color="#2ca02c", lw=1.5, ms=4, label="Bayes-Markov Upper Bound")

    ax.annotate(
        "Sole non-leaky layer\n(DenseMSEHead: 6.84%)",
        xy=(1, pd_g["rerun_leaky"][1]),
        xytext=(3.2, 0.22),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.2),
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff3cd", ec="#cc9900", lw=0.8),
    )

    ax.set_title("B. WordNet HiPaN-DS (GIST-VAPO): Cliff at Non-Leaky d17")
    ax.set_xticks(xg[::2])
    ax.set_xticklabels(labels_g[::2], rotation=45)
    ax.set_xlabel("Digit Depth (d18 = leaf digit, d0 = 100% zero-padding)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    out = FIG_DIR / "fig1_leakage_per_depth.png"
    save_fig(fig, out)


def make_fig2():
    exp3 = load_json("exp03_ncbi_transfer.json")
    tb = exp3["part_b_transfer"]
    labels = tb["depth_labels"]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(x, tb["published"], "o-", color="#1f77b4", lw=2.3, ms=5.5, label="Published Bio→WordNet (Leaky)")
    ax.plot(x, tb["bio_to_wordnet_leaky"], "--", color="#17becf", lw=1.8, label="Re-run Bio→WordNet (Leaky)")
    ax.plot(x, tb["untrained_0epoch_to_wordnet_leaky"], "x:", color="#ff7f0e", lw=2.2, ms=6, label="Untrained 0-Epoch→WordNet (= ZeroFrac)")
    ax.plot(x, tb["bio_to_random_padded_tree_leaky"], "s-", color="#d62728", lw=1.6, ms=4, alpha=0.85, label="Bio→Synthetic Random Trees (Leaky)")
    ax.plot(x, tb["bio_to_random_unpadded_0_10_leaky"], "d-", color="#9467bd", lw=1.5, ms=4, alpha=0.8, label="Bio→Unpadded Random [0,10) (Leaky)")

    ax.axvspan(11, 18, color="#f0f0f0", alpha=0.7, zorder=0)
    ax.text(14.5, 0.32, "d7–d0: Bio→WN,\n0-Epoch, and ZeroFrac\nare identical to 4 d.p.\n(93.1% → 100.0%)",
            ha="center", va="center", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#888888", lw=0.8))

    ax.annotate(
        "Random noise beats WordNet\nat d16 (99.1% vs 66.6%)",
        xy=(2, tb["bio_to_random_unpadded_0_10_leaky"][2]),
        xytext=(4.0, 0.96),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
        fontsize=8.5,
        color="#a00000",
        fontweight="bold",
    )

    ax.set_title("Falsification of Zero-Shot 'Biology → Language' Transfer (NCBI Mammalia → WordNet)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45)
    ax.set_xlabel("Digit Depth (d18 = leaf sibling index, d0 = 100% zero-padding)")
    ax.set_ylabel("Per-Digit Accuracy")
    ax.set_ylim(-0.04, 1.07)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    out = FIG_DIR / "fig2_transfer_vs_noise.png"
    save_fig(fig, out)


def make_fig3():
    exp2 = load_json("exp02_wordnet_adam_baselines.json")
    pb = exp2["part_b_baselines"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: Disjoint singleton labels vs valid shared-label task
    ax = axes[0]
    models = ["SGD-LogReg", "MLP", "Hierarchical-NB"]
    disj_vals = [pb["subset_disjoint_singleton_results"][m]["accuracy"] for m in models]
    valid_vals = [pb["subset_valid_shared_label_d0_from_ancestors"]["accuracies"][m] for m in models]
    # Add Huffman-Softmax (only disjoint) & MajorityClass
    x = np.arange(len(models))
    w = 0.35
    b1 = ax.bar(x - w / 2, disj_vals, w, color="#d62728", label="Upstream Disjoint Singletons (|y_tr ∩ y_te| = 0)")
    b2 = ax.bar(x + w / 2, valid_vals, w, color="#2ca02c", label="Controlled Valid Label Space (d0 from ancestors)")
    for rect, v in zip(b1, disj_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.1%}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#a00000")
    for rect, v in zip(b2, valid_vals):
        offset = 0.004 if abs(v - 0.2086) < 0.02 else 0.012
        ax.text(rect.get_x() + rect.get_width() / 2, v + offset, f"{v:.1%}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1a6b1a")
    ax.axhline(pb["subset_valid_shared_label_d0_from_ancestors"]["accuracies"]["MajorityClass"], color="#555555", ls="--", lw=1.2, label="Majority Class Baseline (d0)")
    ax.set_title("A. Flat/Hierarchical Baselines: Disjoint vs. Valid Labels")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Test Accuracy")
    ax.set_ylim(0, max(valid_vals) + 0.14)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: LightGBM per-depth leaky vs causal leak-free
    ax = axes[1]
    lgb_rows = pb["lgbm_per_depth_100pct"]["per_depth"]
    labels = [r["depth"] for r in lgb_rows]
    xl = np.arange(len(labels))
    ax.plot(xl, [r["published_lgbm"] for r in lgb_rows], "o-", color="#1f77b4", lw=2.0, ms=4.5, label="Published LGBM (Target in X)")
    ax.plot(xl, [r["rerun_leaky_lgbm"] for r in lgb_rows], "s--", color="#d62728", lw=1.8, ms=4, label="Re-run Leaky LGBM (15 rds, Target in X)")
    ax.plot(xl, [r["leak_free_causal_lgbm"] for r in lgb_rows], "^-", color="#2ca02c", lw=2.0, ms=5, label="Leak-Free Causal LGBM (15 rds, Ancestors)")
    ax.plot(xl, [r["zero_frac"] for r in lgb_rows], ":", color="#7f7f7f", lw=1.5, label="Zero-Padding Fraction")

    ax.set_title("B. Per-Depth LightGBM: Target Column Leak vs. Causal Ancestors")
    ax.set_xticks(xl[::2])
    ax.set_xticklabels(labels[::2], rotation=45)
    ax.set_xlabel("Digit Depth (d18 = root/pad, d0 = leaf digit)")
    ax.set_ylabel("Per-Digit Accuracy")
    ax.set_ylim(-0.04, 1.07)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    fig.tight_layout()
    out = FIG_DIR / "fig3_baseline_and_gbm_leak.png"
    save_fig(fig, out)


def make_fig4():
    exp5 = load_json("exp05_new_applications.json")
    tb = exp5["part_b_tabhipan"]
    pc = exp5["part_c_cvae_minmax_distortion"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    # Panel A: Tab-HiPaN 10-seed accuracy delta
    ax = axes[0]
    seeds = [str(r["seed"]) for r in tb["per_seed"]]
    d_trans = [r["delta_transductive"] * 100 for r in tb["per_seed"]]
    d_ind = [r["delta_inductive"] * 100 for r in tb["per_seed"]]
    x = np.arange(len(seeds))
    w = 0.36
    ax.bar(x - w / 2, d_trans, w, color="#d62728", alpha=0.85, label=f"Upstream Transductive (mean {tb['summary']['transductive_mean_delta']*100:+.2f} pp, p={tb['summary']['transductive_paired_p']:.2f})")
    ax.bar(x + w / 2, d_ind, w, color="#1f77b4", alpha=0.85, label=f"Inductive Control (mean {tb['summary']['inductive_mean_delta']*100:+.2f} pp, p={tb['summary']['inductive_paired_p']:.2f})")
    ax.axhline(0, color="#222222", lw=1.0)
    ax.annotate("Published s=42\n(+0.41 pp)", xy=(0 - w / 2, d_trans[0]), xytext=(1.15, 2.08),
                arrowprops=dict(arrowstyle="->", color="#a00000", lw=1.1), fontsize=8.5, fontweight="bold", color="#a00000")
    ax.set_title("A. Tab-HiPaN Wine Quality: Accuracy Δ Over Baseline RF (10 Seeds)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"s={s}" for s in seeds])
    ax.set_ylabel("Accuracy Change vs. Raw Baseline (percentage points)")
    ax.set_ylim(-1.75, 2.75)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: MinMaxScaler ultrametric distortion summary
    ax = axes[1]
    cats = ["Raw p-adic |x-y|₃\n(Strong Triangle\nViolations)", "After MinMaxScaler\n[0,1] (Strong Triangle\nViolations)", "Spearman |ρ|\n(|x-y|₃ vs\n|MinMax(x)-MinMax(y)|)"]
    vals = [
        pc["padic_ultrametric_violation_rate"] * 100,
        pc["minmax_euclidean_ultrametric_violation_rate"] * 100,
        abs(pc["spearman_rho"]) * 100,
    ]
    colors = ["#2ca02c", "#d62728", "#ff7f0e"]
    bars = ax.bar(np.arange(3), vals, width=0.52, color=colors)
    labels_txt = [
        f"{pc['padic_ultrametric_violation_rate']:.2%}\n(0 / 10,000)",
        f"{pc['minmax_euclidean_ultrametric_violation_rate']:.2%}\n({pc['minmax_euclidean_ultrametric_violations']:,} / 10,000)",
        f"ρ = {pc['spearman_rho']:.4f}\n(p = {pc['spearman_p']:.2f})",
    ]
    for bar, txt, v in zip(bars, labels_txt, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, txt, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("B. Tab-HiPaN C-VAE: Ultrametric Destruction by MinMaxScaler")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(cats)
    ax.set_ylabel("Percentage / Correlation Magnitude (%)")
    ax.set_ylim(0, 42)

    fig.tight_layout()
    out = FIG_DIR / "fig4_tabhipan_and_minmax.png"
    save_fig(fig, out)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()


if __name__ == "__main__":
    main()
