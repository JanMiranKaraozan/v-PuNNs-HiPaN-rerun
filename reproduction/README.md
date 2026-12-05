# Independent Reproduction & Verification Audit of `v-PuNNs-HiPaN`

This directory contains a self-contained, reproducible empirical verification of the audit findings reported in [`AUDIT_REPORT.md`](../AUDIT_REPORT.md) against `ReFractals/v-PuNNs-HiPaN` (commit `13a636c`) and its companion paper (`arXiv:2508.01010v2`).

All original `.ipynb` notebooks in the repository root are left **unmodified**; every experiment re-executes the upstream algorithms verbatim alongside controlled falsification diagnostics (0-epoch untrained baselines, synthetic uniform random noise, leak-free inference, Bayes-optimal 1st-order Markov upper bounds, multi-seed statistical tests, and graph-structure audits).

## Key Results at a Glance

- **Exact Upstream Reproduction:** Both WordNet `Adam-VAPO` (`d0 = 0.9996`, avg `0.9999`) and `GIST-VAPO` (`d18 = 0.3740`, `d17 = 0.0684`, `d0 = 1.0000`, `612,601` updates / `22,305,719` no-changes) reproduce published notebook outputs with **`0.0000` maximum absolute difference** across all 19 depths.
- **Target Leakage Confirmed (`100.00%` on Random Noise):** Passing pure uniform random integers `Rand[0, 10)` into the trained WordNet `Adam-VAPO` evaluator yields **`1.0000` (`100.00%`)** on depths `d6–d0` (beating WordNet's `0.9996` at `d0`). Uniform random integers across all 409 classes (`Rand[0, 409)`, chance = `0.24%`) score **`61.65%`** at `d0`. Under leak-free inference, accuracy drops to **`0.11%`** at `d0` and **`0.00%`** full-path exact match.
- **Zero-Shot "Biology → Language" Transfer Falsified:** On depths `d7–d0` (`93.08% → 100.00%`), the NCBI Mammalia model's WordNet accuracy is identical to 4 decimal places to an **untrained 0-epoch model** and to the **zero-padding fraction (`ZeroFrac`)**. At `d16`, pure unpadded random noise scores **`99.12%`** vs. WordNet's `66.62%`.
- **Baseline Suite Invalidated on Both Sides:** Flat/hierarchical baselines (`SGD-LogReg`, `MLP`, `Hierarchical-NB`, `Huffman-Softmax`) score `0.0000` solely because `y = np.arange(N)` yields **`|y_tr ∩ y_te| = 0`**; conversely, per-depth LightGBM/XGBoost baselines leak the target column `X[:, depth]` inside the input matrix `X` (causal leak-free LightGBM drops to `2.35%–10.14%` on `d5–d0`).
- **GOHiPaN, HiPaQ, Tab-HiPaN & Math Discrepancies Confirmed:**
  - Gene Ontology parser silently overwrites **`19,367 / 57,458` (`33.71%`)** `is_a:` edges; `ProteinNode` stores only `['id']`.
  - `HiPaQ` invariants remain bit-for-bit identical after corrupting or deleting `model.heads`.
  - `Tab-HiPaN` Wine Quality gain vanishes over 10 splits (transductive mean Δ = `-0.0023`, `p = 0.463`; inductive mean Δ = `+0.0037`, `p = 0.264`), and C-VAE `MinMaxScaler` destroys ultrametric structure (`Spearman ρ = -0.0048`, `32.36%` triangle-inequality violations).
  - WordNet recursive `_build_tree` duplicates `22.97%` of leaf entries, causing **`35.10%` (`3,944 / 11,235`)** train/test synset overlap on an 85/15 split.

## Full Scientific Report

Read the complete report with tables, statistical tests, provenance, and figures in **[`REPRODUCTION_REPORT.md`](REPRODUCTION_REPORT.md)**.

## Directory Structure

```text
reproduction/
├── README.md                              # This overview
├── REPRODUCTION_REPORT.md                 # Full peer-review-style reproduction & audit report
├── requirements.txt                       # Pinned Python package versions
├── scripts/
│   ├── 00_collect_provenance.py           # OS, CPU, Python, package versions, git HEAD, notebook SHA-256
│   ├── 01_exp_wordnet_gist.py             # WordNet HiPaN-DS (GIST-VAPO) re-run & diagnostics
│   ├── 02_exp_wordnet_adam_and_baselines.py # WordNet HiPaN (Adam-VAPO) + Baseline Suite + GBM leak audit
│   ├── 03_exp_ncbi_and_transfer.py        # NCBI Mammalia & Biology->Language transfer falsification
│   ├── 04_exp_go_hipan.py                 # GOHiPaN (Adam-VAPO) & GOHiPaN-DS (GIST-VAPO) + GO DAG audit
│   ├── 05_exp_new_applications.py         # HiPaQ weight-destruction & Tab-HiPaN multi-seed / MinMaxScaler audit
│   ├── 06_exp_math_discrepancies.py       # Parameter formula, data types, ultrametric tautology, WordNet DAG overlap
│   └── 07_generate_figures.py             # Reproduces all figures in figures/
├── results/
│   ├── environment_provenance.json        # Recorded environment & SHA-256 hashes
│   ├── exp01_wordnet_gist.json            # Structured metrics for Experiment 1
│   ├── exp02_wordnet_adam_baselines.json  # Structured metrics for Experiment 2
│   ├── exp03_ncbi_transfer.json           # Structured metrics for Experiment 3
│   ├── exp04_go_hipan.json                # Structured metrics for Experiment 4
│   ├── exp05_new_applications.json        # Structured metrics for Experiment 5
│   ├── exp06_math_discrepancies.json      # Structured metrics for Experiment 6
│   └── logs/                              # Verbatim stdout logs from each experiment
└── figures/
    ├── fig1_leakage_per_depth.png
    ├── fig2_transfer_vs_noise.png
    ├── fig3_baseline_and_gbm_leak.png
    └── fig4_tabhipan_and_minmax.png
```

## Quickstart

```bash
pip install -r reproduction/requirements.txt
python reproduction/scripts/00_collect_provenance.py
python reproduction/scripts/01_exp_wordnet_gist.py
python reproduction/scripts/02_exp_wordnet_adam_and_baselines.py --epochs 20
python reproduction/scripts/03_exp_ncbi_and_transfer.py
python reproduction/scripts/04_exp_go_hipan.py
python reproduction/scripts/05_exp_new_applications.py
python reproduction/scripts/06_exp_math_discrepancies.py
python reproduction/scripts/07_generate_figures.py
```
