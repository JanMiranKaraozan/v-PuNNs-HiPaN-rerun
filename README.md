# v-PuNNs-HiPaN-rerun

**Independent Reproduction & Verification Audit of `ReFractals/v-PuNNs-HiPaN` (`arXiv:2508.01010v2`)**

This repository is a verification fork/rerun of [`ReFractals/v-PuNNs-HiPaN`](https://github.com/ReFractals/v-PuNNs-HiPaN) (commit `13a636c274e7eb1e723bd01fcaa03c64113f4ca4`), companion code to *"v-PuNNs: van der Put Neural Networks for Transparent Ultrametric Representation Learning"* (`arXiv:2508.01010v2`).

All five original `.ipynb` notebooks in the repository root are preserved **completely unmodified**. This repository adds:
- **[`AUDIT_REPORT.md`](AUDIT_REPORT.md)** — Detailed code-level audit of target leakage, disjoint baseline labels, unused weights, and paper-to-code discrepancies.
- **[`reproduction/`](reproduction/README.md)** — Self-contained, deterministic reproduction scripts, structured JSON results, verbatim execution logs, and diagnostic figures.
- **[`reproduction/REPRODUCTION_REPORT.md`](reproduction/REPRODUCTION_REPORT.md)** — Full peer-review-style empirical verification report.

---

## Summary of Findings

| Area | Upstream Claim / Reported Metric | Independent Re-run & Controlled Diagnostic |
| :--- | :--- | :--- |
| **WordNet `Adam-VAPO`** | `d0 = 0.9996`, avg `0.9999` | Exact re-run reproduces `0.9996` (`max \|Δ\| = 0.0000`). However, `TwoLogitCEHead.predict` receives `target_digit`: pure uniform random noise `Rand[0, 10)` scores **`1.0000` (`d6–d0`)**, `Rand[0, 409)` scores **`0.6165`** at `d0`, and leak-free inference collapses to **`0.0011`** (`d0`) / **`0.0000`** (full path). |
| **WordNet `GIST-VAPO`** | `d18 = 0.3740`, `d17 = 0.0684`, `d0 = 1.0000` | Exact re-run reproduces all 19 depths (`max \|Δ\| = 0.0000`, `612,601` updates / `22,305,719` no-changes). At `d17` (the sole non-leaky `DenseMSEHead` layer), trained accuracy (`0.0684`) is **worse than a 0-epoch untrained model (`0.1462`)**. Full-path leak-free accuracy is **`0.0000`**. |
| **Zero-Shot Bio → Language** | NCBI Mammalia → WordNet `d7–d0`: `0.9308 → 1.0000` | Identical to 4 decimal places to an **untrained 0-epoch model** and to the zero-padding fraction (`ZeroFrac`). At `d16`, pure unpadded random noise `Rand[0, 10)` scores **`0.9912`** vs. WordNet's `0.6662`. |
| **Baseline Comparisons** | Flat/hierarchical baselines `0.0000`; LGBM `0.9595` | `SGD-LogReg`, `MLP-256`, `Hierarchical-NB`, and `Huffman-Softmax` score `0.0000` because `y = np.arange(N)` yields **`\|y_tr ∩ y_te\| = 0`**. Conversely, per-depth LightGBM/XGBoost leak `X[:, depth]` in `X`; causal leak-free LightGBM drops to **`0.0235–0.1014`** on `d5–d0`. |
| **`GOHiPaN` (Gene Ontology)** | `Adam d0 = 1.0000`; `GIST d13 = 1.0000` | `ProteinNode` stores only `['id']` (no biological features). OBO parser overwrites **`19,367 / 57,458` (`33.71%`)** `is_a:` edges across `14,673` multi-parent GO terms. Leak-free full-path accuracy is **`0.0000`**. |
| **`HiPaQ` & `Tab-HiPaN`** | `HiPaQ` invariants; Wine Quality `+0.0041` | `HiPaQ` outputs are bit-for-bit identical after corrupting or deleting `model.heads`. `Tab-HiPaN` gain vanishes over 10 seeds (transductive Δ = `-0.0023`, `p = 0.463`; inductive Δ = `+0.0037`, `p = 0.264`), and C-VAE `MinMaxScaler` destroys ultrametric structure (`ρ = -0.0048`, `32.36%` triangle-inequality violations). |
| **Math & Graph Audits** | `(p^K - 1)/(p - 1)` cited as `3.02 × 10^6`; tree leaves | Actual `(409¹⁸ - 1)/408 = 2.51 × 10⁴⁴` (code uses `P + P² + 17P(P+1) = 3,018,420`). WordNet recursive `_build_tree` duplicates `22.97%` of leaf entries, causing **`35.10%` (`3,944 / 11,235`)** train/test synset overlap on an 85/15 split. |

---

## Diagnostic Figures

| Leakage & Noise Across Depths | Bio → Language Transfer vs. Noise |
| :---: | :---: |
| ![Leakage per depth](reproduction/figures/fig1_leakage_per_depth.png) | ![Transfer vs noise](reproduction/figures/fig2_transfer_vs_noise.png) |

| Baseline Disjoint Labels & GBM Leak | Tab-HiPaN Multi-Seed & MinMaxScaler |
| :---: | :---: |
| ![Baseline and GBM leak](reproduction/figures/fig3_baseline_and_gbm_leak.png) | ![Tab-HiPaN and MinMaxScaler](reproduction/figures/fig4_tabhipan_and_minmax.png) |

---

## Quickstart (Re-running the Reproduction Suite)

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

See [`reproduction/README.md`](reproduction/README.md) for the full directory layout and [`reproduction/REPRODUCTION_REPORT.md`](reproduction/REPRODUCTION_REPORT.md) for complete tables, environment provenance, and statistical tests.

---

## Repository Structure

```text
.
├── AUDIT_REPORT.md                                                    # Audit of bugs, leakage, and paper-to-code discrepancies
├── README.md                                                          # This file
├── LICENSE                                                            # Upstream license
├── V_PuNN_HiPaN_(Adam_VAPO).ipynb                                     # Unmodified upstream notebook
├── V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb                                  # Unmodified upstream notebook
├── GOHiPaN_(Adam_VAPO)_Proteins_Classifier.ipynb                      # Unmodified upstream notebook
├── GOHiPaN_DS_(GIST_VAPO)_Proteins_Classifier.ipynb                   # Unmodified upstream notebook
├── V_PuNNs_HiPaN_New_Applications_and_Potentialities_(with_GIST_VAPO).ipynb # Unmodified upstream notebook
└── reproduction/                                                      # Independent reproduction & diagnostic suite
    ├── README.md
    ├── REPRODUCTION_REPORT.md
    ├── requirements.txt
    ├── scripts/
    ├── results/
    └── figures/
```
