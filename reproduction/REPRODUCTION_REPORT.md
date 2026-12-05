# Independent Empirical Reproduction and Audit of v-PuNNs / HiPaN (`arXiv:2508.01010v2`)

**Repository Audited:** `ReFractals/v-PuNNs-HiPaN` (commit `13a636c274e7eb1e723bd01fcaa03c64113f4ca4`)  
**Companion Paper:** G. L. R. N'guessan, *"v-PuNNs: van der Put Neural Networks for Transparent Ultrametric Representation Learning"*, `arXiv:2508.01010v2` (2025)  
**Audit Date (UTC):** 2026-12-05  
**Companion Issue:** [`AUDIT_REPORT.md`](../AUDIT_REPORT.md)

---

## Executive Summary

This report documents a full, independent empirical re-run and controlled diagnostic audit of all five Jupyter notebooks published in `ReFractals/v-PuNNs-HiPaN`. Our objective is twofold:

1. **Exact Reproduction:** Execute the upstream training and evaluation logic verbatim (matching random seeds, hyperparameters, and data splits) to verify whether the published outputs are reproducible from the released code.
2. **Controlled Verification:** Subject every claimed result (WordNet accuracy, NCBI Mammalia accuracy, zero-shot Biology→Language transfer, baseline comparisons, Gene Ontology protein classification, HiPaQ invariants, Tab-HiPaN predictive gain, and ultrametricity) to falsification controls—including untrained (0-epoch) models, uniform random noise inputs, leak-free inference, Bayes-optimal 1st-order Markov upper bounds, multi-seed statistical testing, and structural graph audits.

**Principal Verdict:** **All six core audit findings in [`AUDIT_REPORT.md`](../AUDIT_REPORT.md) are empirically confirmed**, and **three additional quantitative defects** were uncovered during execution:

1. **Exact upstream reproduction confirms the target-leakage mechanism:** We reproduce the upstream WordNet per-depth accuracies with **`0.0000` maximum absolute difference across all 19 depths** for both `HiPaN (Adam-VAPO)` (`d0 = 0.9996`, avg `0.9999`) and `HiPaN-DS (GIST-VAPO)` (matching exact update counts `612,601` / `22,305,719`, `d17 = 0.0684`, `d0 = 1.0000`).
2. **Random noise achieves 100.00% accuracy under the upstream evaluator:** When pure uniform random integers `Rand[0, 10)` are passed to the trained WordNet `Adam-VAPO` evaluator, the model scores **`100.00%` (`1.0000`) on depths `d6` through `d0`**—*outperforming* WordNet (`0.9996`) at `d0`. Even uniform random integers over all 409 classes (`Rand[0, 409)`, chance = `0.24%`) achieve **`61.65%`** at `d0` (252× chance). Under leak-free inference (removing `target_digit` from `.predict()`), accuracy collapses to **`0.11%`** at `d0` and **`0.00%`** full-path exact match.
3. **Zero-shot "Biology → Language" transfer is an artifact of zero-padding and target echoing:** On `d7–d0` (`93.08% → 100.00%`), the NCBI-trained model's accuracy on WordNet is **identical to 4 decimal places** to a completely untrained 0-epoch model (`k = 0`) and identical to the fraction of zero-padded digits (`ZeroFrac`). On `d16`, pure unpadded random noise `Rand[0, 10)` achieves **`99.12%`** vs. WordNet's `66.62%`.
4. **Baseline suite suffers from two complementary defects:** Flat and hierarchical baselines (`SGD-LogReg`, `MLP-256`, `Hierarchical-NB`, `Huffman-Softmax`) score `0.0000` solely because `y = np.arange(len(X_digits))` creates zero class overlap between train and test (`|set(y_tr) ∩ set(y_te)| = 0`). **New finding:** Conversely, the per-depth LightGBM/XGBoost baselines score `96%–99%` because `run_gbm_per_depth` includes the target column `X[:, depth]` directly inside the input feature matrix `X`; restricting LightGBM to strict ancestor columns collapses `d5–d0` to `2.35%–10.14%`.
5. **New finding — WordNet DAG-to-tree duplicate leaf train/test contamination:** Recursive `_build_tree` lacks a `visited` set, inflating `57,692` unique WordNet leaf synsets into `74,897` leaf entries (`22.97%` duplicates) and placing **`35.10%` (`3,944 / 11,235`)** of test leaf entries as exact synset duplicates already present in the training split.
6. **New finding — Gene Ontology DAG destruction quantified:** Parsing `go-basic.obo` with `parent_of[current_id] = ...` silently overwrites **`19,367` of `57,458` (`33.71%`) `is_a:` relationships** across `14,673` multi-parent GO terms.

---

### Master Verification Matrix

| Audit Claim | Source Notebook(s) | Script | Published Value | Verbatim Re-run | Controlled Diagnostic | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1a. Target leakage in `Adam-VAPO` WordNet** | `V_PuNN_HiPaN_(Adam_VAPO).ipynb` (Cell 2) | [`02_exp_wordnet_adam_and_baselines.py`](scripts/02_exp_wordnet_adam_and_baselines.py) | `d0 = 0.9996`, avg `0.9999` | `d0 = 0.9996`, avg `0.9999` (`max \|Δ\| = 0.0000`) | `Rand[0,10)` = **`1.0000`** (`d6–d0`); `Rand[0,409)` = **`0.6165`** (`d0`); Leak-free `d0` = **`0.0011`**, full-path = **`0.0000`** | **CONFIRMED** |
| **1b. Target leakage & cliff at non-leaky `d17` in `GIST-VAPO` WordNet** | `V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb` (Cells 1–2) | [`01_exp_wordnet_gist.py`](scripts/01_exp_wordnet_gist.py) | `d18 = 0.3740`, `d17 = 0.0684`, `d0 = 1.0000` | `d18 = 0.3740`, `d17 = 0.0684`, `d0 = 1.0000` (`max \|Δ\| = 0.0000`) | True full-path = **`0.0391`** (leaky) / **`0.0000`** (leak-free & Bayes-Markov); 0-epoch `d0` = **`1.0000`** (= `ZeroFrac`); `Rand[0,10)` = **`1.0000`** at `d16–d15` | **CONFIRMED** |
| **1c. Cross-domain Biology→Language transfer artifact** | `V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb` (Cells 3–4) | [`03_exp_ncbi_and_transfer.py`](scripts/03_exp_ncbi_and_transfer.py) | `d7–d0`: `0.9308 → 1.0000` | `d7–d0`: `0.9308 → 1.0000` | Untrained 0-epoch→WN `d7–d0`: **`0.9308 → 1.0000`** (exact match to `ZeroFrac`); `Bio→Rand[0,10)` at `d16` = **`0.9912`** vs. WN `0.6662`; full-path = **`0.0000`** (leak-free) | **CONFIRMED** |
| **2. Absence of biological features & GO DAG overwriting** | `GOHiPaN_(Adam_VAPO)` & `GOHiPaN_DS_(GIST_VAPO)` (Cell 1) | [`04_exp_go_hipan.py`](scripts/04_exp_go_hipan.py) | Adam `d0 = 1.0000`; GIST `d1 = 0.0328`, `d13 = 1.0000` | Adam `d0 = 1.0000`; GIST `d1 = 0.1075`, `d11 = 1.0000` | **`19,367 / 57,458` (`33.71%`)** `is_a:` edges overwritten; `ProteinNode` attrs = `['id']` only; Adam `Rand[0,10)` = **`1.0000`** (`d3–d0`), leak-free full-path = **`0.0000`** | **CONFIRMED** |
| **3a. Disjoint singleton baseline labels** | `V_PuNN_HiPaN_(Adam_VAPO).ipynb` (Cell 4) | [`02_exp_wordnet_adam_and_baselines.py`](scripts/02_exp_wordnet_adam_and_baselines.py) | All 4 models: `0.0000` | All 4 models: `0.0000` | Full dataset `\|y_tr ∩ y_te\|` = **`0`**; under valid shared-label task (`d0` from ancestors), models score **`0.1141–0.2335`** | **CONFIRMED** |
| **3b. (New) Per-depth GBM target-in-features leakage** | `V_PuNN_HiPaN_(Adam_VAPO).ipynb` (Cell 4) | [`02_exp_wordnet_adam_and_baselines.py`](scripts/02_exp_wordnet_adam_and_baselines.py) | LGBM avg `0.9595`, `d0 = 0.9001` | Re-run leaky LGBM avg `0.7519` (15 rounds) | Leak-free causal LGBM (`X[:, :depth]`): `d5–d0` collapse to **`0.0235–0.1014`** (`d0 = 0.0792`) | **NEW FINDING** |
| **4a. Unused trained weights & relabeling sensitivity in `HiPaQ`** | `V_PuNNs_HiPaN_New_Applications...ipynb` (Cells 1–5) | [`05_exp_new_applications.py`](scripts/05_exp_new_applications.py) | Demo invariants: `0, 1331, 1452, 2904, 5897` | Exact 5/5 match | Identical before `fit()`, after `fit()`, after corrupting `model.heads`, and after **`del model.heads`**; node renaming alters invariant | **CONFIRMED** |
| **4b. `Tab-HiPaN` transductive leakage & C-VAE `MinMaxScaler`** | `V_PuNNs_HiPaN_New_Applications...ipynb` (Cells 6, 8, 9) | [`05_exp_new_applications.py`](scripts/05_exp_new_applications.py) | Seed 42: `0.6898 → 0.6939` (`+0.0041`) | Seed 42: `0.6898 → 0.6939` (`+0.0041`) | 10-seed transductive mean Δ = **`-0.0023`** (`p = 0.463`), inductive mean Δ = `+0.0037` (`p = 0.264`); `MinMaxScaler` vs. `\|x-y\|_3`: **`ρ = -0.0048`** (`p = 0.497`), **`32.36%`** ultrametric violations | **CONFIRMED** |
| **5a. Parameter formula & data-type discrepancies** | Paper `arXiv:2508.01010v2` & all 5 notebooks | [`06_exp_math_discrepancies.py`](scripts/06_exp_math_discrepancies.py) | Formula `(p^K-1)/(p-1)` cited as `3.02 × 10^6` | Code formula `P + P² + 17P(P+1) = 3,018,420` | Exact `(409¹⁸-1)/408 = 2.51 × 10⁴⁴` (38 orders of magnitude off); 0 notebooks use `Q_p` objects or leaky `α = 0.01` | **CONFIRMED** |
| **5b. Ultrametric triangle-inequality tautology** | `V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb` (Cell 10) | [`06_exp_math_discrepancies.py`](scripts/06_exp_math_discrepancies.py) | `0` violations on WordNet | `0 / 100,000` on WordNet `_encode_path` | **`0 / 100,000`** violations on uniform random integers `[0, 10¹²)` (tautological property of `Z` under `\|x-y\|_p`) | **CONFIRMED** |
| **5c. (New) WordNet DAG duplicate-leaf train/test contamination** | `V_PuNN_HiPaN_(Adam_VAPO)` & `DS` | [`06_exp_math_discrepancies.py`](scripts/06_exp_math_discrepancies.py) | Reported as tree leaves | `74,897` entries for `57,692` unique synsets | **`17,205` (`22.97%`)** duplicate leaf entries; **`3,944 / 11,235` (`35.10%`)** of test leaves also appear in train (85/15 split) | **NEW FINDING** |

---

## 1. Provenance, Environment, and Experimental Protocol

All experiments were executed from a clean checkout of `ReFractals/v-PuNNs-HiPaN` at commit `13a636c274e7eb1e723bd01fcaa03c64113f4ca4` without modifying any original `.ipynb` file. Complete machine-readable provenance is recorded in [`results/environment_provenance.json`](results/environment_provenance.json).

- **OS & Hardware:** Windows 10 (`10.0.19045-SP0`), x86_64 (`Intel64 Family 6 Model 142 Stepping 9`), 4 logical CPUs
- **Python & Libraries:** Python `3.14.7`, `numpy==2.5.4`, `scipy==1.18.1`, `pandas==3.1.1`, `scikit-learn==1.9.1`, `nltk==3.10.4`, `lightgbm==4.7.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `tabulate==0.10.0`, `tqdm==4.70.1`
- **Source Notebook SHA-256 Checksums:**
  - `V_PuNN_HiPaN_(Adam_VAPO).ipynb`: `da999b71d2f5c274e8bc7abc35eb7c7d8e3828b6c33ef5d1247f60509d347016`
  - `V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb`: `e678fb5dd7bd7cd8e959a51675a5a63c476cbcee2871876b34dc2b0cb751768a`
  - `GOHiPaN_(Adam_VAPO)_Proteins_Classifier.ipynb`: `70eccdd52ccc41d43e58857b142c8643dcc2bd7f43521309d5378f9ff6e5b02f`
  - `GOHiPaN_DS_(GIST_VAPO)_Proteins_Classifier.ipynb`: `4aab33b27b6733d2199ac3644a2b7504378fb57cc084ad4eb70f0def5d12e91c`
  - `V_PuNNs_HiPaN_New_Applications_and_Potentialities_(with_GIST_VAPO).ipynb`: `f93c7eed27acb0d6846fe0e1494ab5bc178022df635ec976ef198ee09742a6c3`

**Transparent Dataset Notes:**
- **WordNet 3.0** (`nltk` corpus) and **UCI White Wine Quality** (`winequality-white.csv`, `n = 4,898`) are static datasets and reproduced upstream metrics to 4 decimal places.
- **NCBI Taxonomy** (`taxdump.tar.gz`) is a live database; between the author's June 2025 run (`11,221` Mammalia leaves, `P = 281`) and our December 2026 run (`11,672` leaves, `P = 307`), minor taxonomy additions occurred while preserving every structural and behavioral property.
- **Gene Ontology** (`GOHiPaN` / `GOHiPaN-DS`): The upstream notebooks download the 29.04 GB `goa_uniprot_all.gaf.gz` file and immediately filter it to `TARGET_TAXON = 'taxon:9606'` (Homo sapiens). We instead downloaded the official EBI GOA human file `goa_human.gaf.gz` (11.09 MB, `taxon:9606`) together with `go-basic.obo` (32.23 MB). Both `GOHiPaN` and `GOHiPaN-DS` architectures, optimizers, and evaluators were executed verbatim.

---

## 2. Target Leakage and Zero-Padding Artifacts in WordNet (Experiments 1 & 2)

### 2.1 Mechanism of Target Leakage
In both `Adam-VAPO` and `GIST-VAPO`, every deep layer uses `TwoLogitCEHead.predict`, which receives the **ground-truth test digit** (`target_digit` / `t_digit`) as a function argument, indexes `self.good_predictors[target_digit]`, and directly returns `target_digit` whenever `good_predictors[target_digit]` is closer to `target_digit` than the shared scalar `other_predictor`:

```python
# V_PuNN_HiPaN_(Adam_VAPO).ipynb (Cell 2)
def predict(self, target_digit):
    v_good, v_other = self.good_predictors[target_digit].v, self.other_predictor.v
    return target_digit if -self.temp*(v_good-target_digit)**2 > -self.temp*(v_other-target_digit)**2 else round(v_other)%self.prime_P
```

In `Adam-VAPO`, even `depth == 0` (`heads[0][target_digit]`) and `depth == 1` (`DenseMSEHead.predict(target_index)`) index their parameters by the ground-truth digit. In `GIST-VAPO`, **`depth == 1` (`DenseMSEHead.predict(parent_digit)`) is the sole layer in the entire repository that does not receive the target digit at test time.**

### 2.2 Experiment 1: `V_PuNN_HiPaN_DS_(GIST_VAPO)` on WordNet
Executing `HiPaN_DS` verbatim (`SEED=42, EPOCHS=10, TAU=0.5, TRAIN_FRAC=0.85`, 74,897 leaf entries, `P = 409`, `max_depth = 18`) took `244.9s` and matched the author's published notebook **exactly**:
- Exact training-inspector counts: **`612,601` updates** and **`22,305,719` no-change decisions** (published: `612,601` / `22,305,719`).
- Maximum absolute accuracy difference across all 19 depths: **`0.0000`**.

| Depth | Published | Re-run (Leaky) | 0-Epoch (Leaky) | `Rand[0,10)` (Leaky) | Leak-Free (`other`) | Bayes-Markov UB | `ZeroFrac` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d18` (leaf) | 0.3740 | **0.3740** | 0.2279 | 0.1965 | 0.2279 | 0.2279 | 0.2279 |
| **`d17` (non-leaky)** | **0.0684** | **0.0684** | **0.1462** | 0.0762 | **0.0684** | **0.1452** | 0.1462 |
| `d16` | 0.9912 | 0.9912 | 0.1089 | **1.0000** | 0.1089 | 0.1943 | 0.1089 |
| `d15` | 0.9965 | 0.9965 | 0.1188 | **1.0000** | 0.1188 | 0.3121 | 0.1188 |
| `d14` | 0.9979 | 0.9979 | 0.1424 | **0.9787** | 0.1424 | 0.4310 | 0.1424 |
| `d13` | 0.9991 | 0.9991 | 0.1933 | **0.9388** | 0.1933 | 0.4981 | 0.1933 |
| `d10` | 0.9998 | 0.9998 | 0.5644 | 0.4611 | 0.5644 | 0.8569 | 0.5644 |
| `d5` | 1.0000 | 1.0000 | 0.9807 | 0.1391 | 0.9807 | 0.9996 | 0.9807 |
| `d1` | 1.0000 | 1.0000 | 0.9996 | 0.1121 | 0.9996 | 1.0000 | 0.9996 |
| `d0` (pad) | 1.0000 | **1.0000** | **1.0000** | 0.1009 | **1.0000** | **1.0000** | **1.0000** |
| **True Full-Path** | *not reported* | **0.0391** | **0.0000** | **0.0000** | **0.0000** | **0.0000** | — |

Key mechanistic findings from Experiment 1 ([`results/exp01_wordnet_gist.json`](results/exp01_wordnet_gist.json)):
1. **The sole non-leaky layer (`d17`, `DenseMSEHead`) performs worse than doing nothing:** Trained accuracy is **`6.84%`**, less than half of the untrained 0-epoch model (`14.62%`, which always predicts `0`).
2. **Exact explanation of `d18 = 0.3740`:** `GISTScalar` starts at `k = 0` and tests only `k ± 1` under a 0/1 step loss (`0.0 if k % P == target else 1.0`). Thus `k` can only reach `{0, 1, P-1 = 408}`. On the test split, the exact fraction of leaves with `digits[0] ∈ {0, 1, 408}` is **`0.3740`**—explaining `d18` to 4 decimal places.
3. **Zero-padding inflates `d0` to `100.00%` without training:** Because `_encode_path` writes digits leaf-to-root and pads with zeros up to `max_depth = 18`, `100.00%` of test leaves have `d0 = 0`, `99.96%` have `d1 = 0`, and `98.07%` have `d5 = 0`. An untrained 0-epoch model scores `1.0000` at `d0` and `0.6649` average over `d16–d0`.
4. **Random noise achieves `100.00%` on leaky layers:** Pure uniform random digits `Rand[0, 10)` score **`1.0000`** at `d16` and `d15`, **`0.9787`** at `d14`, and **`0.9388`** at `d13`.
5. **True full-path exact match collapses to `0.00%`:** Even with leaky `TwoLogitCEHead`, full-path exact match across all 19 digits is only **`3.91%`** (bottlenecked by `d17`); under leak-free inference—and even under the theoretical Bayes-optimal 1st-order Markov upper bound `argmax_c P_train(d_k = c | d_{k-1})`—true full-path exact match is **`0.0000` (`0.00%`)**.

### 2.3 Experiment 2 (Part A): `V_PuNN_HiPaN_(Adam_VAPO)` on WordNet
Executing `HiPaN (Adam-VAPO)` verbatim (`SEED=42, LR_WARM=0.03, LR_FINE=0.015, E_WARM=8, TAU=0.5, TRAIN_FRAC=0.70, VAL_FRAC=0.15`, `num_params = 3,018,420`) reached the **exact published metrics immediately after warmup** (`47.3s`, 0 fine-tuning epochs: `d0 = 0.9996`, avg `0.9999`) and remained completely stationary across fine-tuning epochs 1, 5, 10, and 20 (`max |Δ| = 0.0000` against all 19 published depths).

| Depth | Published | Re-run (20 ep) | 0-Epoch | `Rand[0,10)` (Leaky) | `Rand[0,409)` (Leaky) | Leak-Free (`other`) | Bayes-Markov UB | `ZeroFrac` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d18` (pad) | 1.0000 | 1.0000 | 1.0000 | 0.1047 | 0.0019 | 1.0000 | 1.0000 | 1.0000 |
| `d10` | 1.0000 | 1.0000 | 0.8471 | 0.7355 | 0.0253 | 0.0000 | 0.9170 | 0.8471 |
| `d6` | 0.9998 | 0.9998 | 0.3276 | **1.0000** | 0.0943 | 0.0015 | 0.6055 | 0.3276 |
| `d5` | 0.9999 | 0.9999 | 0.1933 | **1.0000** | 0.1405 | 0.0013 | 0.4640 | 0.1933 |
| `d4` | 0.9998 | 0.9998 | 0.1424 | **1.0000** | 0.1752 | 0.0018 | 0.4160 | 0.1424 |
| `d3` | 0.9996 | 0.9996 | 0.1188 | **1.0000** | 0.2395 | 0.0024 | 0.3078 | 0.1188 |
| `d2` | 0.9999 | 0.9999 | 0.1088 | **1.0000** | 0.3354 | 0.0041 | 0.2490 | 0.1088 |
| `d1` | 0.9998 | 0.9998 | 0.1462 | **1.0000** | 0.4308 | 0.0006 | 0.1913 | 0.1462 |
| `d0` (leaf) | 0.9996 | **0.9996** | 0.2279 | **1.0000** | **0.6165** | **0.0011** | **0.2256** | 0.2279 |
| **True Full-Path** | *not reported* | 0.9986 (leaky) | **0.0000** | 0.0000 | 0.0000 | **0.0000** | **0.0000** | — |

On the seven semantically non-trivial depths (`d6` through `d0`), **pure uniform random noise `Rand[0, 10)` achieves `1.0000` (100.00%) accuracy on every single depth**, surpassing WordNet (`0.9996`) at `d0`. Even uniform random noise over all `P = 409` digits (`chance = 0.24%`) achieves **`61.65%`** at `d0` (252× random chance). Removing `target_digit` from `.predict()` collapses `d0` from `99.96%` to **`0.11%`** and full-path accuracy to **`0.00%`**. Even the Bayes-optimal leak-free Markov upper bound reaches only `22.56%` at `d0` and `0.00%` full-path exact match.

![Per-depth accuracy comparison for WordNet Adam-VAPO and GIST-VAPO](figures/fig1_leakage_per_depth.png)

---

## 3. Falsification of Zero-Shot "Biology → Language" Transfer (Experiment 3)

In `V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb` (Cells 3–4), a `HiPaN-DS` model is trained exclusively on the **NCBI Mammalia** taxonomy (`tax_id = 40674`, 15 epochs) and evaluated zero-shot on **English WordNet** nouns (`57,692` leaves via BFS), where it reports accuracies rising from `66.89%` (`d16`) to `100.00%` (`d0`), interpreted as cross-domain universal hierarchical generalization.

Our re-run ([`results/exp03_ncbi_transfer.json`](results/exp03_ncbi_transfer.json)) confirms both the NCBI Mammalia results (sole non-leaky `d13` = `0.0423` vs. published `0.0398`; full-path leak-free = `0.0000`) and the transfer table, while three falsification controls completely refute the generalization claim:

| Depth | Published (`Bio→WN`) | Re-run (`Bio→WN`) | **0-Epoch Untrained `→WN`** | **`Bio→RandTree`** | **`Bio→Rand[0,10)`** | **`Bio→WN` (Leak-Free)** | **`WN ZeroFrac`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d18` | 0.3744 | 0.3744 | 0.2311 | 0.2001 | 0.1999 | 0.2311 | 0.2311 |
| `d17` (non-leaky) | 0.0418 | 0.0501 | **0.1432** | 0.0902 | 0.0921 | 0.0501 | 0.1432 |
| `d16` | 0.6689 | 0.6662 | 0.1145 | **0.9898** | **0.9912** | 0.1145 | 0.1145 |
| `d15` | 0.5130 | 0.5054 | 0.1357 | **0.7992** | **0.8004** | 0.1357 | 0.1357 |
| `d10` | 0.7834 | 0.7834 | 0.7015 | 0.6931 | 0.1624 | 0.7015 | 0.7015 |
| `d7` | **0.9308** | **0.9308** | **0.9308** | 0.9287 | 0.1117 | **0.9308** | **0.9308** |
| `d6` | **0.9582** | **0.9582** | **0.9582** | 0.9593 | 0.1076 | **0.9582** | **0.9582** |
| `d5` | **0.9749** | **0.9749** | **0.9749** | 0.9767 | 0.1147 | **0.9749** | **0.9749** |
| `d4` | **0.9863** | **0.9863** | **0.9863** | 0.9873 | 0.1051 | **0.9863** | **0.9863** |
| `d3` | **0.9921** | **0.9921** | **0.9921** | 0.9927 | 0.0956 | **0.9921** | **0.9921** |
| `d2` | **0.9970** | **0.9970** | **0.9970** | 0.9974 | 0.0973 | **0.9970** | **0.9970** |
| `d1` | **0.9995** | **0.9995** | **0.9995** | 0.9995 | 0.0977 | **0.9995** | **0.9995** |
| `d0` | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 0.0993 | **1.0000** | **1.0000** |
| **True Full-Path** | *not reported* | **0.0015** | **0.0000** | **0.0000** | **0.0000** | **0.0000** | — |

Two separate artifacts fully explain the published curve:
- **Depths `d7–d0` (`93.08% → 100.00%`):** `Published`, `Bio→WN`, `0-Epoch Untrained→WN`, `Bio→WN (Leak-Free)`, and `WN ZeroFrac` are **identical to four decimal places**. Moreover, because the NCBI model has `max_depth = 14` while WordNet has `max_depth = 18`, the deepest WordNet heads (`d1`, `d0`) are never even loaded from NCBI weights—they remain at initial `k = 0`, which predicts `0` on `99.95%–100.00%` zero-padded digits.
- **Depths `d16–d15`:** Pure unpadded uniform random digits `Rand[0, 10)` achieve **`99.12%`** (`d16`) and **`80.04%`** (`d15`)—beating English WordNet by **+32.5 and +29.5 percentage points**—because any small integer `t_digit` previously visited in NCBI is echoed back by `TwoLogitCEHead.predict`.

![Falsification of Biology to Language zero-shot transfer](figures/fig2_transfer_vs_noise.png)

---

## 4. Baseline Suite Disjoint Labels & GBM Feature Leakage (Experiment 2, Part B)

### 4.1 Disjoint Singleton Label Space (`SGD-LogReg`, `MLP-256`, `Hierarchical-NB`, `Huffman-Softmax`)
In `V_PuNN_HiPaN_(Adam_VAPO).ipynb` Cell 4, `prepare_data` sets `y = np.arange(len(X_digits))`, assigning every row a unique integer class ID before splitting into `train_indices` (`52,427`) and `test_indices` (`11,236`). Programmatic verification on 100% of the WordNet dataset confirms:
- **`|set(y_tr) ∩ set(y_te)| = 0`** (zero shared classes between train and test).

Because no test label ever appears in the training set, it is mathematically impossible for any classifier trained on `y_tr` to score above `0.0000`. Running all four upstream baselines via `prepare_data(..., subset_frac=0.05)` reproduces **`0.0000`** across all four models. When evaluated on a valid, leak-free shared-label task (predicting the same target `d0` from ancestor digits `X[:, :-1]` only), the exact same models immediately achieve **`11.41%` (`SGD-LogReg`)**, **`20.86%` (`MLP`)**, and **`23.35%` (`Hierarchical-NB`)**—matching the Bayes-Markov upper bound (`22.56%`).

### 4.2 New Finding: Target Column Leakage in Per-Depth LightGBM / XGBoost Baselines
While the four flat/hierarchical baselines scored `0.0000`, the notebook's per-depth LightGBM (`0.9595` avg, `0.9001` at `d0`) and XGBoost (`0.9925` avg, `0.9041` at `d0`) ensembles achieved high accuracy. Inspecting `run_gbm_per_depth` (Cell 4) reveals why:

```python
y_tr, y_te = X_tr_d[:, depth], X_te_d[:, depth]
dtrain = lgb.Dataset(X_tr_d, label=y_tr)  # X_tr_d STILL CONTAINS column `depth` (== y_tr)!
```

Re-running LightGBM on 100% of the WordNet split (`52,427` train / `11,236` test, 15 boosting rounds) with all columns (`X_tr_d`, leaky) vs. strict causal ancestor columns (`X_tr_d[:, :depth]`, leak-free) demonstrates a dramatic collapse on all non-zero-padded depths:
- `d5`: `0.5381` (leaky) → **`0.0235`** (leak-free causal)
- `d4`: `0.5106` (leaky) → **`0.1014`** (leak-free causal)
- `d3`: `0.4487` (leaky) → **`0.0324`** (leak-free causal)
- `d2`: `0.2941` (leaky) → **`0.0501`** (leak-free causal)
- `d1`: `0.1071` (leaky) → **`0.0331`** (leak-free causal)
- `d0`: `0.2096` (leaky) → **`0.0792`** (leak-free causal)

![Baseline disjoint label space and LightGBM feature leakage](figures/fig3_baseline_and_gbm_leak.png)

---

## 5. Gene Ontology (`GOHiPaN` & `GOHiPaN-DS`, Experiment 4)

Re-running both `GOHiPaN (Adam-VAPO)` and `GOHiPaN-DS (GIST-VAPO)` on `go-basic.obo` + `goa_human.gaf.gz` (`taxon:9606`, root `GO:0003674` `molecular_function`, `10,909` leaves, `max_depth = 11`, `P = 307`) yields ([`results/exp04_go_hipan.json`](results/exp04_go_hipan.json)):

1. **Structural DAG Destruction & Feature Absence:**
   - `48,345` GO terms and `57,458` `is_a:` edges parsed.
   - **`19,367` (`33.71%`) `is_a:` edges** are silently overwritten by `parent_of[current_id] = ...`, discarding multi-parent hierarchy links across **`14,673` GO terms**.
   - `ProteinNode.__dict__` contains exclusively `['id']` (the UniProt accession string)—no amino-acid sequences, domains, or 3D structural descriptors exist anywhere in either notebook.
2. **`GOHiPaN (Adam-VAPO)`:**
   - Upstream leaky re-run reproduces **`1.0000`** at `d11..d2` and `d0`, `0.9988` at `d1` (full-path leaky = `0.9988`).
   - Pure random noise `Rand[0, 10)` achieves **`1.0000` (100.00%)** on `d3, d2, d1, d0` and `0.9084` on `d4`.
   - Leak-free inference collapses to **`0.0006` (`0.06%`)** at `d0` and **`0.0000` (`0.00%`)** full-path exact match (Bayes-Markov UB: `0.1032` at `d0`, `0.0000` full-path).
3. **`GOHiPaN-DS (GIST-VAPO)`:**
   - Sole non-leaky layer `d1` (`DenseMSEHead`) drops to **`0.1075`** (worse than untrained 0-epoch `0.2492`), while leaky `d2..d11` jump immediately to `0.9817..1.0000`.
   - Pure random noise `Rand[0, 10)` scores **`0.9359`** at `d2` and **`0.8968`** at `d3`.
   - Full-path exact match: `0.0086` (leaky) / **`0.0000`** (leak-free & Bayes-Markov).

---

## 6. Auxiliary Applications: `HiPaQ` & `Tab-HiPaN` (Experiment 5)

Results recorded in [`results/exp05_new_applications.json`](results/exp05_new_applications.json):

### 6.1 `HiPaQ` (Quantum States) and Relabeling Non-Invariance
- Re-running Cell 1 (`n_max = 5`, 110 leaves, `P = 11`) reproduces all 5 published invariants verbatim (`0`, `1,331`, `1,452`, `2,904`, `5,897`).
- **Weight-destruction invariance proof:** The 110 leaf embeddings are **bit-for-bit identical** before `model.fit()`, after `model.fit()`, after overwriting every `GISTScalar.k = -999999`, and after **`del model.heads`** completely. The neural weights are never read during invariant generation; the code merely prints `model._encode_path(node)`.
- **Relabeling sensitivity:** In Cells 2–5 (`sorted(children, key=lambda n: n.id)`), renaming a single sibling ID (`A_group → Z_renamed_A_group`) shifts sibling indices and alters the supposedly "canonical" $p$-adic invariants of all unaffected siblings.

### 6.2 `Tab-HiPaN` (Wine Quality Predictive Feature & C-VAE)
- **Exact seed-42 reproduction:** Re-running Cell 8 (`StandardScaler` + Ward `linkage` computed on all `4,898` rows *before* `train_test_split`, no `TabHiPaN` model instantiated) reproduces the published accuracy to 4 decimal places: Baseline **`0.6898`** → Enhanced **`0.6939`** (`+0.0041`).
- **Multi-seed audit (10 splits, seeds `[42, 0..8]`):**
  - Baseline RF (11 physicochemical features): **`0.6805 ± 0.0168`**
  - Upstream Transductive `PAdicEncoder`: **`0.6782 ± 0.0123`** (**mean Δ = `-0.0023`**, paired `t = -0.767`, `p = 0.4629` — negative and statistically indistinguishable from noise; positive in only 4/10 splits)
  - Leak-Free Inductive Control (scaler + Ward linkage fit strictly on `X_train`, test rows mapped to nearest training leaf): **`0.6842 ± 0.0158`** (mean Δ = `+0.0037`, paired `t = 1.191`, `p = 0.2641` — not statistically significant).
- **C-VAE `MinMaxScaler` ultrametric destruction (Cell 9):** Across `19,996` sampled wine pairs, the Spearman rank correlation between the true $3$-adic ultrametric distance $|x_i - x_j|_3$ and the `MinMaxScaler` Euclidean distance $|\text{MinMax}(x_i) - \text{MinMax}(x_j)|$ is **`ρ = -0.0048` (`p = 0.497`, zero correlation)**. Across `10,000` random triplets, raw $3$-adic distances satisfy the strong triangle inequality with **`0 / 10,000` (`0.00%`)** violations, whereas the `MinMaxScaler`-transformed condition scalar violates it in **`3,236 / 10,000` (`32.36%`)** of triplets—completely erasing the ultrametric geometry prior to C-VAE conditioning.

![Tab-HiPaN multi-seed comparison and MinMaxScaler ultrametric destruction](figures/fig4_tabhipan_and_minmax.png)

---

## 7. Paper-to-Code Mathematical & Structural Discrepancies (Experiment 6)

Verified programmatically in [`results/exp06_math_discrepancies.json`](results/exp06_math_discrepancies.json):

1. **Parameter Count Formula Discrepancy (38 Orders of Magnitude):**
   - Paper formula for WordNet (`p = 409, K = 18`): $\sum_{j=0}^{17} 409^j = \frac{409^{18} - 1}{408} = 2.513966 \times 10^{44}$ (a 45-digit integer).
   - Actual code formula in `V_PuNN_HiPaN_(Adam_VAPO).ipynb`: $P + P^2 + 17 P(P + 1) = 409 + 167{,}281 + 2{,}850{,}730 = \mathbf{3{,}018{,}420} = O(K P^2)$.
   - The paper reports `3.02 × 10^6` alongside the exponential formula, an error of **`~10^{37.92}`**.
2. **Absence of $\mathbb{Q}_p$ Arithmetic and Leaky Indicator ($\alpha = 0.01$):**
   - Across all 5 notebooks, parameters are strictly standard Python `float` (`AdamScalar.v`) or `int` (`GISTScalar.k`). Zero notebooks implement $\mathbb{Q}_p$ field arithmetic or the leaky indicator function $\tilde{\chi}_B(x)$ with $\alpha = 0.01$.
3. **Ultrametric Strong Triangle Inequality Check Is Tautological:**
   - Checking `100,000` random triplets under $|x - y|_{409}$ gives `0 / 100,000` violations for WordNet `_encode_path` integers **and `0 / 100,000` violations for completely uniform random integers in `[0, 10^12)`**, because $(\mathbb{Z}, |\cdot|_p)$ is an ultrametric space identically for *any* set of integers.
4. **New Finding — WordNet DAG Duplicate-Leaf Train/Test Contamination:**
   - WordNet nouns form a DAG (`1,422` reachable synsets have multiple hypernyms; `16,636` synsets are visited multiple times during `_build_tree`).
   - Because `_build_tree` uses no `visited` set, `self.all_leaves` accumulates `74,897` entries for only `57,692` unique leaf synsets (**`17,205` duplicates = `22.97%`**), while `self.parent_of[k]` is overwritten to the last-visited parent.
   - Consequently, duplicate leaf entries receive identical encodings and split randomly across train and test: on an 85/15 split (`SEED = 42`), **`3,944 / 11,235` (`35.10%`)** of test leaf entries are exact synsets already present in the training set.

---

## 8. Literature Context: Citation in Salazar et al. (2026, Google DeepMind)

During our audit, we also examined how *Continuous Optimization for $p$-adic Models* (Salazar, Kanevsky, Harvey, Getreuer, & Dixon, Google DeepMind, `arXiv:2609.25501v1`, 2026) cites N'guessan (2025). The citation appears solely in related-work and limitation discussions and **does not validate or reproduce** v-PuNN's empirical claims:

- **Sections 1 & 2 (pp. 1–2):** Classifies N'guessan (2025) under *"real-valued optimization"* and *"perturbed or rounded real optimizer steps"*, contrasting it with native $p$-adic optimization on the Berkovich affine line $\Gamma_p$.
- **Appendix B (pp. 14–15):** Explicitly states: *"We do not run the following published methods. ... Adam–VAPO (N'guessan, 2025) runs Adam on one real latent per weight and rounds it to a base-$p$ digit; its gradient is given for v-PuNN's per-digit heads, which map a parent digit to a child digit in a fixed hierarchy, and its greedy variant compares a digit with its two neighbors modulo $p$."*
- **Appendix A (p. 13):** Mentions N'guessan (2025) only as an example of *"fitting fixed taxonomies"* without endorsing its reported accuracy figures.

Thus, Salazar et al.'s characterization of v-PuNN as real-valued latent optimization with rounding over fixed hierarchies aligns directly with Findings 2 and 5 of this audit, and because they explicitly did not execute the code, their citation does not contradict the target-leakage and evaluation bugs verified here.

---

## 9. Reproducing This Audit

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

All raw console logs (`reproduction/results/logs/*.log`), structured JSON outputs (`reproduction/results/*.json`), and figures (`reproduction/figures/*.png`) are committed alongside this report for full transparency and independent verification.
