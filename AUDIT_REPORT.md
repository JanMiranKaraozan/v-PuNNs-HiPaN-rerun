# Target leakage in evaluation, disjoint baseline label space, and paper-to-code discrepancies across HiPaN / GOHiPaN / HiPaQ / Tab-HiPaN notebooks

## Summary
While auditing the notebooks in this repository against the accompanying paper (*v-PuNNs: van der Put Neural Networks for Transparent Ultrametric Representation Learning*, `arXiv:2508.01010v2`), I found several critical implementation bugs that invalidate the reported evaluation metrics (99.96%–100% accuracy), baseline comparisons, and auxiliary application results:

1. **Target leakage during inference/evaluation** (`TwoLogitCEHead.predict` and `Adam_VAPO` `DenseMSEHead.predict` receive the ground-truth target digit).
2. **Misleading `leaf_accuracy` metric** (approximated by the final digit `d0` alone rather than full-path prediction).
3. **No external input features** (models operate solely on deterministic tree-path encodings `_encode_path`, making inference on unseen concepts/proteins impossible).
4. **Unlearnable baseline setup** (52,427 singleton classes with disjoint train/test label sets).
5. **Unused trained weights and transductive data leakage** in `HiPaQ` and `Tab-HiPaN`.
6. **Discrepancies between the paper's mathematical formulation and the code.**

---

## Affected Files
- `V_PuNN_HiPaN_(Adam_VAPO).ipynb`
- `GOHiPaN_(Adam_VAPO)_Proteins_Classifier.ipynb`
- `V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb`
- `GOHiPaN_DS_(GIST_VAPO)_Proteins_Classifier.ipynb`
- `V_PuNNs_HiPaN_New_Applications_and_Potentialities_(with_GIST_VAPO).ipynb`

---

## 1. Target Leakage in Evaluation (`TwoLogitCEHead.predict` & `evaluate`)

### Root Cause
In `V_PuNN_HiPaN_(Adam_VAPO).ipynb` (lines 15167–15169) and `GOHiPaN_(Adam_VAPO)_Proteins_Classifier.ipynb` (lines 1540–1542), `TwoLogitCEHead.predict` requires the ground-truth `target_digit` as an input argument and returns `target_digit` whenever its score exceeds `other_predictor`:

```python
def predict(self, target_digit):
    v_good, v_other = self.good_predictors[target_digit].v, self.other_predictor.v
    return target_digit if -self.temp*(v_good-target_digit)**2 > -self.temp*(v_other-target_digit)**2 else round(v_other)%self.prime_P
```

In `V_PuNN_HiPaN_(Adam_VAPO).ipynb` (`evaluate`, lines 15354–15361), the ground-truth test digit is passed directly into `.predict(...)`:

```python
parent_digit = digits_te[0][idx]
if depth == 0: pred = self.heads[0][parent_digit].predict(self.prime_P)
else:
    parent_for_this_depth = digits_te[depth-1][idx]
    pred = self.heads[depth][parent_for_this_depth].predict(digits_te[depth][idx])
if pred == digits_te[depth][idx]: correct += 1
```

- At `depth == 0`, the ground-truth root digit `digits_te[0][idx]` is used to index `self.heads[0]`.
- In `V_PuNN_HiPaN_(Adam_VAPO).ipynb`, even `depth == 1` (`DenseMSEHead.predict(self, target_index)`, lines 15140–15141) receives `digits_te[depth][idx]`.
- At `depth >= 2`, `TwoLogitCEHead.predict` receives `digits_te[depth][idx]` and echoes it back.
- Furthermore, `leaf_accuracy` is not full-path accuracy; as noted in lines 15437–15439 of `V_PuNN_HiPaN_(Adam_VAPO).ipynb`, it only measures the final digit `d0`:
  ```python
  # A true leaf accuracy would require predicting the full p-adic integer.
  # Here, we approximate it with the accuracy of the final digit `d0`.
  leaf_accuracy = accuracies[-1] if accuracies else 0.0
  ```
- This flaw is explicitly noted in an analysis cell comment in `V_PuNN_HiPaN_(Adam_VAPO).ipynb` (lines 20001–20002):
  > *"The predict method \*requires\* the target digit. This strongly suggests the provided HiPaN code evaluates prediction accuracy assuming the true target is known, which is fundamentally incorrect for inference."*

### Supporting Evidence from Leak-Free Layers & Cross-Domain Tests
- The only head in the repository that does **not** take the target digit at inference time is `DenseMSEHead.predict(p_digit)` at `depth == 1` in `V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb` (line 81295) and `GOHiPaN_DS_(GIST_VAPO)_Proteins_Classifier.ipynb` (line 33346). On this single non-leaky layer, accuracy drops sharply:
  - **WordNet (`d17`):** `6.84%` (`0.0684`)
  - **NCBI Mammalia (`d13`):** `3.98%` (`0.0398`)
  - **Gene Ontology (`d1`):** `3.28%` (`0.0328`)
  whereas the leaky `TwoLogitCEHead` layers immediately below jump back to `99%–100%`.
- In `V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb` (Cell 4), a model trained on NCBI Mammalia achieves `100%` `d0` accuracy on English WordNet nouns without seeing any linguistic data, because `good_predictors[t].k == t` learns the identity mapping and WordNet evaluation supplies its own ground-truth `target_digit` to `.predict(p_digit, t_digit)`.

---

## 2. Absence of External Input Features & DAG-to-Tree Overwriting
- **WordNet:** No word embeddings, definitions, or contextual features are used.
- **Gene Ontology (`GOHiPaN`):** Despite being framed as a proteins classifier, `ProteinNode` only stores the UniProt ID string (`self.id = protein_id`) and uses no amino acid sequences, 3D structures, or biological features. Additionally, Gene Ontology (a multi-parent DAG) is forced into a single-parent tree via `parent_of[current_id] = ...` overwriting during OBO parsing.
- Because model inputs are generated deterministically from `parent_of` via `_encode_path(node)`, unseen proteins or concepts whose tree position is unknown cannot be fed to the model.

---

## 3. Disjoint Train/Test Label Space in Baseline Comparisons
In `V_PuNN_HiPaN_(Adam_VAPO).ipynb` (lines 15631–15641), the baseline classifiers (`SGD Logistic Regression`, `MLP-256`, `Hierarchical Naïve Bayes`, `Huffman Soft-max`) are evaluated with:

```python
y = np.arange(len(X_digits))
...
X_tr_d, X_te_d, y_tr, y_te = X_digits[tr], X_digits[te], y[tr], y[te]
```

This assigns `52,427` unique singleton classes to `52,427` samples (1 sample per class). After the train/test split, the test classes have zero overlap with the training classes (`set(y_tr) ∩ set(y_te) == ∅`), making it mathematically impossible for any standard classifier to score above `0.00%` on the test set.

---

## 4. Unused Trained Weights & Data Leakage in `HiPaQ` and `Tab-HiPaN`
In `V_PuNNs_HiPaN_New_Applications_and_Potentialities_(with_GIST_VAPO).ipynb`:
- **HiPaQ (Cells 1–5):** `model.fit()` is executed, but the learned `model.heads` weights are never used for the reported invariants. Instead, the outputs directly print `model._encode_path(node)` (lines 291, 555, 831, 1089, 1388). Sibling indices are derived from `sorted(children, key=lambda n: n.id)`, so renaming nodes changes the "canonical" invariant.
- **Tab-HiPaN (Cells 6–9):**
  - Hierarchy is constructed via `scipy.cluster.hierarchy.linkage(X, method='ward')` rather than learned by v-PuNN.
  - In Cell 8, `linkage` is computed over the full dataset **before** `train_test_split` (transductive data leakage), and `RandomForestClassifier` is trained directly (`0.6898 → 0.6939`) without invoking a `TabHiPaN` model.
  - In Cell 9 (C-VAE), the integer encoding is scaled via `MinMaxScaler()` into a scalar in `[0, 1]`, destroying the ultrametric / $p$-adic structure.

---

## 5. Paper-to-Code Discrepancies
1. **No $\mathbb{Q}_p$ weights or leaky indicator ($\alpha = 0.01$):** Parameters are standard Python `float` (`AdamScalar`) or `int` (`GISTScalar`) values rather than $\mathbb{Q}_p$ elements with $\tilde{\chi}_B(x)$.
2. **Parameter count formula mismatch:** The paper writes $N = \sum_{j=0}^{K-1} p^j = \frac{p^K - 1}{p - 1}$ and cites $3.02 \times 10^6$ for WordNet ($p = 409, K = 18$). In reality, $\frac{409^{18} - 1}{408} \approx 2.9 \times 10^{44}$. The code's `3,018,420` comes from $p + p^2 + 17(p^2 + p) = O(Kp^2)$ (line 15364), a pairwise transition table conditioned only on the immediate parent digit `d_{k-1}`.
3. **Ultrametric triangle-inequality check:** In `V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb` (Cell 10), zero triangle-inequality violations are computed on deterministic `_encode_path` integer encodings rather than learned model predictions. (Any integer set under $|x - y|_p = p^{-\nu_p(x-y)}$ satisfies the strong triangle inequality by definition.)

---

## Suggested Fixes
1. Remove `target_digit` / `target_index` from `.predict(...)` in `TwoLogitCEHead` and `Adam_VAPO` `DenseMSEHead`; implement true inference conditioned only on input features / parent state.
2. Compute `leaf_accuracy` over the full predicted path (`d_{max_depth} ... d0`) rather than `d0` alone.
3. Redefine the baseline classification target `y` so training and test splits share a valid label space.
4. Fit `linkage` / scalers strictly on training splits in `Tab-HiPaN`, and evaluate actual learned `model.heads` outputs in `HiPaQ`.
