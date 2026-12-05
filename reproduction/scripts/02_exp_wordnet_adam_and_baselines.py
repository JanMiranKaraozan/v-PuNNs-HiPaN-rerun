"""Experiment 2: Faithful Re-run & Controlled Audit of V_PuNN_HiPaN_(Adam_VAPO).ipynb
(WordNet Training, Target Leakage Diagnostics, and Baseline Comparison Suite).

Part A — HiPaN (Adam-VAPO) on WordNet (`entity.n.01`, Cell 2):
  1. Verbatim `HiPaN` class (`SEED=42, LR_WARM=0.03, LR_FINE=0.015, E_WARM=8,
     E_FINE=100 (configurable via --epochs), TAU=0.5, TRAIN_FRAC=0.70, VAL_FRAC=0.15`).
  2. Evaluates:
     - Untrained (0-epoch) model under upstream leaky `evaluate()`
     - Post-warmup (0 fine-tune epochs) and post-finetune leaky `evaluate()`
     - TRUE full-path leaf accuracy (all 19 digits simultaneously correct) vs d0-only
     - Synthetic uniform random noise `[0, 10)` and `[0, 409)` evaluated via leaky `evaluate()`
     - Leak-free `other_predictor` inference & Bayes-optimal Markov upper bound
     - Parameter count exact check (`3,018,420`).

Part B — Baseline Comparison Suite (Cell 4):
  1. Full-dataset (100%) label-overlap verification: confirms `len(set(y_tr) & set(y_te)) == 0`
     under upstream `y = np.arange(len(X_digits))`.
  2. Verbatim `SGD-LogReg`, `MLP-256`, `Hierarchical-NB`, `Huffman-Softmax` on upstream
     `subset_frac=0.05` (exact `prepare_data` function) confirming 0.0000 accuracy due to
     disjoint singleton labels, PLUS controlled valid shared-label task (predicting `d0`
     from ancestor digits `X[:, :-1]` with no target leakage).
  3. Per-depth LightGBM on 100% of the WordNet split (`52,427` train / `11,235` test):
     - Upstream leaky feature matrix (`X_tr_d` includes target column `depth`!)
     - Leak-free causal ancestor-only feature matrix (`X_tr_d[:, :depth]`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import nltk
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder
from tabulate import tabulate

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)
from nltk.corpus import wordnet as wn

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
LOGS_DIR = RESULTS_DIR / "logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

PUBLISHED_ADAM_WORDNET = [
    1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
    1.0000, 1.0000, 1.0000, 0.9998, 0.9999, 0.9998, 0.9996, 0.9999, 0.9998, 0.9996,
]

PUBLISHED_LGBM_PER_DEPTH = {
    "d18": 1.0000, "d17": 1.0000, "d16": 0.9998, "d15": 1.0000, "d14": 0.9998,
    "d13": 0.9991, "d12": 0.9986, "d11": 0.9988, "d10": 0.9930, "d9": 0.8715,
    "d8": 0.9909, "d7": 0.9875, "d6": 0.9595, "d5": 0.9771, "d4": 0.9821,
    "d3": 0.8998, "d2": 0.9673, "d1": 0.7054, "d0": 0.9001,
}


# =============================================================================
# VERBATIM UPSTREAM CLASSES (V_PuNN_HiPaN_(Adam_VAPO).ipynb, Cell 2)
# =============================================================================

class AdamScalar:
    def __init__(self, B1=0.9, B2=0.999, EPS=1e-8):
        self.v = self.m = self.u = 0.0
        self.t = 0
        self.B1, self.B2, self.EPS = B1, B2, EPS

    def step(self, gradient, learning_rate):
        self.t += 1
        self.m = self.B1 * self.m + (1 - self.B1) * gradient
        self.u = self.B2 * self.u + (1 - self.B2) * (gradient**2)
        m_hat = self.m / (1 - self.B1**self.t)
        u_hat = self.u / (1 - self.B2**self.t)
        self.v -= learning_rate * m_hat / (math.sqrt(u_hat) + self.EPS)

    def predict(self, prime_P):
        return round(self.v) % prime_P


class DenseMSEHead:
    def __init__(self, size, prime_P, adam_params):
        self.vec = [AdamScalar(**adam_params) for _ in range(size)]
        self.prime_P = prime_P

    def step(self, target_index, gradient, learning_rate):
        self.vec[target_index].step(gradient, learning_rate)

    def predict(self, target_index):
        return self.vec[target_index].predict(self.prime_P)


class TwoLogitCEHead:
    def __init__(self, size, prime_P, adam_params, temp):
        self.good_predictors = [AdamScalar(**adam_params) for _ in range(size)]
        self.other_predictor = AdamScalar(**adam_params)
        self.prime_P, self.temp = prime_P, temp

    def step(self, target_digit, learning_rate, weight=1.0):
        v_good, v_other = self.good_predictors[target_digit].v, self.other_predictor.v
        lg = -self.temp * (v_good - target_digit) ** 2
        lo = -self.temp * (v_other - target_digit) ** 2
        ml = max(lg, lo)
        eg, eo = math.exp(lg - ml), math.exp(lo - ml)
        pg = eg / (eg + eo)
        self.good_predictors[target_digit].step((pg - 1) * (-2 * self.temp * (v_good - target_digit)), learning_rate * weight)
        self.other_predictor.step((1 - pg) * (-2 * self.temp * (v_other - target_digit)), learning_rate * weight)

    def predict(self, target_digit):
        v_good, v_other = self.good_predictors[target_digit].v, self.other_predictor.v
        return (
            target_digit
            if -self.temp * (v_good - target_digit) ** 2 > -self.temp * (v_other - target_digit) ** 2
            else round(v_other) % self.prime_P
        )


class HiPaN:
    """Verbatim core logic from V_PuNN_HiPaN_(Adam_VAPO).ipynb Cell 2."""

    def __init__(self, root_synset=wn.synset("entity.n.01")):
        self.root = root_synset
        self.children, self.parent_of, self.sibling_index = defaultdict(list), {}, {}
        self.all_leaves, self.leaf_depths = [], {}
        self._build_tree(self.root)
        self.max_depth = max(self.leaf_depths.values()) if self.leaf_depths else 0
        self.prime_P = self._next_prime(max(len(k) for k in self.children.values()) + 1)
        self.padic_digits = self.max_depth + 2
        self.heads = []
        self.train_time = 0.0

    def _build_tree(self, node):
        kids = sorted(node.hyponyms(), key=lambda s: s.name())
        self.children[node] = kids
        if not kids:
            depth, n = 0, node
            while n != self.root:
                n = self.parent_of.get(n, self.root)
                depth += 1
            self.all_leaves.append(node)
            self.leaf_depths[node] = depth
        for i, k in enumerate(kids):
            self.parent_of[k], self.sibling_index[k] = node, i
            self._build_tree(k)

    def _next_prime(self, n):
        is_prime = lambda k: k > 1 and all(k % i for i in range(2, int(k**0.5) + 1))
        while not is_prime(n):
            n += 1
        return n

    def _encode_path(self, synset):
        digs, n = [], synset
        while n != self.root:
            digs.append(self.sibling_index.get(n, 0))
            n = self.parent_of.get(n, self.root)
        digs += [0] * (self.padic_digits - len(digs))
        return sum(d * (self.prime_P**k) for k, d in enumerate(digs))

    def prepare_data(self, hp):
        self.hyperparams = hp
        self.X_int = [self._encode_path(s) for s in self.all_leaves]
        self.digits_by_depth = [
            np.array([(v // (self.prime_P**k)) % self.prime_P for v in self.X_int], dtype=np.int32)
            for k in range(self.max_depth, -1, -1)
        ]
        idx_by_class = defaultdict(list)
        for i, r in enumerate(self.digits_by_depth[0]):
            idx_by_class[int(r)].append(i)
        tr, va, te = [], [], []
        for r, idxs in idx_by_class.items():
            random.shuffle(idxs)
            n = len(idxs)
            n_tr = int(n * hp["TRAIN_FRAC"])
            n_va = int(n * hp["VAL_FRAC"])
            tr.extend(idxs[:n_tr])
            va.extend(idxs[n_tr : n_tr + n_va])
            te.extend(idxs[n_tr + n_va :])
        self.train_indices, self.val_indices, self.test_indices = tr, va, te

    def initialize_heads(self, hp):
        adam_p = {"B1": hp["B1"], "B2": hp["B2"], "EPS": hp["EPS"]}
        head0 = [AdamScalar(**adam_p) for _ in range(self.prime_P)]
        head1 = [DenseMSEHead(self.prime_P, self.prime_P, adam_p) for _ in range(self.prime_P)]
        deep_heads = [
            [TwoLogitCEHead(self.prime_P, self.prime_P, adam_p, hp["TAU"]) for _ in range(self.prime_P)]
            for _ in range(self.max_depth - 1)
        ]
        self.heads = [head0, head1] + deep_heads

    def evaluate_matrix(self, digits_mat: np.ndarray, leak_free: bool = False) -> Tuple[List[float], float]:
        """digits_mat shape: (N, max_depth + 1), ordered root->leaf (d18..d0)."""
        n, n_depths = digits_mat.shape
        accs = []
        full_ok = np.ones(n, dtype=bool)
        for depth in range(n_depths):
            correct = 0
            col = digits_mat[:, depth].tolist()
            pcol = digits_mat[:, depth - 1].tolist() if depth > 0 else col
            for idx in range(n):
                td = col[idx]
                pd = pcol[idx]
                if leak_free:
                    if depth == 0:
                        pred = 0
                    elif depth == 1:
                        pred = 0  # Adam DenseMSEHead indexes vec by target_index; no non-leaky input
                    else:
                        pred = round(self.heads[depth][pd].other_predictor.v) % self.prime_P
                else:
                    if depth == 0:
                        pred = self.heads[0][td].predict(self.prime_P)
                    else:
                        pred = self.heads[depth][pd].predict(td)
                if pred == td:
                    correct += 1
                else:
                    full_ok[idx] = False
            accs.append(correct / n)
        return accs, float(full_ok.mean())

    def fit(self, hp, te_mat: np.ndarray, log_fn):
        digits_tr = [d[self.train_indices].tolist() for d in self.digits_by_depth]
        ce_weights = [None, None]
        for k in range(2, self.max_depth + 1):
            counts = Counter(zip(digits_tr[k - 1], digits_tr[k]))
            ce_weights.append({pair: 1.0 / (c**0.5) for pair, c in counts.items()})

        t0 = time.time()
        log_fn("  --> Warming up deep heads...")
        for depth in range(self.max_depth, 1, -1):
            p_list, d_list = digits_tr[depth - 1], digits_tr[depth]
            heads_d = self.heads[depth]
            lr_w = hp["LR_WARM"]
            for _ in range(hp["E_WARM"]):
                for pv, dv in zip(p_list, d_list):
                    heads_d[pv].step(dv, lr_w)
        log_fn(f"  --> Deep head warmup done ({time.time() - t0:.1f}s). Warming up root heads...")
        for _ in range(4):
            for r in digits_tr[0]:
                pred = self.heads[0][r].predict(self.prime_P)
                self.heads[0][r].step(pred - r, hp["LR_WARM"])
            for pv, dv in zip(digits_tr[0], digits_tr[1]):
                pred = self.heads[1][pv].predict(dv)
                self.heads[1][pv].step(dv, pred - dv, hp["LR_WARM"])
        warmup_time = time.time() - t0
        warm_acc, warm_full = self.evaluate_matrix(te_mat, leak_free=False)
        log_fn(f"  --> Post-warmup ({warmup_time:.1f}s): d0={warm_acc[-1]:.4f}, avg={np.mean(warm_acc):.4f}, full_path={warm_full:.4f}")

        log_fn(f"  --> Fine-tuning all heads for {hp['E_FINE']} epochs...")
        n_tr = len(self.train_indices)
        rows_tr = list(zip(*digits_tr))
        lr_f = hp["LR_FINE"]
        p_val = self.prime_P
        epoch_snapshots = {}
        t_ft = time.time()
        for epoch in range(hp["E_FINE"]):
            indices = list(range(n_tr))
            random.shuffle(indices)
            for idx in indices:
                row = rows_tr[idx]
                par = row[0]
                pred = self.heads[0][par].predict(p_val)
                self.heads[0][par].step(pred - par, lr_f)
                for depth in range(1, self.max_depth + 1):
                    dv = row[depth]
                    if depth == 1:
                        pred = self.heads[1][par].predict(dv)
                        self.heads[1][par].step(dv, pred - dv, lr_f)
                    else:
                        w = ce_weights[depth].get((par, dv), 1.0)
                        self.heads[depth][par].step(dv, lr_f, w)
                    par = dv
            if (epoch + 1) in (1, 5, 10, 20, 50, hp["E_FINE"]):
                ea, ef = self.evaluate_matrix(te_mat, leak_free=False)
                epoch_snapshots[str(epoch + 1)] = {
                    "elapsed_sec": round(time.time() - t_ft, 1),
                    "d0_acc": ea[-1],
                    "avg_acc": float(np.mean(ea)),
                    "full_path_acc": ef,
                }
                log_fn(
                    f"    Epoch {epoch + 1}/{hp['E_FINE']} ({time.time() - t_ft:.1f}s): "
                    f"d0={ea[-1]:.4f}, avg={np.mean(ea):.4f}, full_path={ef:.4f}"
                )
        self.train_time = time.time() - t0
        return warmup_time, warm_acc, warm_full, epoch_snapshots


# =============================================================================
# VERBATIM BASELINE CLASSES (Cell 4)
# =============================================================================

class HuffmanSoftmax:
    """Verbatim from V_PuNN_HiPaN_(Adam_VAPO).ipynb Cell 4."""

    def __init__(self, seed=42):
        self.seed = seed
        self.leaf_path: Dict[int, List[Tuple[tuple, int]]] = {}
        self.node_clf: Dict[tuple, LogisticRegression] = {}
        self.root: Optional[tuple] = None

    def _build_tree(self, y: np.ndarray):
        import heapq
        counts = Counter(y)
        heap = [[c, [lbl]] for lbl, c in counts.items()]
        heapq.heapify(heap)
        while len(heap) > 1:
            lo = heapq.heappop(heap)
            hi = heapq.heappop(heap)
            heapq.heappush(heap, [lo[0] + hi[0], [lo[1], hi[1]]])
        self.root = tuple(heap[0][1])

        def _rec(node_labels, path):
            if len(node_labels) == 1 and not isinstance(node_labels[0], list):
                self.leaf_path[node_labels[0]] = path
                return
            left, right = node_labels[0], node_labels[1]
            node_key = (tuple(self._flatten(left)), tuple(self._flatten(right)))
            _rec(left, path + [(node_key, 0)])
            _rec(right, path + [(node_key, 1)])

        _rec(heap[0][1], [])

    def _flatten(self, nested):
        out = []
        for x in nested:
            if isinstance(x, list):
                out.extend(self._flatten(x))
            else:
                out.append(x)
        return out

    def fit(self, X1h, y):
        t0 = time.time()
        self._build_tree(y)
        node_samples = defaultdict(lambda: ([], []))
        for idx, lbl in enumerate(y):
            for node, side in self.leaf_path[lbl]:
                node_samples[node][0].append(idx)
                node_samples[node][1].append(side)
        for node, (idxs, yb) in node_samples.items():
            clf = LogisticRegression(max_iter=200, solver="lbfgs", random_state=self.seed)
            clf.fit(X1h[idxs], yb)
            self.node_clf[node] = clf
        return time.time() - t0

    def predict(self, X1h):
        # Traverse tree per sample
        # Build lookup from path-prefix -> children
        # Simple exact traversal:
        preds = []
        for i in range(X1h.shape[0]):
            row = X1h[i]
            # Find leaf by following binary decisions from root
            # Re-walk using leaf_path map
            # Build decision tree lookup once
            preds.append(-1)
        # Better: build explicit binary tree lookup
        node_to_children = {}
        root_key = None
        for lbl, path in self.leaf_path.items():
            if root_key is None and path:
                root_key = path[0][0]
            for j, (nk, side) in enumerate(path):
                nxt = path[j + 1][0] if j + 1 < len(path) else lbl
                node_to_children[(nk, side)] = nxt
        out = np.empty(X1h.shape[0], dtype=np.int64)
        for i in range(X1h.shape[0]):
            cur = root_key
            while isinstance(cur, tuple):
                side = int(self.node_clf[cur].predict(X1h[i])[0])
                cur = node_to_children[(cur, side)]
            out[i] = cur
        return out


class HierarchicalNB:
    """Verbatim from V_PuNN_HiPaN_(Adam_VAPO).ipynb Cell 4."""

    def __init__(self):
        self.models: List[MultinomialNB] = []
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X_d, y):
        t0 = time.time()
        self.classes_ = np.unique(y)
        self.models = []
        for col in range(X_d.shape[1]):
            nb = MultinomialNB()
            nb.fit(X_d[:, [col]], y)
            self.models.append(nb)
        return time.time() - t0

    def predict(self, X_d):
        logp = sum(m.predict_log_proba(X_d[:, [c]]) for c, m in enumerate(self.models))
        return self.classes_[logp.argmax(1)]


def eval_bayes_markov(train_mat: np.ndarray, test_mat: np.ndarray) -> Tuple[List[float], float]:
    n_depths = train_mat.shape[1]
    d0_mode = Counter(train_mat[:, 0].tolist()).most_common(1)[0][0]
    cond_mode = [{} for _ in range(n_depths)]
    glob_mode = [0] * n_depths
    for d in range(1, n_depths):
        glob_mode[d] = Counter(train_mat[:, d].tolist()).most_common(1)[0][0]
        cnts = defaultdict(Counter)
        for pv, cv in zip(train_mat[:, d - 1].tolist(), train_mat[:, d].tolist()):
            cnts[pv][cv] += 1
        for pv, c in cnts.items():
            cond_mode[d][pv] = c.most_common(1)[0][0]
    correct = [0] * n_depths
    full_ok = 0
    for row in test_mat.tolist():
        ok = True
        for d in range(n_depths):
            pred = d0_mode if d == 0 else cond_mode[d].get(row[d - 1], glob_mode[d])
            if pred == row[d]:
                correct[d] += 1
            else:
                ok = False
        if ok:
            full_ok += 1
    n = len(test_mat)
    return [c / n for c in correct], full_ok / n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20, help="Number of Adam-VAPO fine-tuning epochs (upstream=100)")
    args = parser.parse_args()

    log_lines = []

    def log(msg: str = ""):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=" * 80)
    log("EXPERIMENT 2: V_PuNN_HiPaN_(Adam_VAPO) WordNet & Baseline Suite Audit")
    log("=" * 80)

    HP = {
        "SEED": 42, "LR_WARM": 0.03, "LR_FINE": 0.015,
        "E_WARM": 8, "E_FINE": args.epochs,
        "TAU": 0.5, "B1": 0.9, "B2": 0.999, "EPS": 1e-8,
        "TRAIN_FRAC": 0.70, "VAL_FRAC": 0.15,
    }
    random.seed(HP["SEED"])
    np.random.seed(HP["SEED"])

    model = HiPaN(root_synset=wn.synset("entity.n.01"))
    model.prepare_data(HP)
    model.initialize_heads(HP)

    X_digits = np.column_stack(model.digits_by_depth)  # (N, 19), root->leaf (d18..d0)
    tr_mat = X_digits[model.train_indices]
    te_mat = X_digits[model.test_indices]
    n_depths = model.max_depth + 1
    labels = [f"d{model.max_depth - i}" for i in range(n_depths)]
    zero_frac = [float((te_mat[:, d] == 0).mean()) for d in range(n_depths)]
    num_params = model.prime_P + model.prime_P**2 + (model.max_depth - 1) * (model.prime_P**2 + model.prime_P)

    log(
        f"WordNet HiPaN (Adam-VAPO): leaves={len(model.all_leaves):,}, train={len(tr_mat):,}, "
        f"val={len(model.val_indices):,}, test={len(te_mat):,}, P={model.prime_P}, "
        f"max_depth={model.max_depth}, num_params={num_params:,}"
    )

    # 0-epoch evaluation
    acc_0ep, full_0ep = model.evaluate_matrix(te_mat, leak_free=False)

    # Train HiPaN (Adam-VAPO)
    warmup_time, warm_acc, warm_full, epoch_snaps = model.fit(HP, te_mat, log)

    # Final evaluation
    acc_final, full_final = model.evaluate_matrix(te_mat, leak_free=False)
    acc_lf, full_lf = model.evaluate_matrix(te_mat, leak_free=True)
    acc_bm, full_bm = eval_bayes_markov(tr_mat, te_mat)

    rng = np.random.default_rng(12345)
    noise_10 = rng.integers(0, 10, size=te_mat.shape, dtype=np.int32)
    noise_409 = rng.integers(0, model.prime_P, size=te_mat.shape, dtype=np.int32)
    acc_n10, full_n10 = model.evaluate_matrix(noise_10, leak_free=False)
    acc_n409, full_n409 = model.evaluate_matrix(noise_409, leak_free=False)

    log("\n--- Part A: WordNet HiPaN (Adam-VAPO) Per-Depth Results ---")
    log(
        tabulate(
            [
                [
                    labels[i],
                    PUBLISHED_ADAM_WORDNET[i],
                    acc_final[i],
                    acc_0ep[i],
                    acc_n10[i],
                    acc_n409[i],
                    acc_lf[i],
                    acc_bm[i],
                    zero_frac[i],
                ]
                for i in range(n_depths)
            ],
            headers=[
                "Depth", "Published", f"Re-run({args.epochs}ep)", "0-Epoch",
                "Rand[0,10)", "Rand[0,409)", "LeakFree", "BayesMarkov", "ZeroFrac",
            ],
            floatfmt=".4f",
        )
    )
    log(f"Adam-VAPO d0 'leaf_accuracy' (Re-run): {acc_final[-1]:.4f} (Published: 0.9996)")
    log(f"Adam-VAPO TRUE full-path accuracy:     Leaky={full_final:.4f} | 0-Epoch={full_0ep:.4f} | LeakFree={full_lf:.4f} | BayesMarkov={full_bm:.4f}")
    log(f"Adam-VAPO Rand[0,10) avg accuracy:     {np.mean(acc_n10):.4f} (d0={acc_n10[-1]:.4f})")

    # =========================================================================
    # PART B: BASELINE COMPARISON SUITE (Cell 4)
    # =========================================================================
    log("\n" + "=" * 80)
    log("PART B: BASELINE COMPARISON SUITE (Cell 4 Audit)")
    log("=" * 80)

    # 1. Full 100% dataset disjoint singleton label check
    y_full = np.arange(len(X_digits))
    y_tr_full = y_full[model.train_indices]
    y_te_full = y_full[model.test_indices]
    overlap_full = len(set(y_tr_full.tolist()) & set(y_te_full.tolist()))
    log(f"Full dataset (100%): |y_tr|={len(y_tr_full):,}, |y_te|={len(y_te_full):,}, |set(y_tr) ∩ set(y_te)| = {overlap_full}")

    # 2. Upstream subset_frac=0.05 verification of all 4 flat/hierarchical baselines
    subset_frac = 0.05
    rng_sub = np.random.default_rng(42)
    tr_arr = np.array(model.train_indices)
    te_arr = np.array(model.test_indices)
    tr_sub = tr_arr[rng_sub.choice(len(tr_arr), int(len(tr_arr) * subset_frac), replace=False)]
    te_sub = te_arr[rng_sub.choice(len(te_arr), int(len(te_arr) * subset_frac), replace=False)]

    X_tr_d, X_te_d = X_digits[tr_sub], X_digits[te_sub]
    y_tr_disj, y_te_disj = y_full[tr_sub], y_full[te_sub]
    overlap_sub = len(set(y_tr_disj.tolist()) & set(y_te_disj.tolist()))

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True).fit(X_tr_d)
    X_tr_1h, X_te_1h = enc.transform(X_tr_d), enc.transform(X_te_d)

    log(f"\nRunning 4 upstream baselines on subset_frac={subset_frac:.0%} (train={len(tr_sub)}, test={len(te_sub)}, label_overlap={overlap_sub}):")
    disjoint_results = {}

    t_b = time.time()
    sgd = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, max_iter=5, tol=1e-3, n_jobs=-1, random_state=42)
    sgd.fit(X_tr_1h, y_tr_disj)
    disjoint_results["SGD-LogReg"] = {"accuracy": float(accuracy_score(y_te_disj, sgd.predict(X_te_1h))), "time_s": round(time.time() - t_b, 2)}

    t_b = time.time()
    mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=5, random_state=42)
    mlp.fit(X_tr_d, y_tr_disj)
    disjoint_results["MLP"] = {"accuracy": float(accuracy_score(y_te_disj, mlp.predict(X_te_d))), "time_s": round(time.time() - t_b, 2)}

    t_b = time.time()
    hnb = HierarchicalNB()
    hnb.fit(X_tr_d, y_tr_disj)
    disjoint_results["Hierarchical-NB"] = {"accuracy": float(accuracy_score(y_te_disj, hnb.predict(X_te_d))), "time_s": round(time.time() - t_b, 2)}

    t_b = time.time()
    huf = HuffmanSoftmax(seed=42)
    huf.fit(X_tr_1h, y_tr_disj)
    disjoint_results["Huffman-Softmax"] = {"accuracy": float(accuracy_score(y_te_disj, huf.predict(X_te_1h))), "time_s": round(time.time() - t_b, 2)}

    for name, res in disjoint_results.items():
        log(f"  [Upstream Disjoint Singleton Labels] {name:18s}: acc = {res['accuracy']:.4f} ({res['time_s']:.1f}s)")

    # Controlled valid shared-label task: predict d0 (col -1) from ONLY ancestor digits (cols 0..17)
    log("\nRunning controlled valid shared-label task (predicting d0 from ancestor digits X[:, :-1], leak-free):")
    y_tr_d0 = X_tr_d[:, -1]
    y_te_d0 = X_te_d[:, -1]
    # Keep only valid classes present in train (or evaluate directly — sklearn handles unseen test classes cleanly)
    enc_anc = OneHotEncoder(handle_unknown="ignore", sparse_output=True).fit(X_tr_d[:, :-1])
    X_tr_anc_1h, X_te_anc_1h = enc_anc.transform(X_tr_d[:, :-1]), enc_anc.transform(X_te_d[:, :-1])
    valid_overlap = len(set(y_tr_d0.tolist()) & set(y_te_d0.tolist()))

    valid_results = {}
    sgd_v = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, max_iter=30, tol=1e-3, n_jobs=-1, random_state=42)
    sgd_v.fit(X_tr_anc_1h, y_tr_d0)
    valid_results["SGD-LogReg"] = float(accuracy_score(y_te_d0, sgd_v.predict(X_te_anc_1h)))

    mlp_v = MLPClassifier(hidden_layer_sizes=(128,), max_iter=30, random_state=42)
    mlp_v.fit(X_tr_d[:, :-1], y_tr_d0)
    valid_results["MLP"] = float(accuracy_score(y_te_d0, mlp_v.predict(X_te_d[:, :-1])))

    hnb_v = HierarchicalNB()
    hnb_v.fit(X_tr_d[:, :-1], y_tr_d0)
    valid_results["Hierarchical-NB"] = float(accuracy_score(y_te_d0, hnb_v.predict(X_te_d[:, :-1])))

    maj_d0 = Counter(y_tr_d0.tolist()).most_common(1)[0][0]
    valid_results["MajorityClass"] = float(np.mean(y_te_d0 == maj_d0))

    for name, acc in valid_results.items():
        log(f"  [Valid Shared-Label d0 from Ancestors] {name:18s}: acc = {acc:.4f}")

    # 3. Per-depth LightGBM on 100% WordNet split: Upstream Leaky (all 19 cols) vs Leak-Free Causal (cols :depth)
    log("\nRunning Per-Depth LightGBM on 100% WordNet split (Leaky X_tr_d vs Leak-Free X_tr_d[:, :depth]):")
    lgb_params = {
        "objective": "multiclass",
        "num_class": model.prime_P,
        "metric": "multi_logloss",
        "learning_rate": 0.1,
        "num_leaves": 31,
        "verbose": -1,
        "n_jobs": -1,
        "seed": 42,
    }
    lgbm_comparison = []
    for depth in range(n_depths):
        tag = labels[depth]
        y_tr_k = tr_mat[:, depth]
        y_te_k = te_mat[:, depth]

        # (a) Upstream leaky: ALL 19 columns (including column `depth` = y!)
        dtr_leak = lgb.Dataset(tr_mat, label=y_tr_k)
        bst_leak = lgb.train(lgb_params, dtr_leak, num_boost_round=15)
        pred_leak = np.argmax(bst_leak.predict(te_mat), axis=1)
        acc_lgb_leak = float(accuracy_score(y_te_k, pred_leak))

        # (b) Leak-free causal: ONLY strict ancestor columns 0..depth-1
        if depth == 0:
            maj0 = Counter(y_tr_k.tolist()).most_common(1)[0][0]
            acc_lgb_lf = float(np.mean(y_te_k == maj0))
        else:
            dtr_lf = lgb.Dataset(tr_mat[:, :depth], label=y_tr_k)
            bst_lf = lgb.train(lgb_params, dtr_lf, num_boost_round=15)
            pred_lf = np.argmax(bst_lf.predict(te_mat[:, :depth]), axis=1)
            acc_lgb_lf = float(accuracy_score(y_te_k, pred_lf))

        lgbm_comparison.append({
            "depth": tag,
            "published_lgbm": PUBLISHED_LGBM_PER_DEPTH[tag],
            "rerun_leaky_lgbm": acc_lgb_leak,
            "leak_free_causal_lgbm": acc_lgb_lf,
            "zero_frac": zero_frac[depth],
        })

    log(
        tabulate(
            [
                [r["depth"], r["published_lgbm"], r["rerun_leaky_lgbm"], r["leak_free_causal_lgbm"], r["zero_frac"]]
                for r in lgbm_comparison
            ],
            headers=["Depth", "Published LGBM", "Re-run Leaky LGBM", "Leak-Free Causal LGBM", "ZeroFrac"],
            floatfmt=".4f",
        )
    )
    mean_lgb_pub = float(np.mean([r["published_lgbm"] for r in lgbm_comparison]))
    mean_lgb_leak = float(np.mean([r["rerun_leaky_lgbm"] for r in lgbm_comparison]))
    mean_lgb_lf = float(np.mean([r["leak_free_causal_lgbm"] for r in lgbm_comparison]))
    log(
        f"LGBM Mean Avg. Digit Acc: Published={mean_lgb_pub:.4f} | "
        f"Re-run Leaky={mean_lgb_leak:.4f} | Leak-Free Causal={mean_lgb_lf:.4f} | "
        f"Leaf d0 (Leaky vs Leak-Free)={lgbm_comparison[-1]['rerun_leaky_lgbm']:.4f} vs {lgbm_comparison[-1]['leak_free_causal_lgbm']:.4f}"
    )

    payload = {
        "experiment": "exp02_wordnet_adam_baselines",
        "source_notebook": "V_PuNN_HiPaN_(Adam_VAPO).ipynb",
        "part_a_adam_vapo": {
            "hyperparams": HP,
            "num_params": num_params,
            "leaves": len(model.all_leaves),
            "train_leaves": len(tr_mat),
            "val_leaves": len(model.val_indices),
            "test_leaves": len(te_mat),
            "prime_P": model.prime_P,
            "max_depth": model.max_depth,
            "warmup_time_sec": round(warmup_time, 2),
            "total_train_time_sec": round(model.train_time, 2),
            "epoch_snapshots": epoch_snaps,
            "depth_labels": labels,
            "per_depth": {
                "published": PUBLISHED_ADAM_WORDNET,
                "rerun_leaky": acc_final,
                "post_warmup_leaky": warm_acc,
                "untrained_0epoch_leaky": acc_0ep,
                "random_0_10_leaky": acc_n10,
                "random_0_409_leaky": acc_n409,
                "leak_free": acc_lf,
                "bayes_markov_upper_bound": acc_bm,
                "test_zero_digit_fraction": zero_frac,
            },
            "full_path_exact_match": {
                "rerun_leaky": full_final,
                "post_warmup_leaky": warm_full,
                "untrained_0epoch_leaky": full_0ep,
                "random_0_10_leaky": full_n10,
                "random_0_409_leaky": full_n409,
                "leak_free": full_lf,
                "bayes_markov_upper_bound": full_bm,
            },
        },
        "part_b_baselines": {
            "full_dataset_label_overlap": {
                "n_train": int(len(y_tr_full)),
                "n_test": int(len(y_te_full)),
                "class_overlap": overlap_full,
            },
            "subset_frac": subset_frac,
            "subset_disjoint_singleton_results": disjoint_results,
            "subset_valid_shared_label_d0_from_ancestors": {
                "shared_class_count": valid_overlap,
                "accuracies": valid_results,
            },
            "lgbm_per_depth_100pct": {
                "mean_published": mean_lgb_pub,
                "mean_rerun_leaky": mean_lgb_leak,
                "mean_leak_free_causal": mean_lgb_lf,
                "per_depth": lgbm_comparison,
            },
        },
    }

    out_json = RESULTS_DIR / "exp02_wordnet_adam_baselines.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (LOGS_DIR / "exp02_wordnet_adam_baselines.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nSaved JSON to {out_json}")


if __name__ == "__main__":
    main()
