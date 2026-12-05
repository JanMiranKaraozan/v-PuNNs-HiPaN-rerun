"""Experiment 1: Faithful Re-run & Controlled Audit of V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb (WordNet).

Reproduces Cells 1-2 of `V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb` verbatim on the full
WordNet noun hierarchy (`entity.n.01`, 52,427 leaves, P=409, max_depth=18, 10 epochs,
SEED=42) and runs controlled verification diagnostics:
  1. Verbatim upstream evaluation (comparing against published notebook values).
  2. True full-path leaf accuracy (all 19 digits simultaneously correct) vs d0-only.
  3. Zero-padding fraction per depth (quantifying trivial zero-digit prevalence).
  4. Untrained (0-epoch) model evaluation under the upstream leaky `evaluate()`.
  5. Synthetic uniform random noise digits evaluated with the trained model's leaky `evaluate()`.
  6. Leak-free inference controls:
     (a) `other_predictor`-only inference (the only parameter in `TwoLogitCEHead`
         not indexed by `target_digit`).
     (b) Bayes-optimal leak-free Markov upper bound conditioned solely on `parent_digit`
         (training-set conditional majority vote: argmax_c P_train(d_k = c | d_{k-1})).
  7. Verification of root-head (`depth=0`) 0/1-loss plateau: fraction of test leaves
     with `digits[0] in {0, 1, P-1}`.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import nltk
import numpy as np
from tabulate import tabulate

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)
from nltk.corpus import wordnet as wn

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
LOGS_DIR = RESULTS_DIR / "logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# VERBATIM UPSTREAM CLASSES (V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb, Cell 1)
# =============================================================================

class TrainingInspector:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.updates = 0
        self.no_changes = 0
        self.parameter_update_counts = Counter()

    def log_step(self, param_id, old_k, new_k):
        if not self.enabled:
            return
        if old_k != new_k:
            self.updates += 1
            self.parameter_update_counts[param_id] += 1
        else:
            self.no_changes += 1


class GISTScalar:
    """Verbatim from V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb Cell 1."""

    def __init__(self):
        self.k = 0

    def predict(self, prime_P):
        return self.k % prime_P

    def update(self, loss_fn, inspector_callback=None):
        base_loss, best_k, best_loss = loss_fn(), self.k, loss_fn()
        for delta in (+1, -1):
            self.k += delta
            l = loss_fn()
            if l < best_loss:
                best_loss, best_k = l, self.k
            self.k -= delta
        if inspector_callback:
            inspector_callback(old_k=self.k, new_k=best_k)
        self.k = best_k


class DenseMSEHead:
    """Verbatim from V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb Cell 1."""

    def __init__(self, size, prime_P):
        self.prime_P = prime_P
        self.vec = [GISTScalar() for _ in range(size)]

    def predict(self, p_digit):
        return self.vec[p_digit].predict(self.prime_P)

    def step(self, depth, p_digit, t_digit, inspector=None, sample_id=None):
        param_id = f"d{depth}(p={p_digit})"
        callback = (
            (lambda old_k, new_k: inspector.log_step(param_id, old_k, new_k))
            if inspector
            else None
        )
        self.vec[p_digit].update(
            lambda: float((self.predict(p_digit) - t_digit) ** 2),
            inspector_callback=callback,
        )


class TwoLogitCEHead:
    """Verbatim from V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb Cell 1."""

    def __init__(self, size, prime_P, temp):
        self.prime_P = prime_P
        self.temp = temp
        self.good_predictors = [GISTScalar() for _ in range(size)]
        self.other_predictor = GISTScalar()

    def _score(self, val, target):
        return -self.temp * float((val - target) ** 2)

    def predict(self, p_digit, t_digit):
        v_good = self.good_predictors[t_digit].predict(self.prime_P)
        v_other = self.other_predictor.predict(self.prime_P)
        return (
            t_digit
            if self._score(v_good, t_digit) > self._score(v_other, t_digit)
            else v_other % self.prime_P
        )

    def step(self, depth, p_digit, t_digit, inspector=None, sample_id=None):
        loss_fn = lambda: 0.0 if self.predict(p_digit, t_digit) == t_digit else 1.0
        good_cb = (
            (
                lambda old_k, new_k: inspector.log_step(
                    f"d{depth}(p={p_digit})->good({t_digit})", old_k, new_k
                )
            )
            if inspector
            else None
        )
        other_cb = (
            (
                lambda old_k, new_k: inspector.log_step(
                    f"d{depth}(p={p_digit})->other", old_k, new_k
                )
            )
            if inspector
            else None
        )
        self.good_predictors[t_digit].update(loss_fn, inspector_callback=good_cb)
        self.other_predictor.update(loss_fn, inspector_callback=other_cb)


class HiPaN_DS:
    """Verbatim core logic from V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb Cell 1."""

    def __init__(self, root_synset=wn.synset("entity.n.01")):
        self.root = root_synset
        self.children = defaultdict(list)
        self.parent_of = {}
        self.sibling_index = {}
        self.all_leaves = []
        self._build_tree(self.root)
        self.max_depth = (
            max(self._get_depth(l) for l in self.all_leaves) if self.all_leaves else 0
        )
        self.prime_P = self._next_prime(
            max(len(k) for k in self.children.values()) + 1
        )
        self.padic_digits = self.max_depth + 2
        self.is_data_prepared = False
        self.heads = []
        self.train_time = 0.0

    def _get_depth(self, node):
        depth = 0
        n = node
        while n != self.root and n in self.parent_of:
            n = self.parent_of[n]
            depth += 1
        return depth

    def _build_tree(self, node):
        kids = sorted(node.hyponyms(), key=lambda s: s.name())
        self.children[node] = kids
        if not kids:
            self.all_leaves.append(node)
        for i, k in enumerate(kids):
            self.parent_of[k], self.sibling_index[k] = node, i
            self._build_tree(k)

    def _next_prime(self, n):
        is_prime = lambda k: k > 1 and all(k % i for i in range(2, int(k**0.5) + 1))
        while not is_prime(n):
            n += 1
        return n

    def _prepare_data(self, hyperparams):
        if self.is_data_prepared:
            return
        self.hyperparams = hyperparams
        self.X_int = [self._encode_path(s) for s in self.all_leaves]
        indices = list(range(len(self.all_leaves)))
        random.shuffle(indices)
        n_tr = int(len(indices) * hyperparams["TRAIN_FRAC"])
        self.train_indices = indices[:n_tr]
        self.test_indices = indices[n_tr:]
        self.leaf_p_adic_digits = [self._get_digits(v) for v in self.X_int]
        self.is_data_prepared = True

    def _get_digits(self, p_adic_int):
        return tuple(
            int((p_adic_int // (self.prime_P**k)) % self.prime_P)
            for k in range(self.padic_digits)
        )

    def _encode_path(self, synset):
        digs, n = [], synset
        while n != self.root and n in self.parent_of:
            digs.append(self.sibling_index.get(n, 0))
            n = self.parent_of.get(n)
        digs += [0] * (self.padic_digits - len(digs))
        return sum(d * (self.prime_P**k) for k, d in enumerate(digs))

    def _initialize_heads(self):
        hp = self.hyperparams
        head0 = [GISTScalar() for _ in range(self.prime_P)]
        head1 = DenseMSEHead(self.prime_P, self.prime_P)
        deep_heads = [
            [TwoLogitCEHead(self.prime_P, self.prime_P, hp["TAU"]) for _ in range(self.prime_P)]
            for _ in range(self.max_depth + 1)
        ]
        self.heads = [head0, head1] + deep_heads

    def fit(self, hyperparams, live_inspector=None):
        self._prepare_data(hyperparams)
        self._initialize_heads()
        t0 = time.time()
        for epoch in range(self.hyperparams["EPOCHS"]):
            random.shuffle(self.train_indices)
            for i in self.train_indices:
                digits = self.leaf_p_adic_digits[i]
                for depth in range(self.max_depth + 1):
                    target_digit = digits[depth]
                    if depth == 0:
                        cb = (
                            (
                                lambda old_k, new_k, pid=f"d0(root)->{target_digit}": live_inspector.log_step(
                                    pid, old_k, new_k
                                )
                            )
                            if live_inspector
                            else None
                        )
                        self.heads[0][target_digit].update(
                            lambda: 0.0
                            if self.heads[0][target_digit].predict(self.prime_P) == target_digit
                            else 1.0,
                            inspector_callback=cb,
                        )
                    else:
                        parent_digit = digits[depth - 1]
                        if parent_digit < self.prime_P and depth < len(self.heads):
                            head_for_depth = self.heads[depth]
                            if isinstance(head_for_depth, DenseMSEHead):
                                head_for_depth.step(
                                    depth, parent_digit, target_digit, live_inspector
                                )
                            elif isinstance(head_for_depth, list) and parent_digit < len(
                                head_for_depth
                            ):
                                head_for_depth[parent_digit].step(
                                    depth, parent_digit, target_digit, live_inspector
                                )
            print(
                f"  Epoch {epoch + 1}/{self.hyperparams['EPOCHS']} done ({time.time() - t0:.1f}s)"
            )
        self.train_time = time.time() - t0

    def evaluate_detailed(self, digit_sequences):
        """Returns per-depth accuracies and true full-path exact-match accuracy."""
        n = len(digit_sequences)
        n_depths = self.max_depth + 1
        correct_per_depth = [0] * n_depths
        full_path_correct = 0

        for digits in digit_sequences:
            all_ok = True
            for depth in range(n_depths):
                target_digit = digits[depth]
                pred = -1
                if depth == 0:
                    pred = self.heads[0][target_digit].predict(self.prime_P)
                else:
                    parent_digit = digits[depth - 1]
                    if parent_digit < self.prime_P and depth < len(self.heads):
                        head = self.heads[depth]
                        if isinstance(head, DenseMSEHead):
                            pred = head.predict(parent_digit)
                        elif isinstance(head, list) and parent_digit < len(head):
                            pred = head[parent_digit].predict(parent_digit, target_digit)
                if pred == target_digit:
                    correct_per_depth[depth] += 1
                else:
                    all_ok = False
            if all_ok:
                full_path_correct += 1

        return [c / n for c in correct_per_depth], full_path_correct / n

    def evaluate_leak_free_other_predictor(self, digit_sequences):
        """Evaluate using ONLY non-target-indexed parameters (`other_predictor` / `DenseMSEHead`)."""
        n = len(digit_sequences)
        n_depths = self.max_depth + 1
        correct_per_depth = [0] * n_depths
        full_path_correct = 0
        # For depth=0 without target_digit, constant modal prediction from heads[0]: 0
        for digits in digit_sequences:
            all_ok = True
            for depth in range(n_depths):
                target_digit = digits[depth]
                if depth == 0:
                    pred = 0  # No input exists at depth=0 without leaking target_digit
                else:
                    parent_digit = digits[depth - 1]
                    head = self.heads[depth]
                    if isinstance(head, DenseMSEHead):
                        pred = head.predict(parent_digit)
                    else:
                        pred = head[parent_digit].other_predictor.predict(self.prime_P)
                if pred == target_digit:
                    correct_per_depth[depth] += 1
                else:
                    all_ok = False
            if all_ok:
                full_path_correct += 1
        return [c / n for c in correct_per_depth], full_path_correct / n


def evaluate_bayes_markov_upper_bound(train_seqs, test_seqs, n_depths):
    """Exact training-set majority vote P_train(d_k | d_{k-1}) — upper bound for any leak-free
    1st-order Markov head conditioned only on immediate parent_digit."""
    # depth 0: unconditional mode
    d0_mode = Counter(s[0] for s in train_seqs).most_common(1)[0][0]
    cond_counts = [defaultdict(Counter) for _ in range(n_depths)]
    for s in train_seqs:
        for d in range(1, n_depths):
            cond_counts[d][s[d - 1]][s[d]] += 1
    cond_mode = [{} for _ in range(n_depths)]
    global_mode = [0] * n_depths
    for d in range(1, n_depths):
        global_mode[d] = Counter(s[d] for s in train_seqs).most_common(1)[0][0]
        for p_dig, cnt in cond_counts[d].items():
            cond_mode[d][p_dig] = cnt.most_common(1)[0][0]

    correct_per_depth = [0] * n_depths
    full_path_correct = 0
    for s in test_seqs:
        all_ok = True
        for d in range(n_depths):
            pred = d0_mode if d == 0 else cond_mode[d].get(s[d - 1], global_mode[d])
            if pred == s[d]:
                correct_per_depth[d] += 1
            else:
                all_ok = False
        if all_ok:
            full_path_correct += 1
    n = len(test_seqs)
    return [c / n for c in correct_per_depth], full_path_correct / n


PUBLISHED_GIST_WORDNET = [
    0.3740, 0.0684, 0.9912, 0.9965, 0.9979, 0.9991, 0.9991, 0.9996, 0.9998,
    0.9998, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
]


def main() -> None:
    log_lines = []

    def log(msg: str = ""):
        print(msg)
        log_lines.append(msg)

    HP = {"SEED": 42, "EPOCHS": 10, "TAU": 0.5, "TRAIN_FRAC": 0.85}
    random.seed(HP["SEED"])
    np.random.seed(HP["SEED"])

    log("=" * 80)
    log("EXPERIMENT 1: V_PuNN_HiPaN_DS_(GIST_VAPO) WordNet Re-run & Diagnostics")
    log("=" * 80)

    model = HiPaN_DS(root_synset=wn.synset("entity.n.01"))
    model._prepare_data(HP)
    model._initialize_heads()

    n_depths = model.max_depth + 1
    labels = [f"d{model.max_depth - i}" for i in range(n_depths)]
    train_seqs = [model.leaf_p_adic_digits[i] for i in model.train_indices]
    test_seqs = [model.leaf_p_adic_digits[i] for i in model.test_indices]

    log(
        f"Tree built: leaves={len(model.all_leaves):,}, train={len(train_seqs):,}, "
        f"test={len(test_seqs):,}, max_depth={model.max_depth}, prime_P={model.prime_P}"
    )

    # Diagnostic 0: Zero-padding prevalence and d18 (depth=0) {0,1,P-1} prevalence
    zero_frac = [sum(1 for s in test_seqs if s[d] == 0) / len(test_seqs) for d in range(n_depths)]
    d0_in_0_1_pm1 = sum(1 for s in test_seqs if s[0] in (0, 1, model.prime_P - 1)) / len(test_seqs)

    # Diagnostic A: Untrained (0-epoch) model under upstream leaky evaluate()
    untrained_acc, untrained_full = model.evaluate_detailed(test_seqs)

    # Faithful training (reset seed right before fit, matching notebook Cell 2 flow)
    random.seed(HP["SEED"])
    np.random.seed(HP["SEED"])
    model = HiPaN_DS(root_synset=wn.synset("entity.n.01"))
    inspector = TrainingInspector(enabled=True)
    log("\nTraining HiPaN_DS (10 epochs, SEED=42)...")
    model.fit(HP, live_inspector=inspector)
    log(
        f"Training complete in {model.train_time:.1f}s | "
        f"Updates={inspector.updates:,} | NoChange={inspector.no_changes:,}"
    )

    train_seqs = [model.leaf_p_adic_digits[i] for i in model.train_indices]
    test_seqs = [model.leaf_p_adic_digits[i] for i in model.test_indices]

    # 1. Upstream leaky evaluation
    rerun_acc, rerun_full = model.evaluate_detailed(test_seqs)

    # 2. Synthetic uniform random noise digits evaluated on TRAINED WordNet model
    rng = np.random.default_rng(12345)
    noise_seqs = [
        tuple(int(x) for x in rng.integers(0, model.prime_P, size=model.padic_digits))
        for _ in range(len(test_seqs))
    ]
    noise_acc, noise_full = model.evaluate_detailed(noise_seqs)

    # Also test synthetic random digits drawn from empirical range [0, 50) (where training visits occurred)
    small_noise_seqs = [
        tuple(int(x) for x in rng.integers(0, 10, size=model.padic_digits))
        for _ in range(len(test_seqs))
    ]
    small_noise_acc, small_noise_full = model.evaluate_detailed(small_noise_seqs)

    # 3. Leak-free controls
    other_acc, other_full = model.evaluate_leak_free_other_predictor(test_seqs)
    markov_acc, markov_full = evaluate_bayes_markov_upper_bound(train_seqs, test_seqs, n_depths)

    rows = []
    for i, lbl in enumerate(labels):
        rows.append([
            lbl,
            PUBLISHED_GIST_WORDNET[i],
            rerun_acc[i],
            untrained_acc[i],
            noise_acc[i],
            small_noise_acc[i],
            other_acc[i],
            markov_acc[i],
            zero_frac[i],
        ])

    table_str = tabulate(
        rows,
        headers=[
            "Depth",
            "Published",
            "Re-run (Leaky)",
            "0-Epoch (Leaky)",
            "Rand[0,409)",
            "Rand[0,10)",
            "LeakFree(other)",
            "BayesMarkov",
            "ZeroFrac",
        ],
        floatfmt=".4f",
    )
    log("\n" + table_str)

    log("\n--- Summary Metrics ---")
    log(f"Upstream d0-only 'leaf_accuracy' (Re-run):         {rerun_acc[-1]:.4f}")
    log(f"TRUE full-path leaf accuracy (Re-run, leaky):      {rerun_full:.4f}")
    log(f"TRUE full-path leaf accuracy (0-epoch, leaky):     {untrained_full:.4f}")
    log(f"TRUE full-path leaf accuracy (LeakFree other):     {other_full:.4f}")
    log(f"TRUE full-path leaf accuracy (Bayes Markov UB):    {markov_full:.4f}")
    log(f"Non-leaky layer d17 (DenseMSEHead) accuracy:       {rerun_acc[1]:.4f} (Published: 0.0684)")
    log(f"Root layer d18 accuracy vs frac(digits[0] in {{0,1,408}}): {rerun_acc[0]:.4f} vs {d0_in_0_1_pm1:.4f}")
    log(f"Mean accuracy across depths d16..d0 (Re-run):      {np.mean(rerun_acc[2:]):.4f}")
    log(f"Mean accuracy across depths d16..d0 (0-epoch):     {np.mean(untrained_acc[2:]):.4f}")
    log(f"Mean accuracy across depths d16..d0 (ZeroFrac):    {np.mean(zero_frac[2:]):.4f}")

    # Check exact diff vs published
    max_abs_diff = max(abs(a - b) for a, b in zip(rerun_acc, PUBLISHED_GIST_WORDNET))
    log(f"Max absolute diff between Re-run and Published:    {max_abs_diff:.4f}")

    payload = {
        "experiment": "exp01_wordnet_gist",
        "source_notebook": "V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb",
        "hyperparams": HP,
        "dataset_stats": {
            "total_leaves": len(model.all_leaves),
            "train_leaves": len(train_seqs),
            "test_leaves": len(test_seqs),
            "max_depth": model.max_depth,
            "prime_P": model.prime_P,
            "d0_in_0_1_pm1_test_frac": d0_in_0_1_pm1,
        },
        "training_stats": {
            "train_time_sec": round(model.train_time, 2),
            "inspector_updates": inspector.updates,
            "inspector_no_changes": inspector.no_changes,
            "published_updates": 612601,
            "published_no_changes": 22305719,
        },
        "depth_labels": labels,
        "per_depth": {
            "published": PUBLISHED_GIST_WORDNET,
            "rerun_leaky": rerun_acc,
            "untrained_0epoch_leaky": untrained_acc,
            "random_uniform_0_409_leaky": noise_acc,
            "random_uniform_0_10_leaky": small_noise_acc,
            "leak_free_other_predictor": other_acc,
            "bayes_markov_upper_bound": markov_acc,
            "test_zero_digit_fraction": zero_frac,
        },
        "full_path_exact_match": {
            "rerun_leaky": rerun_full,
            "untrained_0epoch_leaky": untrained_full,
            "random_uniform_0_409_leaky": noise_full,
            "random_uniform_0_10_leaky": small_noise_full,
            "leak_free_other_predictor": other_full,
            "bayes_markov_upper_bound": markov_full,
        },
        "max_abs_diff_vs_published": max_abs_diff,
    }

    out_json = RESULTS_DIR / "exp01_wordnet_gist.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (LOGS_DIR / "exp01_wordnet_gist.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nSaved JSON to {out_json}")


if __name__ == "__main__":
    main()
