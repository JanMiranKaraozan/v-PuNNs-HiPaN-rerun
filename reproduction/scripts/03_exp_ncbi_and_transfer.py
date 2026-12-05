"""Experiment 3: Faithful Re-run & Controlled Audit of NCBI Mammalia &
Biology-to-Language Transfer (`V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb`, Cells 3 & 4).

Reproduces:
  Part A (Cell 3): Training HiPaN-DS on NCBI Taxonomy 'Mammalia' (tax_id=40674,
      15 epochs, SEED=42, TRAIN_FRAC=0.85) + full-path exact-match accuracy +
      leak-free controls (other_predictor, Bayes-optimal Markov upper bound).
  Part B (Cell 4): Zero-shot "Symmetric Generalization" (NCBI Mammalia -> WordNet
      nouns), plus three falsification controls:
      1. Untrained (0-epoch, all k=0) model evaluated on WordNet via identical loop.
      2. NCBI-trained model evaluated on synthetic random digit sequences matching
         WordNet's path-length distribution (random sibling indices + zero padding).
      3. NCBI-trained model evaluated on WordNet using leak-free inference (no target_digit).
"""

from __future__ import annotations

import json
import random
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "ncbi_taxdump"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

NCBI_URL = "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz"

PUBLISHED_NCBI_CELL3 = [
    0.3504, 0.0398, 0.9816, 0.9941, 0.9988,
    1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
    1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
]

PUBLISHED_TRANSFER_CELL4 = [
    0.3744, 0.0418, 0.6689, 0.5130, 0.3789, 0.4907, 0.5712, 0.6872, 0.7834,
    0.8666, 0.8851, 0.9308, 0.9582, 0.9749, 0.9863, 0.9921, 0.9970, 0.9995, 1.0000,
]


# =============================================================================
# VERBATIM UPSTREAM CLASSES (Cells 3 & 4)
# =============================================================================

class GISTScalar:
    def __init__(self):
        self.k = 0

    def predict(self, prime_P):
        return self.k % prime_P

    def update(self, loss_fn):
        best_k, best_loss = self.k, loss_fn()
        for delta in (+1, -1):
            self.k += delta
            l = loss_fn()
            if l < best_loss:
                best_loss, best_k = l, self.k
            self.k -= delta
        self.k = best_k

    def get_state(self):
        return {"k": self.k}

    def set_state(self, state):
        self.k = state["k"]


class DenseMSEHead:
    def __init__(self, size, prime_P):
        self.prime_P = prime_P
        self.vec = [GISTScalar() for _ in range(size)]

    def predict(self, p_digit):
        return self.vec[p_digit].predict(self.prime_P)

    def step(self, p_digit, t_digit):
        self.vec[p_digit].update(lambda: float((self.predict(p_digit) - t_digit) ** 2))

    def get_state(self):
        return [o.get_state() for o in self.vec]

    def set_state(self, state):
        for o, s in zip(self.vec, state):
            o.set_state(s)


class TwoLogitCEHead:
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
        return t_digit if self._score(v_good, t_digit) > self._score(v_other, t_digit) else v_other % self.prime_P

    def step(self, p_digit, t_digit):
        loss_fn = lambda: 0.0 if self.predict(p_digit, t_digit) == t_digit else 1.0
        self.good_predictors[t_digit].update(loss_fn)
        self.other_predictor.update(loss_fn)

    def get_state(self):
        return {
            "good_predictors": [o.get_state() for o in self.good_predictors],
            "other_predictor": self.other_predictor.get_state(),
        }

    def set_state(self, state):
        for o, s in zip(self.good_predictors, state["good_predictors"]):
            o.set_state(s)
        self.other_predictor.set_state(state["other_predictor"])


class HiPaN_DS_Trainer:
    def __init__(self):
        self.heads = []
        self.is_configured = False
        self.train_time = 0.0

    def _next_prime(self, n):
        is_prime = lambda k: k > 1 and all(k % i for i in range(2, int(k**0.5) + 1))
        while not is_prime(n):
            n += 1
        return n

    def configure_from_tree(self, tree_data):
        self.root = tree_data["root"]
        self.parent_of = tree_data["parent_of"]
        self.sibling_index = tree_data["sibling_index"]
        self.all_leaves = tree_data["all_leaves"]
        self.max_depth = tree_data["max_depth"]
        self.prime_P = self._next_prime(tree_data["max_branching_factor"] + 1)
        self.padic_digits = self.max_depth + 2
        self.is_configured = True

    def _encode_path(self, node):
        digs, n = [], node
        while n != self.root and n in self.parent_of:
            digs.append(self.sibling_index.get(n, 0))
            n = self.parent_of.get(n)
        digs += [0] * (self.padic_digits - len(digs))
        return sum(d * (self.prime_P**k) for k, d in enumerate(digs))

    def _get_digits(self, p_int):
        return tuple(int((p_int // (self.prime_P**k)) % self.prime_P) for k in range(self.padic_digits))

    def _initialize_heads(self, hp):
        head0 = [GISTScalar() for _ in range(self.prime_P)]
        head1 = DenseMSEHead(self.prime_P, self.prime_P)
        deep_heads = [
            [TwoLogitCEHead(self.prime_P, self.prime_P, hp["TAU"]) for _ in range(self.prime_P)]
            for _ in range(self.max_depth + 1)
        ]
        self.heads = [head0, head1] + deep_heads

    def fit(self, hp):
        self.hyperparams = hp
        self.X_int = [self._encode_path(l) for l in self.all_leaves]
        indices = list(range(len(self.all_leaves)))
        random.shuffle(indices)
        n_tr = int(len(indices) * hp["TRAIN_FRAC"])
        self.train_indices, self.test_indices = indices[:n_tr], indices[n_tr:]
        self.leaf_p_adic_digits = [self._get_digits(v) for v in self.X_int]
        self._initialize_heads(hp)

        t0 = time.time()
        for epoch in range(hp["EPOCHS"]):
            random.shuffle(self.train_indices)
            for i in self.train_indices:
                digits = self.leaf_p_adic_digits[i]
                for depth in range(self.max_depth + 1):
                    target_digit = digits[depth]
                    if depth == 0:
                        self.heads[0][target_digit].update(
                            lambda: 0.0 if self.heads[0][target_digit].predict(self.prime_P) == target_digit else 1.0
                        )
                    else:
                        parent_digit = digits[depth - 1]
                        if parent_digit < self.prime_P and depth < len(self.heads):
                            head = self.heads[depth]
                            if isinstance(head, DenseMSEHead):
                                head.step(parent_digit, target_digit)
                            elif isinstance(head, list) and parent_digit < len(head):
                                head[parent_digit].step(parent_digit, target_digit)
        self.train_time = time.time() - t0

    def get_weights_state(self):
        return [
            h.get_state() if hasattr(h, "get_state") else [inner.get_state() for inner in h]
            for h in self.heads
        ]

    def load_weights_from(self, other: "HiPaN_DS_Trainer"):
        """Replicates Cell 4 `eval_model.load(...)`: overrides prime_P, re-initializes
        heads with target tree's max_depth and source model's prime_P, then copies source weights."""
        self.hyperparams = other.hyperparams
        self.prime_P = other.prime_P
        self._initialize_heads(self.hyperparams)
        saved_weights = other.get_weights_state()
        for i, level_state in enumerate(saved_weights):
            if i >= len(self.heads):
                break
            if hasattr(self.heads[i], "set_state"):
                self.heads[i].set_state(level_state)
            else:
                for j, head_state in enumerate(level_state):
                    if j < len(self.heads[i]):
                        self.heads[i][j].set_state(head_state)


class NCBINode:
    def __init__(self, tax_id, name):
        self.tax_id, self.name = tax_id, name

    def __hash__(self):
        return hash(self.tax_id)

    def __eq__(self, other):
        return isinstance(other, NCBINode) and self.tax_id == other.tax_id

    def __repr__(self):
        return f"NCBINode({self.name}, id={self.tax_id})"


def download_and_parse_ncbi_data():
    if not (CACHE_DIR / "nodes.dmp").exists():
        gz_path = CACHE_DIR / "taxdump.tar.gz"
        print(f"Downloading NCBI taxdump to {gz_path}...", flush=True)
        urllib.request.urlretrieve(NCBI_URL, filename=gz_path)
        with tarfile.open(gz_path, "r:gz") as tar:
            for member in tar.getmembers():
                if member.name in ("nodes.dmp", "names.dmp"):
                    tar.extract(member, path=CACHE_DIR)
        gz_path.unlink()
    id_to_parent = {}
    for line in (CACHE_DIR / "nodes.dmp").read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split("\t|\t")
        if len(parts) >= 2:
            id_to_parent[parts[0]] = parts[1]
    id_to_name = {}
    for line in (CACHE_DIR / "names.dmp").read_text(encoding="utf-8", errors="replace").splitlines():
        if "scientific name" in line:
            parts = line.split("\t|\t")
            if len(parts) >= 2:
                id_to_name[parts[0]] = parts[1]
    return id_to_parent, id_to_name


def create_ncbi_tree(root_id, id_to_parent, id_to_name):
    parent_to_children_ids = defaultdict(list)
    for child_id, parent_id in id_to_parent.items():
        if child_id != parent_id:
            parent_to_children_ids[parent_id].append(child_id)
    all_nodes, q, visited_ids = {}, [root_id], {root_id}
    while q:
        parent_id = q.pop(0)
        all_nodes[parent_id] = NCBINode(parent_id, id_to_name.get(parent_id, "N/A"))
        for child_id in parent_to_children_ids.get(parent_id, []):
            if child_id not in visited_ids:
                visited_ids.add(child_id)
                q.append(child_id)
    root_node, parent_of, sibling_index = all_nodes[root_id], {}, {}
    all_leaves, max_branching_factor = [], 0

    def traverse(node):
        nonlocal max_branching_factor
        child_ids = parent_to_children_ids.get(node.tax_id, [])
        child_nodes = sorted([all_nodes[cid] for cid in child_ids if cid in all_nodes], key=lambda n: n.name)
        max_branching_factor = max(max_branching_factor, len(child_nodes))
        if not child_nodes:
            all_leaves.append(node)
        for i, child_node in enumerate(child_nodes):
            if parent_of.get(child_node) is None:
                parent_of[child_node], sibling_index[child_node] = node, i
                traverse(child_node)

    traverse(root_node)
    max_depth = 0
    for leaf in all_leaves:
        depth, n = 0, leaf
        while n != root_node and n in parent_of:
            n = parent_of[n]
            depth += 1
        max_depth = max(max_depth, depth)
    return {
        "root": root_node,
        "parent_of": parent_of,
        "sibling_index": sibling_index,
        "all_leaves": all_leaves,
        "max_depth": max_depth,
        "max_branching_factor": max_branching_factor,
    }


def build_wordnet_bfs_tree():
    """Verbatim `build_full_wordnet_tree()` from Cell 4."""
    root = wn.synset("entity.n.01")
    parent_of, sibling_index, all_leaves = {}, {}, []
    max_branching_factor, q, visited = 0, [root], {root}
    while q:
        parent = q.pop(0)
        kids = sorted(parent.hyponyms(), key=lambda s: s.name())
        max_branching_factor = max(max_branching_factor, len(kids))
        if not kids:
            all_leaves.append(parent)
        for i, child in enumerate(kids):
            if child not in visited:
                parent_of[child], sibling_index[child] = parent, i
                visited.add(child)
                q.append(child)
    max_depth = max(leaf.min_depth() for leaf in all_leaves)
    return {
        "root": root,
        "parent_of": parent_of,
        "sibling_index": sibling_index,
        "all_leaves": all_leaves,
        "max_depth": max_depth,
        "max_branching_factor": max_branching_factor,
    }


def eval_cell4_style(model: HiPaN_DS_Trainer, digit_seqs: List[Tuple[int, ...]], max_depth: int, leak_free: bool = False):
    n = len(digit_seqs)
    n_depths = max_depth + 1
    correct_per_depth = [0] * n_depths
    full_correct = 0
    for digits in digit_seqs:
        all_ok = True
        for depth in range(n_depths):
            if depth >= len(digits):
                all_ok = False
                continue
            target_digit = digits[depth]
            pred = -1
            if depth == 0:
                if leak_free:
                    pred = 0
                elif target_digit < len(model.heads[0]):
                    pred = model.heads[0][target_digit].predict(model.prime_P)
            else:
                parent_digit = digits[depth - 1]
                if parent_digit < model.prime_P and depth < len(model.heads):
                    head = model.heads[depth]
                    if isinstance(head, list) and parent_digit < len(head):
                        if leak_free:
                            pred = head[parent_digit].other_predictor.predict(model.prime_P)
                        elif target_digit < len(head[parent_digit].good_predictors):
                            pred = head[parent_digit].predict(parent_digit, target_digit)
                    elif hasattr(head, "predict"):
                        pred = head.predict(parent_digit)
            if pred == target_digit:
                correct_per_depth[depth] += 1
            else:
                all_ok = False
        if all_ok:
            full_correct += 1
    return [c / n for c in correct_per_depth], full_correct / n


def eval_bayes_markov(train_seqs, test_seqs, n_depths):
    d0_mode = Counter(s[0] for s in train_seqs).most_common(1)[0][0]
    cond = [defaultdict(Counter) for _ in range(n_depths)]
    for s in train_seqs:
        for d in range(1, n_depths):
            cond[d][s[d - 1]][s[d]] += 1
    cond_mode = [{} for _ in range(n_depths)]
    glob_mode = [0] * n_depths
    for d in range(1, n_depths):
        glob_mode[d] = Counter(s[d] for s in train_seqs).most_common(1)[0][0]
        for p, cnt in cond[d].items():
            cond_mode[d][p] = cnt.most_common(1)[0][0]
    correct = [0] * n_depths
    full_ok = 0
    for s in test_seqs:
        ok = True
        for d in range(n_depths):
            pred = d0_mode if d == 0 else cond_mode[d].get(s[d - 1], glob_mode[d])
            if pred == s[d]:
                correct[d] += 1
            else:
                ok = False
        if ok:
            full_ok += 1
    n = len(test_seqs)
    return [c / n for c in correct], full_ok / n


def main() -> None:
    log_lines = []

    def log(msg: str = ""):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=" * 80)
    log("EXPERIMENT 3: NCBI Mammalia & Biology-to-Language Transfer Audit")
    log("=" * 80)

    HP = {"SEED": 42, "EPOCHS": 15, "TAU": 0.5, "TRAIN_FRAC": 0.85}
    random.seed(HP["SEED"])
    np.random.seed(HP["SEED"])

    id_to_parent, id_to_name = download_and_parse_ncbi_data()
    ncbi_tree = create_ncbi_tree("40674", id_to_parent, id_to_name)
    log(
        f"NCBI Mammalia (40674) tree: leaves={len(ncbi_tree['all_leaves']):,}, "
        f"max_depth={ncbi_tree['max_depth']}, max_branching={ncbi_tree['max_branching_factor']}"
    )

    bio_model = HiPaN_DS_Trainer()
    bio_model.configure_from_tree(ncbi_tree)
    log(f"Configured bio_model: prime_P={bio_model.prime_P}, max_depth={bio_model.max_depth}")
    bio_model.fit(HP)
    log(f"Training complete in {bio_model.train_time:.1f}s.")

    ncbi_tr_seqs = [bio_model.leaf_p_adic_digits[i] for i in bio_model.train_indices]
    ncbi_te_seqs = [bio_model.leaf_p_adic_digits[i] for i in bio_model.test_indices]
    ncbi_zero = [sum(1 for s in ncbi_te_seqs if s[d] == 0) / len(ncbi_te_seqs) for d in range(bio_model.max_depth + 1)]

    ncbi_acc, ncbi_full = eval_cell4_style(bio_model, ncbi_te_seqs, bio_model.max_depth, leak_free=False)
    ncbi_lf_acc, ncbi_lf_full = eval_cell4_style(bio_model, ncbi_te_seqs, bio_model.max_depth, leak_free=True)
    ncbi_bm_acc, ncbi_bm_full = eval_bayes_markov(ncbi_tr_seqs, ncbi_te_seqs, bio_model.max_depth + 1)

    log("\n--- Part A: NCBI Mammalia Test Evaluation ---")
    ncbi_labels = [f"d{bio_model.max_depth - i}" for i in range(bio_model.max_depth + 1)]
    log(
        tabulate(
            [
                [
                    ncbi_labels[i],
                    PUBLISHED_NCBI_CELL3[i] if i < len(PUBLISHED_NCBI_CELL3) else float("nan"),
                    ncbi_acc[i],
                    ncbi_lf_acc[i],
                    ncbi_bm_acc[i],
                    ncbi_zero[i],
                ]
                for i in range(len(ncbi_labels))
            ],
            headers=["Depth", "Published*", "Re-run (Leaky)", "LeakFree(other)", "BayesMarkov", "ZeroFrac"],
            floatfmt=".4f",
        )
    )
    log("*Note: Live NCBI taxonomy updates slightly over time compared to June 2025 snapshot.")
    log(f"NCBI Non-leaky d1 (DenseMSEHead): {ncbi_acc[1]:.4f} (Published: 0.0398)")
    log(f"NCBI Full-path exact match: Leaky={ncbi_full:.4f} | LeakFree(other)={ncbi_lf_full:.4f} | BayesMarkov={ncbi_bm_full:.4f}")

    # --- Part B: Zero-Shot Transfer (Biology -> Language) + Falsification Controls ---
    log("\n--- Part B: Zero-Shot Transfer (Biology -> WordNet) & Falsification Controls ---")
    wn_tree = build_wordnet_bfs_tree()
    log(
        f"WordNet BFS tree: leaves={len(wn_tree['all_leaves']):,}, "
        f"max_depth={wn_tree['max_depth']}, max_branching={wn_tree['max_branching_factor']}"
    )

    eval_model = HiPaN_DS_Trainer()
    eval_model.configure_from_tree(wn_tree)
    eval_model.load_weights_from(bio_model)

    # Encode WordNet using biology model's prime_P (verbatim Cell 4)
    wn_X_int = [eval_model._encode_path(leaf) for leaf in wn_tree["all_leaves"]]
    wn_digits = [eval_model._get_digits(v) for v in wn_X_int]
    wn_zero = [sum(1 for s in wn_digits if s[d] == 0) / len(wn_digits) for d in range(wn_tree["max_depth"] + 1)]

    # 1. Verbatim Biology -> WordNet (leaky)
    tr_acc, tr_full = eval_cell4_style(eval_model, wn_digits, wn_tree["max_depth"], leak_free=False)

    # 2. Control A: Completely UNTRAINED (0-epoch, all k=0) model -> WordNet (same leaky eval!)
    untrained_model = HiPaN_DS_Trainer()
    untrained_model.configure_from_tree(wn_tree)
    untrained_model.prime_P = bio_model.prime_P
    untrained_model._initialize_heads(HP)
    untr_acc, untr_full = eval_cell4_style(untrained_model, wn_digits, wn_tree["max_depth"], leak_free=False)

    # 3. Control B: Biology-trained model -> Synthetic Random Tree Digits (random sibling digits in [0, 10)
    #    with same path-length distribution as WordNet, padded with 0s — zero semantic or biological content!)
    rng = np.random.default_rng(42)
    wn_path_lens = []
    for leaf in wn_tree["all_leaves"]:
        d, n = 0, leaf
        while n != wn_tree["root"] and n in wn_tree["parent_of"]:
            n = wn_tree["parent_of"][n]
            d += 1
        wn_path_lens.append(d)
    rand_padded_seqs = []
    for plen in wn_path_lens:
        digs = [int(x) for x in rng.integers(0, 10, size=plen)]
        digs += [0] * (eval_model.padic_digits - len(digs))
        rand_padded_seqs.append(tuple(digs))
    rpad_acc, rpad_full = eval_cell4_style(eval_model, rand_padded_seqs, wn_tree["max_depth"], leak_free=False)

    # 4. Control C: Biology-trained model -> Pure Unpadded Uniform Noise in [0, 10)
    rand_unpadded_seqs = [
        tuple(int(x) for x in rng.integers(0, 10, size=eval_model.padic_digits))
        for _ in range(10000)
    ]
    runp_acc, runp_full = eval_cell4_style(eval_model, rand_unpadded_seqs, wn_tree["max_depth"], leak_free=False)

    # 5. Control D: Biology-trained model -> WordNet (LEAK-FREE: no target_digit)
    tr_lf_acc, tr_lf_full = eval_cell4_style(eval_model, wn_digits, wn_tree["max_depth"], leak_free=True)

    wn_labels = [f"d{wn_tree['max_depth'] - i}" for i in range(wn_tree["max_depth"] + 1)]
    log(
        tabulate(
            [
                [
                    wn_labels[i],
                    PUBLISHED_TRANSFER_CELL4[i] if i < len(PUBLISHED_TRANSFER_CELL4) else float("nan"),
                    tr_acc[i],
                    untr_acc[i],
                    rpad_acc[i],
                    runp_acc[i],
                    tr_lf_acc[i],
                    wn_zero[i],
                ]
                for i in range(len(wn_labels))
            ],
            headers=[
                "Depth",
                "Published",
                "Bio->WN",
                "0-Ep->WN",
                "Bio->RandTree",
                "Bio->Rand[0,10)",
                "Bio->WN(LF)",
                "WN ZeroFrac",
            ],
            floatfmt=".4f",
        )
    )
    log(f"\nWordNet Transfer d0 accuracy: Bio->WN={tr_acc[-1]:.4f} | 0-Epoch->WN={untr_acc[-1]:.4f} | Bio->RandTree={rpad_acc[-1]:.4f} | WN ZeroFrac={wn_zero[-1]:.4f}")
    log(f"WordNet Transfer full-path exact match: Bio->WN={tr_full:.4f} | 0-Epoch->WN={untr_full:.4f} | Bio->WN(LeakFree)={tr_lf_full:.4f}")

    payload = {
        "experiment": "exp03_ncbi_transfer",
        "source_notebook": "V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb",
        "hyperparams": HP,
        "part_a_ncbi": {
            "leaves": len(ncbi_tree["all_leaves"]),
            "max_depth": ncbi_tree["max_depth"],
            "max_branching_factor": ncbi_tree["max_branching_factor"],
            "prime_P": bio_model.prime_P,
            "train_time_sec": round(bio_model.train_time, 2),
            "depth_labels": ncbi_labels,
            "published_june2025": PUBLISHED_NCBI_CELL3,
            "rerun_leaky": ncbi_acc,
            "leak_free_other_predictor": ncbi_lf_acc,
            "bayes_markov_upper_bound": ncbi_bm_acc,
            "test_zero_digit_fraction": ncbi_zero,
            "full_path_exact_match": {
                "rerun_leaky": ncbi_full,
                "leak_free_other_predictor": ncbi_lf_full,
                "bayes_markov_upper_bound": ncbi_bm_full,
            },
        },
        "part_b_transfer": {
            "wordnet_leaves": len(wn_tree["all_leaves"]),
            "wordnet_max_depth": wn_tree["max_depth"],
            "wordnet_max_branching_factor": wn_tree["max_branching_factor"],
            "bio_model_prime_P": bio_model.prime_P,
            "depth_labels": wn_labels,
            "published": PUBLISHED_TRANSFER_CELL4,
            "bio_to_wordnet_leaky": tr_acc,
            "untrained_0epoch_to_wordnet_leaky": untr_acc,
            "bio_to_random_padded_tree_leaky": rpad_acc,
            "bio_to_random_unpadded_0_10_leaky": runp_acc,
            "bio_to_wordnet_leak_free": tr_lf_acc,
            "wordnet_zero_digit_fraction": wn_zero,
            "full_path_exact_match": {
                "bio_to_wordnet_leaky": tr_full,
                "untrained_0epoch_to_wordnet_leaky": untr_full,
                "bio_to_random_padded_tree_leaky": rpad_full,
                "bio_to_random_unpadded_0_10_leaky": runp_full,
                "bio_to_wordnet_leak_free": tr_lf_full,
            },
        },
    }

    out_json = RESULTS_DIR / "exp03_ncbi_transfer.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (LOGS_DIR / "exp03_ncbi_transfer.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nSaved JSON to {out_json}")


if __name__ == "__main__":
    main()
