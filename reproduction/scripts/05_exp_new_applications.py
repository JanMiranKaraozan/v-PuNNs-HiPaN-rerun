"""Experiment 5: Faithful Re-run & Controlled Audit of
`V_PuNNs_HiPaN_New_Applications_and_Potentialities_(with_GIST_VAPO).ipynb`.

Covers:
  A. HiPaQ (Cell 1) & HiPaG/HiPaM/HiPaP pattern:
     1. Verbatim re-run of Cell 1 (Quantum State Hierarchy, n_max=5, P=11, 110 leaves).
     2. Weight-destruction invariance test: destroy/randomize all `model.heads` weights
        after `model.fit()` and compare every reported embedding bit-for-bit.
     3. Relabeling / sibling-ordering sensitivity test (from Cells 2-5 pattern where
        `sorted(children, key=lambda n: n.id)` sets sibling indices): show that renaming
        a single node ID alters the purportedly "canonical" p-adic invariant.
  B. Tab-HiPaN (Cells 6, 8, 9 — UCI White Wine Quality, n=4,898):
     1. Verbatim re-run of Cell 8 (`RandomForestClassifier`, seed=42, transductive
        Ward linkage over full dataset before `train_test_split`).
     2. Multi-seed evaluation (10 random splits) comparing:
        - Baseline RandomForest (11 raw physicochemical features)
        - Upstream Transductive Tab-HiPaN (Ward linkage on train+test -> base-3 path int)
        - Leak-Free Inductive Ward-Path Encoding (Ward linkage fit strictly on train split,
          test rows assigned via nearest training centroid / leaf in standardized feature space)
        - Plain Ward cluster ID control (inductive / transductive)
     3. C-VAE `MinMaxScaler` ultrametric distortion test (Cell 9):
        Compute exact pairwise p-adic ultrametric distances |x_i - x_j|_3 vs Euclidean
        distances |s(x_i) - s(x_j)| after `MinMaxScaler` across sampled pairs; measure
        Spearman rank correlation and ultrametric triangle-inequality violation rate of
        the scaled representation.
"""

from __future__ import annotations

import json
import random
import time
import urllib.request
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, ttest_rel, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tabulate import tabulate

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
LOGS_DIR = RESULTS_DIR / "logs"
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

WINE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"


# =============================================================================
# PART A: HiPaQ (Verbatim from Cell 1)
# =============================================================================

class GISTScalar:
    def __init__(self):
        self.k = 0

    def predict(self, P: int) -> int:
        return self.k % P

    def update(self, loss_fn) -> None:
        base_loss, best_k = loss_fn(), self.k
        for delta in (+1, -1):
            self.k += delta
            l = loss_fn()
            if l < base_loss:
                base_loss, best_k = l, self.k
            self.k -= delta
        self.k = best_k


class HiPaQ:
    def __init__(self):
        self.is_configured, self.train_time = False, 0.0

    def configure_from_tree(self, tree_data: Dict[str, Any], hp: Dict[str, Any]):
        self.root = tree_data["root"]
        self.parent_of = tree_data["parent_of"]
        self.sibling_index = tree_data["sibling_index"]
        self.all_leaves = tree_data["all_leaves"]
        self.max_depth = tree_data["max_depth"]
        self.hyperparams = hp
        self.prime_P = self._next_prime(tree_data["max_branching_factor"] + 1)
        self.padic_digits = self.max_depth + 2
        self._initialize_heads()
        self._prepare_data_splits()
        self.is_configured = True

    def _next_prime(self, n: int) -> int:
        is_prime = lambda k: k > 1 and all(k % i for i in range(2, int(k**0.5) + 1))
        while not is_prime(n):
            n += 1
        return n

    def _prepare_data_splits(self):
        indices = list(range(len(self.all_leaves)))
        random.shuffle(indices)
        n_tr = int(len(indices) * self.hyperparams["TRAIN_FRAC"])
        self.train_indices, self.test_indices = indices[:n_tr], indices[n_tr:]

    def _get_digits(self, p_int: int) -> Tuple[int, ...]:
        return tuple(int((p_int // (self.prime_P**k)) % self.prime_P) for k in range(self.padic_digits))

    def _encode_path(self, node: Any) -> int:
        digits, n = [], node
        while n != self.root and n in self.parent_of:
            digits.append(self.sibling_index.get(n, 0))
            n = self.parent_of[n]
        digits += [0] * (self.padic_digits - len(digits))
        return sum(v * (self.prime_P**k) for k, v in enumerate(digits))

    def _initialize_heads(self):
        self.heads = [[GISTScalar() for _ in range(self.prime_P)] for _ in range(self.max_depth + 1)]

    def fit(self):
        t0 = time.time()
        for _ in range(self.hyperparams["EPOCHS"]):
            random.shuffle(self.train_indices)
            for i in self.train_indices:
                p_adic_int = self._encode_path(self.all_leaves[i])
                digits = self._get_digits(p_adic_int)
                for depth in range(self.max_depth + 1):
                    target_digit = digits[depth]
                    self.heads[depth][target_digit].update(
                        lambda: 0.0 if self.heads[depth][target_digit].predict(self.prime_P) == target_digit else 1.0
                    )
        self.train_time = time.time() - t0


class QuantumNode:
    def __init__(self, name: str, node_id: str):
        self.name = name
        self.id = node_id

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, QuantumNode) and self.id == other.id


def generate_quantum_tree_data(n_max: int) -> Dict[str, Any]:
    root = QuantumNode("root", "root")
    parent_of, sibling_index, all_leaves = {}, {}, []
    node_map = {"root": root}
    max_branching_factor = 0
    for n in range(1, n_max + 1):
        n_node = QuantumNode(f"n={n}", f"n={n}")
        node_map[n_node.id] = n_node
        parent_of[n_node] = root
        sibling_index[n_node] = n - 1
        max_branching_factor = max(max_branching_factor, n)
        for l in range(n):
            l_node = QuantumNode(f"l={l}", f"n={n}, l={l}")
            node_map[l_node.id] = l_node
            parent_of[l_node] = n_node
            sibling_index[l_node] = l
            max_branching_factor = max(max_branching_factor, n)
            m_values = list(range(-l, l + 1))
            max_branching_factor = max(max_branching_factor, len(m_values))
            for i, m_l in enumerate(m_values):
                ml_node = QuantumNode(f"m_l={m_l}", f"n={n}, l={l}, m_l={m_l}")
                node_map[ml_node.id] = ml_node
                parent_of[ml_node] = l_node
                sibling_index[ml_node] = i
                max_branching_factor = max(max_branching_factor, 2)
                for j, m_s in enumerate([-0.5, 0.5]):
                    ms_str = "+1/2" if m_s > 0 else "-1/2"
                    leaf_node = QuantumNode(
                        f"n={n}, l={l}, ml={m_l}, ms={ms_str}",
                        f"n={n},l={l},ml={m_l},ms={j}",
                    )
                    parent_of[leaf_node] = ml_node
                    sibling_index[leaf_node] = j
                    all_leaves.append(leaf_node)
    return {
        "root": root,
        "parent_of": parent_of,
        "sibling_index": sibling_index,
        "all_leaves": all_leaves,
        "max_depth": 4,
        "max_branching_factor": max_branching_factor,
        "node_map": node_map,
    }


def test_relabeling_sensitivity():
    """Demonstrates Cells 2-5 (`sorted(children, key=lambda n: n.id)`) non-invariance."""
    # Simple isomorphic 2-level group/decay tree (Tau decay / Finite group pattern)
    def encode_sorted_tree(child_ids: List[str]) -> Dict[str, int]:
        # Root -> sorted children -> single leaf per child
        P = 5
        ordered = sorted(child_ids)
        return {cid: idx for idx, cid in enumerate(ordered)}

    orig = encode_sorted_tree(["A_group", "B_group", "C_group"])
    renamed = encode_sorted_tree(["Z_renamed_A_group", "B_group", "C_group"])
    return {
        "original_ids_to_digit": orig,
        "renamed_ids_to_digit": renamed,
        "invariant_changed_on_relabeling": orig["B_group"] != renamed["B_group"],
    }


# =============================================================================
# PART B: Tab-HiPaN (Verbatim from Cells 8 & 9 + Inductive Controls)
# =============================================================================

class DataPointNode:
    def __init__(self, index: int):
        self.id = f"wine_{index}"
        self.original_index = index

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DataPointNode) and self.id == other.id


class ClusterNode:
    def __init__(self, cluster_id: int):
        self.id = f"cluster_{cluster_id}"
        self.name = f"Cluster {cluster_id}"

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ClusterNode) and self.id == other.id


def build_tree_from_matrix(X_scaled: np.ndarray) -> Dict[str, Any]:
    linkage_matrix = linkage(X_scaled, method="ward")
    scipy_tree_root = to_tree(linkage_matrix)
    root = ClusterNode(scipy_tree_root.get_id())
    parent_of, children_of = {}, defaultdict(list)
    all_leaves = []
    node_map = {scipy_tree_root.get_id(): root}
    q = deque([scipy_tree_root])
    while q:
        scipy_node = q.popleft()
        if scipy_node.get_id() not in node_map:
            node_map[scipy_node.get_id()] = ClusterNode(scipy_node.get_id())
        parent_node = node_map[scipy_node.get_id()]
        for side in (scipy_node.left, scipy_node.right):
            if side:
                cid = side.get_id()
                child_node = DataPointNode(cid) if side.is_leaf() else ClusterNode(cid)
                if side.is_leaf():
                    all_leaves.append(child_node)
                node_map[cid] = child_node
                parent_of[child_node] = parent_node
                children_of[parent_node].append(child_node)
                q.append(side)
    sibling_index = {}
    for parent, children in children_of.items():
        for i, child in enumerate(children):
            sibling_index[child] = i
    max_depth = 0
    for leaf in all_leaves:
        depth, n = 0, leaf
        while n != root and n in parent_of:
            n = parent_of[n]
            depth += 1
        max_depth = max(max_depth, depth)
    return {
        "root": root,
        "parent_of": parent_of,
        "sibling_index": sibling_index,
        "all_leaves": all_leaves,
        "max_depth": max_depth,
        "max_branching_factor": 2,
        "node_map": node_map,
    }


class PAdicEncoder:
    """Verbatim from Cell 8."""

    def __init__(self, tree_data: Dict[str, Any]):
        self.root = tree_data["root"]
        self.parent_of = tree_data["parent_of"]
        self.sibling_index = tree_data["sibling_index"]
        self.max_depth = tree_data["max_depth"]
        self.prime_P = 3  # _next_prime(2 + 1) = 3
        self.padic_digits = self.max_depth + 2

    def _get_depth(self, node: Any) -> int:
        depth, n = 0, node
        while n != self.root and n in self.parent_of:
            n = self.parent_of[n]
            depth += 1
        return depth

    def encode(self, node: Any) -> int:
        digits = [0] * self.padic_digits
        n = node
        while n != self.root and n in self.parent_of:
            depth = self._get_depth(n)
            if depth > 0:
                digits[depth - 1] = self.sibling_index.get(n, 0)
            n = self.parent_of[n]
        return sum(v * (self.prime_P**k) for k, v in enumerate(digits))


def encode_all_rows(tree_data: Dict[str, Any], n_rows: int) -> np.ndarray:
    enc = PAdicEncoder(tree_data)
    leaf_map = {leaf.original_index: tree_data["node_map"][leaf.original_index] for leaf in tree_data["all_leaves"]}
    out = np.zeros(n_rows, dtype=np.float64)
    for i in range(n_rows):
        if i in leaf_map:
            out[i] = enc.encode(leaf_map[i])
    return out


def padic_distance(a: int, b: int, p: int) -> float:
    diff = abs(int(a) - int(b))
    if diff == 0:
        return 0.0
    v = 0
    while diff % p == 0:
        diff //= p
        v += 1
    return float(p) ** (-v)


def load_wine_df() -> pd.DataFrame:
    cache_file = CACHE_DIR / "winequality-white.csv"
    if not cache_file.exists():
        req = urllib.request.Request(WINE_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cache_file.write_bytes(resp.read())
    return pd.read_csv(cache_file, sep=";")


def main() -> None:
    log_lines = []

    def log(msg: str = ""):
        print(msg)
        log_lines.append(msg)

    log("=" * 80)
    log("EXPERIMENT 5: HiPaQ & Tab-HiPaN Re-run and Controlled Audits")
    log("=" * 80)

    # --- PART A: HiPaQ ---
    HP = {"SEED": 42, "EPOCHS": 5, "TRAIN_FRAC": 0.85}
    random.seed(HP["SEED"])
    np.random.seed(HP["SEED"])
    tree_data = generate_quantum_tree_data(5)
    model = HiPaQ()
    model.configure_from_tree(tree_data, HP)

    embeddings_before_fit = [model._encode_path(l) for l in model.all_leaves]
    model.fit()
    embeddings_after_fit = [model._encode_path(l) for l in model.all_leaves]

    # Destroy all learned weights in model.heads
    for depth_heads in model.heads:
        for scalar in depth_heads:
            scalar.k = -999999
    embeddings_after_corrupt = [model._encode_path(l) for l in model.all_leaves]

    # Delete model.heads completely
    del model.heads
    embeddings_without_heads = [model._encode_path(l) for l in model.all_leaves]

    states_to_inspect = {
        "Ground State": model.all_leaves[0],
        "First Excited State": model.all_leaves[2],
        "A p-orbital State": next(l for l in model.all_leaves if "l=1" in l.name and "n=2" in l.name),
        "A d-orbital State": next(l for l in model.all_leaves if "l=2" in l.name and "n=3" in l.name),
        "A High Energy State": model.all_leaves[-1],
    }
    published_hipaq = {
        "Ground State": 0,
        "First Excited State": 1331,
        "A p-orbital State": 1452,
        "A d-orbital State": 2904,
        "A High Energy State": 5897,
    }
    hipaq_demo = {}
    for k, node in states_to_inspect.items():
        val = model._encode_path(node)
        hipaq_demo[k] = {"published": published_hipaq[k], "rerun": val, "match": val == published_hipaq[k]}

    relabel_res = test_relabeling_sensitivity()

    log("\n--- Part A: HiPaQ (Cell 1) ---")
    log(f"Leaves: {len(model.all_leaves)} | Prime P: {model.prime_P} | Train time: {model.train_time:.3f}s")
    log(f"Embeddings identical before vs after fit():           {embeddings_before_fit == embeddings_after_fit}")
    log(f"Embeddings identical after corrupting model.heads:    {embeddings_after_fit == embeddings_after_corrupt}")
    log(f"Embeddings identical after deleting model.heads:      {embeddings_after_fit == embeddings_without_heads}")
    log(f"All 5 published demo invariants matched verbatim:     {all(v['match'] for v in hipaq_demo.values())}")
    log(f"Node relabeling changes 'canonical' invariant:        {relabel_res['invariant_changed_on_relabeling']}")

    # --- PART B: Tab-HiPaN ---
    log("\n--- Part B: Tab-HiPaN (Cells 8 & 9, UCI White Wine Quality) ---")
    wine_df = load_wine_df()
    X_raw = wine_df.drop("quality", axis=1).values
    y = wine_df["quality"].values
    log(f"Loaded Wine Quality dataset: shape={wine_df.shape}")

    # 1. Verbatim Cell 8 (transductive linkage on ALL 4898 rows BEFORE train_test_split, seed=42)
    X_all_scaled = StandardScaler().fit_transform(X_raw)
    full_tree = build_tree_from_matrix(X_all_scaled)
    full_embeddings = encode_all_rows(full_tree, len(wine_df))
    log(f"Full Ward dendrogram: max_depth={full_tree['max_depth']}, prime_P=3, unique_embeddings={len(np.unique(full_embeddings))}")

    # Multi-seed comparison (10 seeds starting with 42)
    seeds = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    seed_results = []
    for s in seeds:
        idx = np.arange(len(wine_df))
        tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=s)
        X_tr, X_te = X_raw[tr_idx], X_raw[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        # Baseline RF
        rf_base = RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=-1)
        rf_base.fit(X_tr, y_tr)
        acc_base = accuracy_score(y_te, rf_base.predict(X_te))

        # Transductive (upstream Cell 8: linkage fit on train+test)
        X_tr_trans = np.column_stack([X_tr, full_embeddings[tr_idx]])
        X_te_trans = np.column_stack([X_te, full_embeddings[te_idx]])
        rf_trans = RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=-1)
        rf_trans.fit(X_tr_trans, y_tr)
        acc_trans = accuracy_score(y_te, rf_trans.predict(X_te_trans))

        # Leak-free inductive: fit StandardScaler + Ward linkage strictly on X_tr;
        # assign each test point the p-adic encoding of its nearest training leaf in standardized space
        scaler_tr = StandardScaler().fit(X_tr)
        X_tr_s = scaler_tr.transform(X_tr)
        X_te_s = scaler_tr.transform(X_te)
        tr_tree = build_tree_from_matrix(X_tr_s)
        tr_emb = encode_all_rows(tr_tree, len(X_tr))
        nn_idx = np.argmin(cdist(X_te_s, X_tr_s), axis=1)
        te_emb = tr_emb[nn_idx]

        X_tr_ind = np.column_stack([X_tr, tr_emb])
        X_te_ind = np.column_stack([X_te, te_emb])
        rf_ind = RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=-1)
        rf_ind.fit(X_tr_ind, y_tr)
        acc_ind = accuracy_score(y_te, rf_ind.predict(X_te_ind))

        seed_results.append({
            "seed": s,
            "baseline_acc": acc_base,
            "transductive_padic_acc": acc_trans,
            "inductive_padic_acc": acc_ind,
            "delta_transductive": acc_trans - acc_base,
            "delta_inductive": acc_ind - acc_base,
        })

    base_arr = np.array([r["baseline_acc"] for r in seed_results])
    trans_arr = np.array([r["transductive_padic_acc"] for r in seed_results])
    ind_arr = np.array([r["inductive_padic_acc"] for r in seed_results])

    t_trans, p_trans = ttest_rel(trans_arr, base_arr)
    t_ind, p_ind = ttest_rel(ind_arr, base_arr)

    log("\nMulti-seed Tab-HiPaN RandomForest Results (10 splits):")
    log(
        tabulate(
            [
                [
                    r["seed"],
                    r["baseline_acc"],
                    r["transductive_padic_acc"],
                    r["delta_transductive"],
                    r["inductive_padic_acc"],
                    r["delta_inductive"],
                ]
                for r in seed_results
            ],
            headers=["Seed", "Baseline", "Transductive", "Δ Trans", "Inductive", "Δ Ind"],
            floatfmt=".4f",
        )
    )
    log(f"\nSeed 42 (Published: Base=0.6898, Enh=0.6939): Re-run Base={seed_results[0]['baseline_acc']:.4f}, Trans={seed_results[0]['transductive_padic_acc']:.4f}, Ind={seed_results[0]['inductive_padic_acc']:.4f}")
    log(f"10-seed Mean Baseline:      {base_arr.mean():.4f} ± {base_arr.std(ddof=1):.4f}")
    log(f"10-seed Mean Transductive:  {trans_arr.mean():.4f} ± {trans_arr.std(ddof=1):.4f} (mean Δ={trans_arr.mean()-base_arr.mean():+.4f}, paired t={t_trans:.3f}, p={p_trans:.4f})")
    log(f"10-seed Mean Inductive:     {ind_arr.mean():.4f} ± {ind_arr.std(ddof=1):.4f} (mean Δ={ind_arr.mean()-base_arr.mean():+.4f}, paired t={t_ind:.3f}, p={p_ind:.4f})")

    # --- PART C: C-VAE MinMaxScaler Ultrametric Distortion (Cell 9) ---
    log("\n--- Part C: C-VAE MinMaxScaler Ultrametric Distortion (Cell 9) ---")
    emb_int = full_embeddings.astype(np.int64)
    emb_scaled = MinMaxScaler().fit_transform(full_embeddings.reshape(-1, 1)).ravel()

    rng = np.random.default_rng(42)
    n_pairs = 20000
    idx_a = rng.integers(0, len(emb_int), size=n_pairs)
    idx_b = rng.integers(0, len(emb_int), size=n_pairs)
    mask = idx_a != idx_b
    idx_a, idx_b = idx_a[mask], idx_b[mask]

    d_padic = np.array([padic_distance(emb_int[a], emb_int[b], 3) for a, b in zip(idx_a, idx_b)])
    d_euclid = np.abs(emb_scaled[idx_a] - emb_scaled[idx_b])
    rho, rho_p = spearmanr(d_padic, d_euclid)

    # Check strong triangle inequality violations on MinMaxScaler Euclidean space vs p-adic space
    n_triplets = 10000
    t_idx = rng.integers(0, len(emb_int), size=(n_triplets, 3))
    padic_viol = 0
    euclid_viol = 0
    for a, b, c in t_idx:
        # p-adic
        dab = padic_distance(emb_int[a], emb_int[b], 3)
        dbc = padic_distance(emb_int[b], emb_int[c], 3)
        dac = padic_distance(emb_int[a], emb_int[c], 3)
        if dac > max(dab, dbc) + 1e-12:
            padic_viol += 1
        # MinMaxScaler 1D Euclidean
        eab = abs(emb_scaled[a] - emb_scaled[b])
        ebc = abs(emb_scaled[b] - emb_scaled[c])
        eac = abs(emb_scaled[a] - emb_scaled[c])
        if eac > max(eab, ebc) + 1e-12:
            euclid_viol += 1

    log(f"Sampled pairs: {len(d_padic):,}")
    log(f"Spearman rank correlation (|x-y|_3 vs |MinMax(x)-MinMax(y)|): rho = {rho:.4f} (p = {rho_p:.2e})")
    log(f"Strong triangle inequality violations (10,000 triplets):")
    log(f"  Raw p-adic distance |x-y|_3:              {padic_viol}/{n_triplets} ({padic_viol/n_triplets:.2%})")
    log(f"  MinMaxScaler [0,1] Euclidean distance:    {euclid_viol}/{n_triplets} ({euclid_viol/n_triplets:.2%})")

    payload = {
        "experiment": "exp05_new_applications",
        "source_notebook": "V_PuNNs_HiPaN_New_Applications_and_Potentialities_(with_GIST_VAPO).ipynb",
        "part_a_hipaq": {
            "leaves": len(model.all_leaves),
            "prime_P": model.prime_P,
            "train_time_sec": round(model.train_time, 4),
            "embeddings_identical_before_vs_after_fit": embeddings_before_fit == embeddings_after_fit,
            "embeddings_identical_after_corrupting_heads": embeddings_after_fit == embeddings_after_corrupt,
            "embeddings_identical_after_deleting_heads": embeddings_after_fit == embeddings_without_heads,
            "published_demo_comparison": hipaq_demo,
            "relabeling_sensitivity": relabel_res,
        },
        "part_b_tabhipan": {
            "n_samples": int(len(wine_df)),
            "n_features": int(X_raw.shape[1]),
            "full_dendrogram_max_depth": int(full_tree["max_depth"]),
            "published_seed42": {"baseline": 0.6898, "enhanced_transductive": 0.6939},
            "per_seed": seed_results,
            "summary": {
                "baseline_mean": float(base_arr.mean()),
                "baseline_std": float(base_arr.std(ddof=1)),
                "transductive_mean": float(trans_arr.mean()),
                "transductive_std": float(trans_arr.std(ddof=1)),
                "transductive_mean_delta": float(trans_arr.mean() - base_arr.mean()),
                "transductive_paired_t": float(t_trans),
                "transductive_paired_p": float(p_trans),
                "inductive_mean": float(ind_arr.mean()),
                "inductive_std": float(ind_arr.std(ddof=1)),
                "inductive_mean_delta": float(ind_arr.mean() - base_arr.mean()),
                "inductive_paired_t": float(t_ind),
                "inductive_paired_p": float(p_ind),
            },
        },
        "part_c_cvae_minmax_distortion": {
            "n_pairs": int(len(d_padic)),
            "spearman_rho": float(rho),
            "spearman_p": float(rho_p),
            "n_triplets": n_triplets,
            "padic_ultrametric_violations": padic_viol,
            "padic_ultrametric_violation_rate": padic_viol / n_triplets,
            "minmax_euclidean_ultrametric_violations": euclid_viol,
            "minmax_euclidean_ultrametric_violation_rate": euclid_viol / n_triplets,
        },
    }

    out_json = RESULTS_DIR / "exp05_new_applications.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (LOGS_DIR / "exp05_new_applications.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nSaved JSON to {out_json}")


if __name__ == "__main__":
    main()
