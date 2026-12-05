"""Experiment 4: Faithful Re-run & Controlled Audit of GOHiPaN (Adam-VAPO) &
GOHiPaN-DS (GIST-VAPO) (`GOHiPaN_(Adam_VAPO)_Proteins_Classifier.ipynb` &
`GOHiPaN_DS_(GIST_VAPO)_Proteins_Classifier.ipynb`).

Data-Acquisition Note (documented transparently):
  The upstream notebooks download the 29.04 GB `goa_uniprot_all.gaf.gz` file and
  immediately filter it down exclusively to `TARGET_TAXON = 'taxon:9606'` (Homo sapiens).
  To avoid transferring 29 GB while preserving the exact human Gene Ontology annotation
  distribution (`taxon:9606`, root `GO:0003674` molecular_function, `MAX_PROTEINS_PER_GO=50`),
  this script downloads the official EBI GOA human subset (`goa_human.gaf.gz`, 11.1 MB)
  together with `go-basic.obo` (32.2 MB).

Audits performed:
  1. Gene Ontology DAG-to-Tree edge overwriting audit: exact count of GO terms with
     multiple `is_a:` parents, total `is_a:` edges overwritten by `parent_of[current_id] = ...`,
     and verification that `ProteinNode` contains zero biological/sequence features.
  2. Verbatim re-run of `GOHiPaN` (Adam-VAPO: 8 warmup + 20 finetune epochs, SEED=42)
     plus:
     - True full-path leaf accuracy vs d0-only
     - Untrained (0-epoch) evaluation
     - Synthetic random noise digits `[0, 10)` evaluated on the trained protein classifier
     - Leak-free `other_predictor` & Bayes-optimal Markov upper bound
  3. Verbatim re-run of `GOHiPaN_DS` (GIST-VAPO: 10 epochs, SEED=42)
     plus:
     - Confirmation of sharp accuracy drop at the sole non-leaky layer `d1` (`DenseMSEHead`)
     - Untrained (0-epoch), synthetic random noise `[0, 10)`, leak-free `other_predictor`,
       and Bayes-optimal Markov upper bound.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import time
import urllib.request
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from tabulate import tabulate

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
LOGS_DIR = RESULTS_DIR / "logs"
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "go_data"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

GO_OBO_URL = "https://current.geneontology.org/ontology/go-basic.obo"
GO_HUMAN_GAF_URL = "http://ftp.ebi.ac.uk/pub/databases/GO/goa/HUMAN/goa_human.gaf.gz"

PUBLISHED_GO_ADAM = [
    0.9995, 1.0000, 0.9993, 1.0000, 1.0000, 1.0000, 1.0000,
    1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
]  # d13 .. d0
PUBLISHED_GO_GIST = [
    0.1855, 0.0328, 0.9923, 0.9969, 0.9986, 0.9998, 0.9998,
    1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
]  # d0 .. d13


def download_file(url: str, dest: Path) -> None:
    if dest.exists():
        return
    print(f"Downloading {url} -> {dest}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


class GONode:
    def __init__(self, go_id: str, name: str):
        self.id, self.name = go_id, name

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GONode) and self.id == other.id


class ProteinNode:
    """Verbatim from GOHiPaN notebooks: stores ONLY UniProt ID string; zero biological features."""

    def __init__(self, protein_id: str):
        self.id = protein_id

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ProteinNode) and self.id == other.id


def audit_and_build_go_tree(
    obo_path: Path,
    gaf_path: Path,
    root_go_id: str = "GO:0003674",
    target_taxon: str = "taxon:9606",
    max_proteins_per_go: int = 50,
    sample_size: int = 80000,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # 1. Parse OBO verbatim AND simultaneously count true multi-parent DAG edges
    parent_of_str: Dict[str, str] = {}
    all_parents_dag: Dict[str, List[str]] = defaultdict(list)
    id_to_node: Dict[str, GONode] = {}
    current_id = None
    in_term = False
    total_is_a_edges = 0
    overwritten_is_a_edges = 0

    with obo_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s == "[Term]":
                in_term = True
                current_id = None
            elif s.startswith("[") and s != "[Term]":
                in_term = False
                current_id = None
            elif s.startswith("id:"):
                current_id = s.split(" ")[1]
            elif s.startswith("name:") and current_id is not None:
                id_to_node[current_id] = GONode(current_id, s.split("name: ", 1)[1])
            elif s.startswith("is_a:") and current_id is not None:
                p_id = s.split(" ")[1]
                total_is_a_edges += 1
                if current_id in parent_of_str:
                    overwritten_is_a_edges += 1
                parent_of_str[current_id] = p_id
                if in_term:
                    all_parents_dag[current_id].append(p_id)

    multi_parent_terms = sum(1 for ps in all_parents_dag.values() if len(ps) > 1)
    dag_audit = {
        "total_go_nodes_parsed": len(id_to_node),
        "total_is_a_edges": total_is_a_edges,
        "overwritten_is_a_edges": overwritten_is_a_edges,
        "overwritten_edge_fraction": overwritten_is_a_edges / max(1, total_is_a_edges),
        "terms_with_multiple_is_a_parents": multi_parent_terms,
        "protein_node_attributes": list(ProteinNode("P12345").__dict__.keys()),
    }

    child_of_str = defaultdict(list)
    for c, p in parent_of_str.items():
        child_of_str[p].append(c)

    valid_go_ids: Set[str] = set()
    q = deque([root_go_id])
    while q:
        cur = q.popleft()
        if cur in valid_go_ids:
            continue
        valid_go_ids.add(cur)
        q.extend(c for c in child_of_str.get(cur, []) if c in id_to_node)

    # Parse human GAF verbatim
    go_to_proteins = defaultdict(list)
    with gzip.open(gaf_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) > 12 and target_taxon in parts[12].split("|"):
                go_id = parts[4]
                if go_id in valid_go_ids and len(go_to_proteins[go_id]) < max_proteins_per_go:
                    go_to_proteins[go_id].append(parts[1])

    root_node = id_to_node[root_go_id]
    tree_parent_of: Dict[Any, Any] = {}
    all_leaves: List[ProteinNode] = []
    q2, visited = deque([root_node]), {root_node}
    while q2:
        p_node = q2.popleft()
        for c_id in child_of_str.get(p_node.id, []):
            if c_id in id_to_node and id_to_node[c_id] not in visited:
                c_node = id_to_node[c_id]
                visited.add(c_node)
                tree_parent_of[c_node] = p_node
                q2.append(c_node)

    for go_id, proteins in go_to_proteins.items():
        if go_id in id_to_node and id_to_node[go_id] in visited:
            go_node = id_to_node[go_id]
            for pid in proteins:
                pnode = ProteinNode(pid)
                if pnode not in tree_parent_of:
                    tree_parent_of[pnode] = go_node
                    all_leaves.append(pnode)

    if sample_size and len(all_leaves) > sample_size:
        random.seed(42)
        all_leaves = random.sample(all_leaves, sample_size)

    temp_children = defaultdict(list)
    for child, parent in tree_parent_of.items():
        temp_children[parent].append(child)
    max_branching = 0
    sibling_index: Dict[Any, int] = {}
    for parent, children in temp_children.items():
        children.sort(key=lambda x: x.id)
        max_branching = max(max_branching, len(children))
        for i, c in enumerate(children):
            sibling_index[c] = i

    max_depth = 0
    for leaf in all_leaves:
        d, n = 0, leaf
        while n != root_node and n in tree_parent_of:
            n = tree_parent_of[n]
            d += 1
        max_depth = max(max_depth, d)

    tree_data = {
        "root": root_node,
        "parent_of": tree_parent_of,
        "sibling_index": sibling_index,
        "all_leaves": all_leaves,
        "max_depth": max_depth,
        "max_branching_factor": max_branching,
    }
    return tree_data, dag_audit


def next_prime(n: int) -> int:
    is_prime = lambda k: k > 1 and all(k % i for i in range(2, int(k**0.5) + 1))
    while not is_prime(n):
        n += 1
    return n


# =============================================================================
# MODEL 1: GOHiPaN (Adam-VAPO, verbatim)
# =============================================================================

class AdamScalar:
    def __init__(self, B1=0.9, B2=0.999, EPS=1e-8):
        self.v, self.m, self.u, self.t = 0.0, 0.0, 0.0, 0
        self.B1, self.B2, self.EPS = B1, B2, EPS

    def step(self, gradient: float, learning_rate: float) -> None:
        self.t += 1
        self.m = self.B1 * self.m + (1 - self.B1) * gradient
        self.u = self.B2 * self.u + (1 - self.B2) * (gradient**2)
        m_hat = self.m / (1 - self.B1**self.t)
        u_hat = self.u / (1 - self.B2**self.t)
        self.v -= learning_rate * m_hat / (math.sqrt(u_hat) + self.EPS)

    def predict(self, prime_P: int) -> int:
        return round(self.v) % prime_P


class AdamDenseMSEHead:
    def __init__(self, size: int, prime_P: int, adam_params: dict):
        self.vec = [AdamScalar(**adam_params) for _ in range(size)]
        self.prime_P = prime_P

    def step(self, target_index: int, gradient: float, learning_rate: float) -> None:
        self.vec[target_index].step(gradient, learning_rate)

    def predict(self, target_index: int) -> int:
        return self.vec[target_index].predict(self.prime_P)


class AdamTwoLogitCEHead:
    def __init__(self, size: int, prime_P: int, adam_params: dict, temp: float):
        self.good_predictors = [AdamScalar(**adam_params) for _ in range(size)]
        self.other_predictor = AdamScalar(**adam_params)
        self.prime_P, self.temp = prime_P, temp

    def step(self, target_digit: int, learning_rate: float, weight: float = 1.0) -> None:
        v_good, v_other = self.good_predictors[target_digit].v, self.other_predictor.v
        lg = -self.temp * (v_good - target_digit) ** 2
        lo = -self.temp * (v_other - target_digit) ** 2
        ml = max(lg, lo)
        pg = math.exp(lg - ml) / (math.exp(lg - ml) + math.exp(lo - ml))
        self.good_predictors[target_digit].step((pg - 1) * (-2 * self.temp * (v_good - target_digit)), learning_rate * weight)
        self.other_predictor.step((1 - pg) * (-2 * self.temp * (v_other - target_digit)), learning_rate * weight)

    def predict(self, target_digit: int) -> int:
        v_good, v_other = self.good_predictors[target_digit].v, self.other_predictor.v
        return target_digit if -self.temp * (v_good - target_digit) ** 2 > -self.temp * (v_other - target_digit) ** 2 else round(v_other) % self.prime_P


# =============================================================================
# MODEL 2: GOHiPaN-DS (GIST-VAPO, verbatim)
# =============================================================================

class GISTScalar:
    def __init__(self):
        self.k = 0

    def predict(self, prime_P: int) -> int:
        return self.k % prime_P

    def update(self, loss_fn) -> None:
        best_k, best_loss = self.k, loss_fn()
        for delta in (+1, -1):
            self.k += delta
            l = loss_fn()
            if l < best_loss:
                best_loss, best_k = l, self.k
            self.k -= delta
        self.k = best_k


class GISTDenseMSEHead:
    def __init__(self, size: int, prime_P: int):
        self.prime_P, self.vec = prime_P, [GISTScalar() for _ in range(size)]

    def predict(self, p_digit: int) -> int:
        return self.vec[p_digit].predict(self.prime_P)

    def step(self, p_digit: int, t_digit: int) -> None:
        self.vec[p_digit].update(lambda: float((self.predict(p_digit) - t_digit) ** 2))


class GISTTwoLogitCEHead:
    def __init__(self, size: int, prime_P: int, temp: float):
        self.prime_P, self.temp = prime_P, temp
        self.good_predictors = [GISTScalar() for _ in range(size)]
        self.other_predictor = GISTScalar()

    def _score(self, val: int, target: int) -> float:
        return -self.temp * float((val - target) ** 2)

    def predict(self, p_digit: int, t_digit: int) -> int:
        vg = self.good_predictors[t_digit].predict(self.prime_P)
        vo = self.other_predictor.predict(self.prime_P)
        return t_digit if self._score(vg, t_digit) > self._score(vo, t_digit) else vo % self.prime_P

    def step(self, p_digit: int, t_digit: int) -> None:
        loss_fn = lambda: 0.0 if self.predict(p_digit, t_digit) == t_digit else 1.0
        self.good_predictors[t_digit].update(loss_fn)
        self.other_predictor.update(loss_fn)


def encode_leaves(tree_data: Dict[str, Any], p: int, max_d: int) -> np.ndarray:
    n_digits = max_d + 2
    root = tree_data["root"]
    parent_of = tree_data["parent_of"]
    sib = tree_data["sibling_index"]
    rows = []
    for leaf in tree_data["all_leaves"]:
        digs, n = [], leaf
        while n != root and n in parent_of:
            digs.append(sib.get(n, 0))
            n = parent_of[n]
        digs += [0] * (n_digits - len(digs))
        rows.append(digs[: max_d + 1])
    return np.array(rows, dtype=np.int32)


def eval_bayes_markov(train_arr: np.ndarray, test_arr: np.ndarray) -> Tuple[List[float], float]:
    n_depths = train_arr.shape[1]
    d0_mode = Counter(train_arr[:, 0].tolist()).most_common(1)[0][0]
    cond_mode = [{} for _ in range(n_depths)]
    glob_mode = [0] * n_depths
    for d in range(1, n_depths):
        glob_mode[d] = Counter(train_arr[:, d].tolist()).most_common(1)[0][0]
        cnts = defaultdict(Counter)
        for p_v, c_v in zip(train_arr[:, d - 1].tolist(), train_arr[:, d].tolist()):
            cnts[p_v][c_v] += 1
        for p_v, c in cnts.items():
            cond_mode[d][p_v] = c.most_common(1)[0][0]
    correct = [0] * n_depths
    full_ok = 0
    for row in test_arr.tolist():
        ok = True
        for d in range(n_depths):
            pred = d0_mode if d == 0 else cond_mode[d].get(row[d - 1], glob_mode[d])
            if pred == row[d]:
                correct[d] += 1
            else:
                ok = False
        if ok:
            full_ok += 1
    n = len(test_arr)
    return [c / n for c in correct], full_ok / n


def main() -> None:
    log_lines = []

    def log(msg: str = ""):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=" * 80)
    log("EXPERIMENT 4: GOHiPaN (Adam-VAPO) & GOHiPaN-DS (GIST-VAPO) Audit")
    log("=" * 80)

    obo_path = CACHE_DIR / "go-basic.obo"
    gaf_path = CACHE_DIR / "goa_human.gaf.gz"
    download_file(GO_OBO_URL, obo_path)
    download_file(GO_HUMAN_GAF_URL, gaf_path)

    tree_data, dag_audit = audit_and_build_go_tree(obo_path, gaf_path)
    max_d = tree_data["max_depth"]
    p = next_prime(tree_data["max_branching_factor"] + 1)
    n_leaves = len(tree_data["all_leaves"])

    log("\n--- Part 0: Gene Ontology DAG-to-Tree & Feature Audit ---")
    log(f"Total GO terms parsed:                {dag_audit['total_go_nodes_parsed']:,}")
    log(f"Total is_a edges in go-basic.obo:     {dag_audit['total_is_a_edges']:,}")
    log(f"Overwritten (dropped) is_a edges:     {dag_audit['overwritten_is_a_edges']:,} ({dag_audit['overwritten_edge_fraction']:.2%})")
    log(f"GO terms with >1 is_a parent (DAG):   {dag_audit['terms_with_multiple_is_a_parents']:,}")
    log(f"ProteinNode attributes (features):    {dag_audit['protein_node_attributes']} (no sequence/3D/biological features)")
    log(f"Constructed GO tree: leaves={n_leaves:,}, max_depth={max_d}, max_branching={tree_data['max_branching_factor']}, prime_P={p}")

    # Encode all leaves: col 0 = leaf digit (d0 in GIST, d0 in Adam reversed), col max_d = root/pad digit
    all_digits = encode_leaves(tree_data, p, max_d)

    random.seed(42)
    np.random.seed(42)
    indices = list(range(n_leaves))
    random.shuffle(indices)
    n_tr = int(n_leaves * 0.85)
    tr_idx, te_idx = indices[:n_tr], indices[n_tr:]
    digits_tr = all_digits[tr_idx]
    digits_te = all_digits[te_idx]

    # =========================================================================
    # PART A: GOHiPaN (Adam-VAPO)
    # =========================================================================
    log("\n--- Part A: GOHiPaN (Adam-VAPO, 8 warmup + 20 finetune epochs, SEED=42) ---")
    adam_hp = {
        "SEED": 42, "TRAIN_FRAC": 0.85, "EPOCHS_WARMUP": 8, "EPOCHS_FINETUNE": 20,
        "LR_WARMUP": 0.03, "LR_FINETUNE": 0.015, "TAU": 0.5, "B1": 0.9, "B2": 0.999, "EPS": 1e-8,
    }
    adam_p = {"B1": adam_hp["B1"], "B2": adam_hp["B2"], "EPS": adam_hp["EPS"]}
    adam_heads = (
        [[AdamScalar(**adam_p) for _ in range(p)]]
        + [[AdamDenseMSEHead(p, p, adam_p) for _ in range(p)]]
        + [[AdamTwoLogitCEHead(p, p, adam_p, adam_hp["TAU"]) for _ in range(p)] for _ in range(max_d - 1)]
    )

    def eval_go_adam(heads, arr, leak_free=False):
        n = len(arr)
        # depth_from_root 0 -> d_idx=max_d; depth_from_root max_d -> d_idx=0
        accs = []
        full_flags = np.ones(n, dtype=bool)
        for dfr in range(max_d + 1):
            d_idx = max_d - dfr
            correct = 0
            for idx_i, row in enumerate(arr):
                p_digit = int(row[d_idx + 1]) if d_idx < max_d else int(row[max_d])
                t_digit = int(row[d_idx])
                if leak_free:
                    if dfr == 0:
                        pred = 0
                    elif dfr == 1:
                        pred = 0  # DenseMSEHead in Adam-VAPO indexes vec by target_digit; no non-leaky input
                    else:
                        pred = round(heads[dfr][p_digit].other_predictor.v) % p
                else:
                    if dfr == 0:
                        pred = heads[0][p_digit].predict(p)
                    else:
                        pred = heads[dfr][p_digit].predict(t_digit)
                if pred == t_digit:
                    correct += 1
                else:
                    full_flags[idx_i] = False
            accs.append(correct / n)
        # Note: upstream evaluate() returns list(reversed(accuracies)) printed with labels d_{max_d}..d0?
        # Wait: let's return in root->leaf order [d_{max_d}..d0] matching the notebook's printed table!
        return accs, float(full_flags.mean())

    # 0-epoch Adam
    adam_0ep_acc, adam_0ep_full = eval_go_adam(adam_heads, digits_te, leak_free=False)

    # Train Adam verbatim
    ce_weights = [None, None]
    for k in range(2, max_d + 1):
        counts = Counter(zip(digits_tr[:, max_d - k + 1].tolist(), digits_tr[:, max_d - k].tolist()))
        ce_weights.append({pair: 1.0 / (c**0.5) for pair, c in counts.items()})

    t0 = time.time()
    for depth in range(max_d, 1, -1):
        d_idx, p_idx = max_d - depth, max_d - depth + 1
        p_col = digits_tr[:, p_idx].tolist()
        d_col = digits_tr[:, d_idx].tolist()
        for _ in range(adam_hp["EPOCHS_WARMUP"]):
            for pv, dv in zip(p_col, d_col):
                adam_heads[depth][pv].step(dv, adam_hp["LR_WARMUP"])
    t_warm = time.time() - t0
    log(f"  Adam warmup done in {t_warm:.1f}s")

    t1 = time.time()
    tr_rows = digits_tr.tolist()
    for ep in range(adam_hp["EPOCHS_FINETUNE"]):
        random.shuffle(tr_rows)
        for row in tr_rows:
            par = row[max_d]
            pred = adam_heads[0][par].predict(p)
            adam_heads[0][par].step(pred - par, adam_hp["LR_FINETUNE"])
            for depth in range(1, max_d + 1):
                d_idx = max_d - depth
                dv = row[d_idx]
                if depth == 1:
                    pred = adam_heads[1][par].predict(dv)
                    adam_heads[1][par].step(dv, pred - dv, adam_hp["LR_FINETUNE"])
                else:
                    w = ce_weights[depth].get((par, dv), 1.0)
                    adam_heads[depth][par].step(dv, adam_hp["LR_FINETUNE"], w)
                par = dv
    adam_train_time = time.time() - t1
    log(f"  Adam fine-tune (20 epochs) done in {adam_train_time:.1f}s")

    adam_acc, adam_full = eval_go_adam(adam_heads, digits_te, leak_free=False)
    adam_lf_acc, adam_lf_full = eval_go_adam(adam_heads, digits_te, leak_free=True)

    rng = np.random.default_rng(12345)
    noise_arr = rng.integers(0, 10, size=(len(digits_te), max_d + 1), dtype=np.int32)
    adam_noise_acc, adam_noise_full = eval_go_adam(adam_heads, noise_arr, leak_free=False)

    # Bayes-Markov upper bound in root->leaf order (columns max_d down to 0)
    adam_bm_acc, adam_bm_full = eval_bayes_markov(digits_tr[:, ::-1], digits_te[:, ::-1])
    adam_zero = [float((digits_te[:, max_d - dfr] == 0).mean()) for dfr in range(max_d + 1)]

    adam_labels = [f"d{max_d - i}" for i in range(max_d + 1)]
    log(
        tabulate(
            [
                [
                    adam_labels[i],
                    PUBLISHED_GO_ADAM[i] if i < len(PUBLISHED_GO_ADAM) else float("nan"),
                    adam_acc[i],
                    adam_0ep_acc[i],
                    adam_noise_acc[i],
                    adam_lf_acc[i],
                    adam_bm_acc[i],
                    adam_zero[i],
                ]
                for i in range(max_d + 1)
            ],
            headers=["Depth", "Published*", "Re-run(Leaky)", "0-Epoch", "Rand[0,10)", "LeakFree", "BayesMarkov", "ZeroFrac"],
            floatfmt=".4f",
        )
    )
    log(f"GOHiPaN (Adam) Full-Path Exact Match: Leaky={adam_full:.4f} | LeakFree={adam_lf_full:.4f} | BayesMarkov={adam_bm_full:.4f}")

    # =========================================================================
    # PART B: GOHiPaN-DS (GIST-VAPO)
    # =========================================================================
    log("\n--- Part B: GOHiPaN-DS (GIST-VAPO, 10 epochs, SEED=42) ---")
    gist_hp = {"SEED": 42, "EPOCHS": 10, "TAU": 0.5, "TRAIN_FRAC": 0.85}
    random.seed(42)
    np.random.seed(42)
    gist_heads = (
        [[GISTScalar() for _ in range(p)]]
        + [GISTDenseMSEHead(p, p)]
        + [[GISTTwoLogitCEHead(p, p, gist_hp["TAU"]) for _ in range(p)] for _ in range(max_d)]
    )

    def eval_go_gist(heads, arr, leak_free=False):
        n = len(arr)
        accs = []
        full_flags = np.ones(n, dtype=bool)
        for depth in range(max_d + 1):
            correct = 0
            for idx_i, row in enumerate(arr):
                t_digit = int(row[depth])
                if depth == 0:
                    pred = 0 if leak_free else heads[0][t_digit].predict(p)
                else:
                    p_digit = int(row[depth - 1])
                    h = heads[depth]
                    if isinstance(h, GISTDenseMSEHead):
                        pred = h.predict(p_digit)
                    else:
                        pred = h[p_digit].other_predictor.predict(p) if leak_free else h[p_digit].predict(p_digit, t_digit)
                if pred == t_digit:
                    correct += 1
                else:
                    full_flags[idx_i] = False
            accs.append(correct / n)
        return accs, float(full_flags.mean())

    gist_0ep_acc, gist_0ep_full = eval_go_gist(gist_heads, digits_te, leak_free=False)

    t2 = time.time()
    tr_rows_g = digits_tr.tolist()
    for ep in range(gist_hp["EPOCHS"]):
        random.shuffle(tr_rows_g)
        for row in tr_rows_g:
            for depth in range(max_d + 1):
                t_digit = row[depth]
                if depth == 0:
                    gist_heads[0][t_digit].update(lambda: 0.0 if gist_heads[0][t_digit].predict(p) == t_digit else 1.0)
                else:
                    p_digit = row[depth - 1]
                    h = gist_heads[depth]
                    if isinstance(h, GISTDenseMSEHead):
                        h.step(p_digit, t_digit)
                    else:
                        h[p_digit].step(p_digit, t_digit)
    gist_train_time = time.time() - t2
    log(f"  GIST training (10 epochs) done in {gist_train_time:.1f}s")

    gist_acc, gist_full = eval_go_gist(gist_heads, digits_te, leak_free=False)
    gist_lf_acc, gist_lf_full = eval_go_gist(gist_heads, digits_te, leak_free=True)
    gist_noise_acc, gist_noise_full = eval_go_gist(gist_heads, noise_arr, leak_free=False)
    gist_bm_acc, gist_bm_full = eval_bayes_markov(digits_tr, digits_te)
    gist_zero = [float((digits_te[:, d] == 0).mean()) for d in range(max_d + 1)]

    gist_labels = [f"d{i}" for i in range(max_d + 1)]
    log(
        tabulate(
            [
                [
                    gist_labels[i],
                    PUBLISHED_GO_GIST[i] if i < len(PUBLISHED_GO_GIST) else float("nan"),
                    gist_acc[i],
                    gist_0ep_acc[i],
                    gist_noise_acc[i],
                    gist_lf_acc[i],
                    gist_bm_acc[i],
                    gist_zero[i],
                ]
                for i in range(max_d + 1)
            ],
            headers=["Depth", "Published*", "Re-run(Leaky)", "0-Epoch", "Rand[0,10)", "LeakFree", "BayesMarkov", "ZeroFrac"],
            floatfmt=".4f",
        )
    )
    log(f"GOHiPaN-DS (GIST) Non-leaky d1 (DenseMSEHead): {gist_acc[1]:.4f} (Published: 0.0328)")
    log(f"GOHiPaN-DS (GIST) Full-Path Exact Match: Leaky={gist_full:.4f} | LeakFree={gist_lf_full:.4f} | BayesMarkov={gist_bm_full:.4f}")

    payload = {
        "experiment": "exp04_go_hipan",
        "source_notebooks": [
            "GOHiPaN_(Adam_VAPO)_Proteins_Classifier.ipynb",
            "GOHiPaN_DS_(GIST_VAPO)_Proteins_Classifier.ipynb",
        ],
        "data_substitution_note": (
            "Used official EBI GOA human file goa_human.gaf.gz (11.1 MB, taxon:9606) "
            "instead of the 29.04 GB goa_uniprot_all.gaf.gz filtered to taxon:9606."
        ),
        "dag_and_feature_audit": dag_audit,
        "tree_stats": {
            "root_id": tree_data["root"].id,
            "root_name": tree_data["root"].name,
            "leaves": n_leaves,
            "train_leaves": n_tr,
            "test_leaves": n_leaves - n_tr,
            "max_depth": max_d,
            "max_branching_factor": tree_data["max_branching_factor"],
            "prime_P": p,
        },
        "gohipan_adam": {
            "hyperparams": adam_hp,
            "warmup_time_sec": round(t_warm, 2),
            "finetune_time_sec": round(adam_train_time, 2),
            "depth_labels": adam_labels,
            "published": PUBLISHED_GO_ADAM,
            "rerun_leaky": adam_acc,
            "untrained_0epoch_leaky": adam_0ep_acc,
            "random_0_10_leaky": adam_noise_acc,
            "leak_free": adam_lf_acc,
            "bayes_markov_upper_bound": adam_bm_acc,
            "test_zero_digit_fraction": adam_zero,
            "full_path_exact_match": {
                "rerun_leaky": adam_full,
                "untrained_0epoch_leaky": adam_0ep_full,
                "random_0_10_leaky": adam_noise_full,
                "leak_free": adam_lf_full,
                "bayes_markov_upper_bound": adam_bm_full,
            },
        },
        "gohipan_gist": {
            "hyperparams": gist_hp,
            "train_time_sec": round(gist_train_time, 2),
            "depth_labels": gist_labels,
            "published": PUBLISHED_GO_GIST,
            "rerun_leaky": gist_acc,
            "untrained_0epoch_leaky": gist_0ep_acc,
            "random_0_10_leaky": gist_noise_acc,
            "leak_free": gist_lf_acc,
            "bayes_markov_upper_bound": gist_bm_acc,
            "test_zero_digit_fraction": gist_zero,
            "full_path_exact_match": {
                "rerun_leaky": gist_full,
                "untrained_0epoch_leaky": gist_0ep_full,
                "random_0_10_leaky": gist_noise_full,
                "leak_free": gist_lf_full,
                "bayes_markov_upper_bound": gist_bm_full,
            },
        },
    }

    out_json = RESULTS_DIR / "exp04_go_hipan.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (LOGS_DIR / "exp04_go_hipan.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nSaved JSON to {out_json}")


if __name__ == "__main__":
    main()
