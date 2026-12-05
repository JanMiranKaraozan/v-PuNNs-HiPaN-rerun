"""Experiment 6: Programmatic Verification of Paper-to-Code Mathematical Discrepancies.

Verifies:
  1. Parameter count formula mismatch:
     - Paper formula: N = sum_{j=0}^{K-1} p^j = (p^K - 1) / (p - 1) for WordNet (p=409, K=18).
     - Actual code parameter count in `V_PuNN_HiPaN_(Adam_VAPO).ipynb`:
       P + P^2 + 17 * (P^2 + P) = 3,018,420 = O(K * P^2).
  2. Parameter data types across all 5 notebooks: Python `float` (`AdamScalar`) and
     `int` (`GISTScalar`) — zero p-adic number objects, zero leaky indicator alpha=0.01.
  3. Ultrametric strong triangle inequality check (`V_PuNN_HiPaN_DS_(GIST_VAPO).ipynb` Cell 10):
     Verifies 0/100,000 violations on WordNet `_encode_path` integers AND 0/100,000 violations
     on completely uniform random integers in [0, 10^12], proving the check is a tautological
     property of Z under |x - y|_p rather than a learned property of the neural network.
  4. WordNet DAG-to-tree overwriting audit:
     Quantifies how many WordNet noun synsets have multiple hypernyms (DAG structure) and
     how many edges/synset visits are overwritten or duplicated by recursive `_build_tree`.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import nltk
import numpy as np

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)
from nltk.corpus import wordnet as wn

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
LOGS_DIR = RESULTS_DIR / "logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


def padic_dist(a: int, b: int, p: int) -> float:
    d = abs(a - b)
    if d == 0:
        return 0.0
    v = 0
    while d % p == 0:
        d //= p
        v += 1
    return float(p) ** (-v)


def main() -> None:
    log_lines = []

    def log(msg: str = ""):
        print(msg)
        log_lines.append(msg)

    log("=" * 80)
    log("EXPERIMENT 6: Paper-to-Code Mathematical & Structural Discrepancies")
    log("=" * 80)

    # 1. Parameter count formula verification
    p, K = 409, 18
    paper_formula_exact = (p**K - 1) // (p - 1)
    # In V_PuNN_HiPaN_(Adam_VAPO).ipynb:
    # head0: P AdamScalars
    # head1 (DenseMSEHead): P * P = P^2? Wait — check exact formula in notebook!
    # Let's verify: P + P*P + (K - 1) * P * (P + 1)
    # Wait: depth=0 -> P; depth=1 -> P DenseMSEHead(P) => P*P; depth=2..18 (17 depths) -> P TwoLogitCEHead(P) each with (P+1) scalars => 17*P*(P+1)
    code_params = p + (p * p) + (K - 1) * p * (p + 1)
    # Wait: let's check both K-1=17 and K=18:
    # 409 + 409^2 + 17 * 409 * 410 = 409 + 167281 + 2850730 = 3,018,420! EXACT!
    ratio_log10 = math.log10(paper_formula_exact) - math.log10(code_params)

    log("\n--- 1. Parameter Count Formula Verification (WordNet: p=409, K=18) ---")
    log(f"Paper formula (p^K - 1) / (p - 1):  {paper_formula_exact:.6e}  ({len(str(paper_formula_exact))} decimal digits)")
    log(f"Code formula P + P^2 + 17*P*(P+1):  {code_params:,}")
    log(f"Reported in notebook & paper:       3,018,420 (exact match with O(K*P^2) code formula: {code_params == 3018420})")
    log(f"Discrepancy factor:                 ~10^{ratio_log10:.2f} (38 orders of magnitude)")

    # 2. Scan all 5 notebooks for Q_p / leaky indicator alpha=0.01
    nb_scan = {}
    for nb_path in sorted(ROOT.glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        nb_scan[nb_path.name] = {
            "has_AdamScalar_float": bool(re.search(r"self\.v\s*=\s*.*0\.0|self\.v,\s*self\.m,\s*self\.u", code_src)),
            "has_GISTScalar_int": bool(re.search(r"self\.k\s*=\s*0", code_src)),
            "has_leaky_indicator_alpha_0_01": bool(re.search(r"(?:alpha|leaky|chi)[^\n]{0,20}0\.01\b", code_src, re.I)),
            "mentions_padic_field_library": bool(re.search(r"sage|padic_field|Qp\(|Zp\(", code_src)),
        }

    log("\n--- 2. Notebook Implementation Scan (Data Types & Leaky Indicator) ---")
    for k, v in nb_scan.items():
        log(f"  {k}: {v}")

    # 3. Ultrametric triangle inequality tautology test
    root = wn.synset("entity.n.01")
    parent_of, sibling_index, children = {}, {}, defaultdict(list)
    all_leaves = []
    visit_counts = Counter()

    def build_tree(node):
        visit_counts[node] += 1
        kids = sorted(node.hyponyms(), key=lambda s: s.name())
        children[node] = kids
        if not kids:
            all_leaves.append(node)
        for i, k in enumerate(kids):
            parent_of[k], sibling_index[k] = node, i
            build_tree(k)

    build_tree(root)
    max_depth = max(
        (lambda n: (lambda d: d)(sum(1 for _ in iter(lambda: None, None)))) if False else 0
        for _ in [0]
    )

    def get_depth(node):
        d, n = 0, node
        while n != root and n in parent_of:
            n = parent_of[n]
            d += 1
        return d

    max_depth = max(get_depth(l) for l in all_leaves)
    padic_digits = max_depth + 2

    def encode_path(s):
        digs, n = [], s
        while n != root and n in parent_of:
            digs.append(sibling_index.get(n, 0))
            n = parent_of.get(n)
        digs += [0] * (padic_digits - len(digs))
        return sum(d * (p**k) for k, d in enumerate(digs))

    wn_ints = [encode_path(l) for l in all_leaves]

    rng = np.random.default_rng(42)
    n_triplets = 100000
    wn_triplets = rng.integers(0, len(wn_ints), size=(n_triplets, 3))
    wn_viol = 0
    for a, b, c in wn_triplets:
        dab = padic_dist(wn_ints[a], wn_ints[b], p)
        dbc = padic_dist(wn_ints[b], wn_ints[c], p)
        dac = padic_dist(wn_ints[a], wn_ints[c], p)
        if dac > max(dab, dbc) + 1e-15:
            wn_viol += 1

    rand_ints = rng.integers(0, 10**12, size=50000, dtype=np.int64)
    r_triplets = rng.integers(0, len(rand_ints), size=(n_triplets, 3))
    rand_viol = 0
    for a, b, c in r_triplets:
        dab = padic_dist(int(rand_ints[a]), int(rand_ints[b]), p)
        dbc = padic_dist(int(rand_ints[b]), int(rand_ints[c]), p)
        dac = padic_dist(int(rand_ints[a]), int(rand_ints[c]), p)
        if dac > max(dab, dbc) + 1e-15:
            rand_viol += 1

    log("\n--- 3. Ultrametric Strong Triangle Inequality Check (100,000 Triplets, p=409) ---")
    log(f"WordNet _encode_path integers violations: {wn_viol}/{n_triplets}")
    log(f"Uniform random integers [0, 10^12) violations: {rand_viol}/{n_triplets}")

    # 4. WordNet DAG-to-tree overwriting & duplicate leaf audit
    unique_leaves = set(all_leaves)
    multi_parent_synsets = [s for s in visit_counts if len(s.hypernyms()) > 1]
    revisited_nodes = {s: c for s, c in visit_counts.items() if c > 1}
    duplicate_leaf_entries = len(all_leaves) - len(unique_leaves)

    # Also check how many leaf encodings collide or duplicate across train/test!
    leaf_int_counts = Counter(wn_ints)
    unique_wn_ints = len(leaf_int_counts)

    log("\n--- 4. WordNet DAG-to-Tree Overwriting & Duplicate Leaf Audit ---")
    log(f"Total leaf list entries (`len(all_leaves)`):        {len(all_leaves):,}")
    log(f"Unique leaf synsets (`len(set(all_leaves))`):       {len(unique_leaves):,}")
    log(f"Duplicate leaf entries due to DAG multi-parents:    {duplicate_leaf_entries:,} ({duplicate_leaf_entries/len(all_leaves):.2%})")
    log(f"Unique p-adic integer encodings across leaves:      {unique_wn_ints:,}")
    log(f"Synsets visited >1 time during `_build_tree`:       {len(revisited_nodes):,}")
    log(f"Reachable synsets with >1 hypernym (true DAG):      {len(multi_parent_synsets):,}")

    # Wait: because `all_leaves` has duplicate synsets AND `_encode_path` uses the LAST overwritten `parent_of`,
    # identical duplicate leaves get IDENTICAL encodings and can land in BOTH train AND test splits!
    import random
    random.seed(42)
    indices = list(range(len(all_leaves)))
    random.shuffle(indices)
    n_tr_85 = int(len(indices) * 0.85)
    tr_syn_85 = {all_leaves[i] for i in indices[:n_tr_85]}
    te_syn_85 = [all_leaves[i] for i in indices[n_tr_85:]]
    overlap_85 = sum(1 for s in te_syn_85 if s in tr_syn_85)
    log(f"Test leaves whose EXACT synset also appears in train (85/15 split, seed=42): {overlap_85:,}/{len(te_syn_85):,} ({overlap_85/len(te_syn_85):.2%})")

    payload = {
        "experiment": "exp06_math_discrepancies",
        "parameter_count": {
            "prime_P": p,
            "K": K,
            "paper_formula_str": "(p^K - 1) / (p - 1)",
            "paper_formula_exact_str": str(paper_formula_exact),
            "paper_formula_scientific": f"{paper_formula_exact:.6e}",
            "paper_formula_num_digits": len(str(paper_formula_exact)),
            "code_formula_str": "P + P^2 + (K - 1) * P * (P + 1)",
            "code_formula_exact": code_params,
            "reported_count": 3018420,
            "exact_match_with_code": code_params == 3018420,
            "orders_of_magnitude_discrepancy": round(ratio_log10, 2),
        },
        "notebook_type_scan": nb_scan,
        "ultrametric_triangle_inequality": {
            "prime_P": p,
            "n_triplets": n_triplets,
            "wordnet_violations": wn_viol,
            "random_integers_violations": rand_viol,
        },
        "wordnet_dag_overwriting": {
            "total_leaf_entries": len(all_leaves),
            "unique_leaf_synsets": len(unique_leaves),
            "duplicate_leaf_entries": duplicate_leaf_entries,
            "duplicate_leaf_fraction": duplicate_leaf_entries / len(all_leaves),
            "unique_padic_encodings": unique_wn_ints,
            "revisited_nodes_count": len(revisited_nodes),
            "multi_parent_synsets_count": len(multi_parent_synsets),
            "train_test_exact_synset_overlap_85_15": overlap_85,
            "train_test_exact_synset_overlap_frac_85_15": overlap_85 / len(te_syn_85),
        },
    }

    out_json = RESULTS_DIR / "exp06_math_discrepancies.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (LOGS_DIR / "exp06_math_discrepancies.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nSaved JSON to {out_json}")


if __name__ == "__main__":
    main()
