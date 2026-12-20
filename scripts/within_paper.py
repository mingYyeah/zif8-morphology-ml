"""Check the main trends with controlled pairs: same paper, one variable changed.

Run:  python -m scripts.within_paper
"""
import json
from itertools import combinations

import numpy as np

from zif8ml.data import ROOT, load_clean
from zif8ml.model import size_table

# Solvent/Zn ratio instead of the derived Zn concentration, so that a change of
# one recorded amount counts as one change.
CONDITIONS = ["zinc_salt", "solvent", "modulator_name", "modulator_zn_ratio",
              "ligand_zn_ratio", "solvent_zn_ratio", "temperature_C", "time_min", "stirring"]
VARIABLES = ["ligand_zn_ratio", "temperature_C", "time_min", "modulator_zn_ratio"]


def same(a, b):
    if isinstance(a, str):
        return a == b
    return bool((np.isnan(a) and np.isnan(b)) or np.isclose(a, b, rtol=0.02, atol=1e-9))


def controlled_pairs(df, variable):
    """Yield (doi, solvent class, +1/-1/0) for the size change when `variable` goes up."""
    for doi, g in size_table(df).groupby("doi"):
        for (_, a), (_, b) in combinations(g.iterrows(), 2):
            changed = [c for c in CONDITIONS if not same(a[c], b[c])]
            if changed == [variable] and not np.isnan(a[variable] + b[variable]):
                lo, hi = (a, b) if a[variable] < b[variable] else (b, a)
                yield doi, a["solvent_class"], int(np.sign(hi["log_size"] - lo["log_size"]))


def summarise(df):
    out = {}
    for v in VARIABLES:
        pairs = list(controlled_pairs(df, v))
        votes = {}
        for doi, _, s in pairs:
            votes.setdefault(doi, []).append(s)
        trend = [np.sign(np.sum(s)) for s in votes.values()]
        out[v] = {"pairs": len(pairs), "papers": len(votes),
                  "papers_size_decreases": int(sum(t < 0 for t in trend)),
                  "papers_size_increases": int(sum(t > 0 for t in trend)),
                  "pairs_size_decreases": int(sum(s < 0 for *_, s in pairs)),
                  "pairs_size_increases": int(sum(s > 0 for *_, s in pairs))}
    return out


if __name__ == "__main__":
    result = summarise(load_clean())
    (ROOT / "reports" / "within_paper.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))
