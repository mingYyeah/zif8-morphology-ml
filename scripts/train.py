"""Validate every model and write reports/metrics.json + reports/oof_*.csv.

Run from the repository root:  python -m scripts.train
"""
import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from zif8ml.data import ROOT, load_clean
from zif8ml.model import (
    CLASSIFIERS, FACET_MODEL, FEATURES, REGRESSORS, SIZE_MODEL,
    facet_table, oof, preprocessor, size_table, splitter,
)

SEEDS = range(5)
OUT = ROOT / "reports"


def size_scores(y, p):
    return {"r2": r2_score(y, p), "mae_log10": mean_absolute_error(y, p),
            "within_2x": float(np.mean(np.abs(y - p) <= np.log10(2)))}


def facet_scores(y, p, threshold):
    return {"roc_auc": roc_auc_score(y, p),
            "balanced_accuracy": balanced_accuracy_score(y, p > threshold)}


def evaluate(task, name, grouped, data):
    is_clf = task == "facet"
    target = "faceted" if is_clf else "log_size"
    make = (CLASSIFIERS if is_clf else REGRESSORS)[name]
    y, preds, scores = data[target].to_numpy(), [], []
    for seed in SEEDS:
        p = oof(make(), data, target, grouped=grouped, classification=is_clf, seed=seed)
        preds.append(p)
        threshold = 0.5 if hasattr(make(), "predict_proba") else 0.0
        scores.append(facet_scores(y, p, threshold) if is_clf else size_scores(y, p))
    summary = {k: [float(np.mean([s[k] for s in scores])), float(np.std([s[k] for s in scores]))]
               for k in scores[0]}
    return (task, name, "grouped" if grouped else "random"), summary, np.mean(preds, axis=0)


def importance(task, data):
    """Permutation importance measured on held-out papers."""
    is_clf = task == "facet"
    target = "faceted" if is_clf else "log_size"
    est = CLASSIFIERS[FACET_MODEL] if is_clf else REGRESSORS[SIZE_MODEL]
    runs = []
    for seed in range(2):
        split = splitter(True, is_clf, seed).split(data, data[target], data["doi"])
        for train, test in split:
            a, b = data.iloc[train], data.iloc[test]
            pipe = make_pipeline(preprocessor(), est()).fit(a[FEATURES], a[target])
            runs.append(permutation_importance(
                pipe, b[FEATURES], b[target], n_repeats=5, random_state=seed,
                scoring="roc_auc" if is_clf else "neg_mean_absolute_error").importances_mean)
    return {f: [float(m), float(s)] for f, m, s in
            zip(FEATURES, np.mean(runs, 0), np.std(runs, 0) / np.sqrt(len(runs)))}


def paper_bootstrap(data, y, p, metric, n=1000):
    """95 % interval obtained by resampling whole papers, not rows."""
    rng = np.random.default_rng(0)
    rows = list(data.reset_index(drop=True).groupby("doi").indices.values())
    values = []
    for _ in range(n):
        idx = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        if len(np.unique(y[idx])) > 1:
            values.append(metric(y[idx], p[idx]))
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def four_class(data):
    """The original 4-class task, reported because it was tried and is weak."""
    f1 = []
    for seed in SEEDS:
        p = cross_val_predict(
            make_pipeline(preprocessor(), CLASSIFIERS[FACET_MODEL]()), data[FEATURES],
            data["morphology"], groups=data["doi"],
            cv=StratifiedGroupKFold(5, shuffle=True, random_state=seed))
        f1.append(f1_score(data["morphology"], p, average="macro"))
    return float(np.mean(f1))


def main():
    df = load_clean()
    tables = {"size": size_table(df), "facet": facet_table(df)}
    models = {"size": REGRESSORS, "facet": CLASSIFIERS}
    jobs = [(t, n, g) for t in tables for n in models[t] for g in (True, False)]
    results = Parallel(n_jobs=4)(
        [delayed(evaluate)(t, n, g, tables[t]) for t, n, g in jobs])
    imp = Parallel(n_jobs=2)([delayed(importance)(t, tables[t]) for t in tables])

    scores, preds = {}, {}
    for (task, name, scheme), summary, p in results:
        scores.setdefault(task, {}).setdefault(name, {})[scheme] = summary
        preds[task, name, scheme] = p

    size, facet = tables["size"], tables["facet"]
    ps = preds["size", SIZE_MODEL, "grouped"]
    pf = preds["facet", FACET_MODEL, "grouped"]
    ys, yf = size["log_size"].to_numpy(), facet["faceted"].to_numpy()
    metrics = {
        "data": {"rows": len(df), "papers": int(df["doi"].nunique()),
                 "size_rows": len(size), "size_papers": int(size["doi"].nunique()),
                 "morphology_rows": len(facet), "morphology_papers": int(facet["doi"].nunique()),
                 "faceted_rows": int(yf.sum())},
        "final_models": {"size": SIZE_MODEL, "facet": FACET_MODEL},
        "scores": scores,
        "paper_bootstrap_95ci": {"size_r2": paper_bootstrap(size, ys, ps, r2_score),
                                 "facet_roc_auc": paper_bootstrap(facet, yf, pf, roc_auc_score)},
        # Half-width of an 80 % prediction interval, from errors on unseen papers.
        "size_interval80_log10": float(np.quantile(np.abs(ys - ps), 0.8)),
        "four_class_macro_f1": four_class(facet),
        "permutation_importance": dict(zip(tables, imp)),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    size.assign(pred_log_size=ps)[["doi", "solvent_class", "log_size", "pred_log_size"]].to_csv(
        OUT / "oof_size.csv", index=False)
    facet.assign(p_faceted=pf)[["doi", "morphology", "faceted", "p_faceted"]].to_csv(
        OUT / "oof_facet.csv", index=False)
    print(json.dumps({k: v for k, v in metrics.items()}, indent=1))


if __name__ == "__main__":
    main()
