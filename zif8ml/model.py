"""Features, models and paper-grouped validation."""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import (
    GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, cross_val_predict,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

LOG = ["ligand_zn_ratio", "zn_conc_mM", "time_min"]
DOSE = ["modulator_zn_ratio"]
LINEAR = ["temperature_C", "stirring"]
NUMERIC = LOG + DOSE + LINEAR
CATEGORICAL = ["zinc_salt", "solvent_class", "modulator"]
FEATURES = NUMERIC + CATEGORICAL


def _log_dose(x):
    return np.log10(x + 1e-3)


def preprocessor():
    impute = lambda: SimpleImputer(strategy="median")  # noqa: E731
    return make_column_transformer(
        (make_pipeline(impute(), FunctionTransformer(np.log10), StandardScaler()), LOG),
        (make_pipeline(impute(), FunctionTransformer(_log_dose), StandardScaler()), DOSE),
        (make_pipeline(impute(), StandardScaler()), LINEAR),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    )


# Hyperparameters were fixed by hand, not tuned: the dataset is too small for a
# nested search to be meaningful.
REGRESSORS = {
    "Baseline (median)": lambda: DummyRegressor(strategy="median"),
    "Ridge": lambda: Ridge(alpha=3),
    "SVR": lambda: SVR(C=1, epsilon=0.1),
    "Gradient boosting": lambda: GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.04, max_depth=3, subsample=0.7, random_state=0),
    "Random forest": lambda: RandomForestRegressor(
        300, min_samples_leaf=2, max_features=0.5, random_state=0),
}
CLASSIFIERS = {
    "Baseline (majority)": lambda: DummyClassifier(strategy="most_frequent"),
    "Logistic regression": lambda: LogisticRegression(
        C=0.5, class_weight="balanced", max_iter=3000),
    "SVM": lambda: SVC(C=2, class_weight="balanced"),
    "Gradient boosting": lambda: GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=2, subsample=0.7, random_state=0),
    "Random forest": lambda: RandomForestClassifier(
        300, min_samples_leaf=2, class_weight="balanced", random_state=0),
}
SIZE_MODEL = "Random forest"
FACET_MODEL = "Logistic regression"


def size_table(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["log_size"].notna()]


def facet_table(df: pd.DataFrame) -> pd.DataFrame:
    """Target: well-faceted crystals vs. every other labelled morphology."""
    out = df[df["morphology"].notna()].copy()
    out["faceted"] = (out["morphology"] == "Faceted").astype(int)
    return out


def splitter(grouped: bool, classification: bool, seed: int, n_splits: int = 5):
    cls = {
        (True, True): StratifiedGroupKFold, (True, False): GroupKFold,
        (False, True): StratifiedKFold, (False, False): KFold,
    }[(grouped, classification)]
    return cls(n_splits, shuffle=True, random_state=seed)


def oof(estimator, data, target, *, grouped=True, classification=False, seed=0):
    """Out-of-fold predictions (class-1 score for classification)."""
    pipe = make_pipeline(preprocessor(), estimator)
    method = "predict"
    if classification:
        method = "predict_proba" if hasattr(estimator, "predict_proba") else "decision_function"
    pred = cross_val_predict(
        pipe, data[FEATURES], data[target], groups=data["doi"],
        cv=splitter(grouped, classification, seed), method=method)
    return pred[:, 1] if method == "predict_proba" else pred


class Predictor:
    """Both final models fitted on all data, plus a similarity search."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        size, facet = size_table(df), facet_table(df)
        self.size_model = make_pipeline(
            preprocessor(), REGRESSORS[SIZE_MODEL]()).fit(size[FEATURES], size["log_size"])
        self.facet_model = make_pipeline(
            preprocessor(), CLASSIFIERS[FACET_MODEL]()).fit(facet[FEATURES], facet["faceted"])
        self.space = preprocessor().fit(self.df[FEATURES])
        self._known = self.space.transform(self.df[FEATURES])
        # Typical distance from a reaction to the closest one in *another* paper.
        doi = self.df["doi"].to_numpy()
        d = np.linalg.norm(self._known[:, None] - self._known[None], axis=2)
        d[doi[:, None] == doi[None]] = np.inf
        self.novelty_threshold = float(np.quantile(d.min(axis=1), 0.9))

    def predict(self, conditions: pd.DataFrame) -> pd.DataFrame:
        x = conditions[FEATURES]
        return pd.DataFrame({
            "log_size": self.size_model.predict(x),
            "p_faceted": self.facet_model.predict_proba(x)[:, 1],
        }, index=conditions.index)

    def neighbours(self, conditions: pd.DataFrame, k: int = 5) -> pd.DataFrame:
        """Closest literature reactions to a single set of conditions."""
        dist = np.linalg.norm(self._known - self.space.transform(conditions[FEATURES]), axis=1)
        idx = np.argsort(dist)[:k]
        return self.df.iloc[idx].assign(distance=dist[idx])
