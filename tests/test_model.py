import numpy as np
import pytest

from zif8ml.data import load_clean
from zif8ml.model import Predictor, facet_table, size_table, splitter


@pytest.fixture(scope="module")
def df():
    return load_clean()


@pytest.fixture(scope="module")
def predictor(df):
    return Predictor(df)


@pytest.mark.parametrize("classification", [True, False])
def test_no_paper_is_in_both_train_and_test(df, classification):
    data = facet_table(df) if classification else size_table(df)
    target = data["faceted"] if classification else data["log_size"]
    for train, test in splitter(True, classification, 0).split(data, target, data["doi"]):
        assert not set(data["doi"].iloc[train]) & set(data["doi"].iloc[test])


def test_predictions_are_in_range(df, predictor):
    out = predictor.predict(df)
    assert out["p_faceted"].between(0, 1).all()
    assert out["log_size"].between(np.log10(10), np.log10(1e6)).all()


def test_known_reaction_is_its_own_neighbour(df, predictor):
    near = predictor.neighbours(df.iloc[[0]])
    assert near["distance"].iloc[0] == pytest.approx(0)


def test_extreme_conditions_are_flagged_as_novel(df, predictor):
    odd = df.iloc[[0]].assign(ligand_zn_ratio=1000.0, temperature_C=150.0, time_min=1.0)
    assert predictor.neighbours(odd)["distance"].iloc[0] > predictor.novelty_threshold
