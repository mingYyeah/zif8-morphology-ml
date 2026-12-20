import numpy as np
import pytest

from zif8ml.data import MORPHOLOGIES, load_clean


@pytest.fixture(scope="module")
def df():
    return load_clean()


def test_expected_size(df):
    assert len(df) == 240
    assert df["doi"].nunique() == 75
    assert df["log_size"].notna().sum() == 209


def test_values_are_physical(df):
    for col in ("ligand_zn_ratio", "zn_conc_mM", "time_min"):
        assert (df[col] > 0).all()
    assert (df["size_nm"].dropna() > 0).all()
    assert df["temperature_C"].between(-20, 200).all()
    assert set(df["morphology"].dropna()) == set(MORPHOLOGIES)
    assert set(df["stirring"].dropna()) == {0, 1, 2}


def test_article_entered_twice_is_kept_once(df):
    assert (df["doi"] == "10.1016/j.micromeso.2015.08.041").sum() == 7


def test_contradictory_rows_are_dropped():
    everything = load_clean(drop_inconsistent=False)
    assert everything["inconsistent"].sum() == 7


def test_surfactant_percent_is_converted(df):
    ctab = df[(df["doi"] == "10.1039/c1ce05780d") & df["modulator_name"].str.contains("CTAB")]
    # 0.0025 % w/w of 80.06 g water = 2.0 mg CTAB = 5.49 umol, over 0.975 mmol Zn
    assert ctab["modulator_zn_ratio"].min() == pytest.approx(0.00563, rel=0.01)
    assert np.corrcoef(ctab["modulator_zn_ratio"], ctab["log_size"])[0, 1] < -0.9
