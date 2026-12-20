"""Load and clean the literature dataset (Zenodo 10.5281/zenodo.8153451)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "ZIF8_Database.csv"

MORPHOLOGIES = ["Faceted", "Poor-faceted", "Quasispherical", "Aggregated"]
_MORPHOLOGY = {
    **{m: m for m in MORPHOLOGIES},
    "Agregated": "Aggregated",  # typo in the source
    "Spherical": "Quasispherical",
    # "Random" (6 rows) is not a class defined by the dataset authors -> missing
}

# 0 = quiescent, 1 = stirred only at the start, 2 = stirred throughout.
# "SI" and "-" are ambiguous and stay missing.
_STIRRING = {
    "No": 0, "Autoclave": 0,
    "Initial": 1, "5 min": 1, "Initial (30 min)": 1,
    "Yes": 2, "Yes dropwise": 2,
}

# Molar volume of the pure solvent in L/mol (M / density near 25 C).
MOLAR_VOLUME = {
    "Water": 0.01807, "Methanol": 0.0407, "Ethanol": 0.0587, "DMF": 0.0774,
    "n-propanol": 0.0751, "2-propanol": 0.0769, "i-propanol": 0.0769,
    "n-butanol": 0.0920, "2-butanol": 0.0924, "n-octanol": 0.1584,
    "Acetone": 0.0740, "DMSO": 0.0713,
}

# g/mol, for surfactant doses given as % w/w of the (aqueous) solution.
SURFACTANT_MOLAR_MASS = {"CTAB": 364.45, "STAC": 348.05, "TPABr": 266.26, "CTAC": 320.00}
WATER_MOLAR_MASS = 18.015

ROOM_TEMPERATURE = 25.0
RATIO_TOLERANCE = 0.25


def _number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.replace("*", "", regex=False), errors="coerce")


def _salt(name: str) -> str:
    if "NO3" in name:
        return "Nitrate"
    if "CH3COO" in name:
        return "Acetate"
    if any(x in name for x in ("Cl2", "Br", "I")) and "ClO4" not in name:
        return "Halide"
    return "Other"


def _modulator(name: str) -> str:
    if name == "-":
        return "None"
    if name.startswith(("Sodium formate", "Sodium acetate")):
        return "Carboxylate"
    if name.startswith(("n-butylamine", "Triethylamine", "Ammonia", "1-methylimidazole")):
        return "Amine/base"
    if any(x in name for x in ("CTAB", "CTAC", "STAC", "TPABr", "PVP", "Brij")):
        return "Surfactant/polymer"
    return "Other"


def _modulator_mmol(raw: pd.DataFrame, solvent: pd.Series) -> pd.Series:
    """Modulator amount in mmol, converting '% w/w' entries for aqueous surfactants."""
    amount = raw["Modulador"]
    percent = pd.to_numeric(
        amount.str.extract(r"^([\d.]+)\s*%\s*w/w$")[0], errors="coerce")
    molar_mass = raw["Modulator_name"].str.extract(r"\((\w+)\)$")[0].map(SURFACTANT_MOLAR_MASS)
    water_mg = (solvent * WATER_MOLAR_MASS).where(raw["Solvent_name"] == "Water")
    return _number(amount).fillna(percent / 100 * water_mg / molar_mass)


def _inconsistent(raw: pd.DataFrame, ligand: pd.Series, solvent: pd.Series) -> pd.Series:
    """Rows whose reported Zn:HmIm:...:solvent ratio contradicts the listed amounts."""
    parts = raw["Molar_ratio"].str.split(":")
    zn = pd.to_numeric(parts.str[0], errors="coerce")
    r_lig = pd.to_numeric(parts.str[1], errors="coerce") / zn
    r_solv = pd.to_numeric(parts.str[-1], errors="coerce") / zn
    return ((r_lig / ligand - 1).abs() > RATIO_TOLERANCE) | (
        (r_solv / solvent - 1).abs() > RATIO_TOLERANCE
    )


def load_clean(path: Path = RAW_CSV, drop_inconsistent: bool = True) -> pd.DataFrame:
    # The file has a .csv extension but is tab separated.
    raw = pd.read_csv(path, sep="\t", dtype=str)
    raw = raw.apply(lambda c: c.str.strip())

    zinc, hmim, solvent = (_number(raw[c]) for c in ("Zinc", "HmIm", "Solvent"))
    solvent_l = solvent / 1000 * raw["Solvent_name"].map(MOLAR_VOLUME)
    size = _number(raw["TEM_SEM_Diameter"])
    has_mod = raw["Modulator_name"] != "-"

    df = pd.DataFrame({
        "doi": raw["DOI"].str.lower(),
        "zinc_salt": raw["Zinc_salt"].map(_salt),
        "solvent": raw["Solvent_name"].replace({"i-propanol": "2-propanol"}),
        "solvent_class": raw["Solvent_name"].where(
            raw["Solvent_name"].isin(["Methanol", "Water"]), "Other"),
        "modulator": raw["Modulator_name"].map(_modulator),
        "modulator_name": raw["Modulator_name"],
        "ligand_zn_ratio": hmim / zinc,
        "solvent_zn_ratio": solvent / zinc,
        "zn_conc_mM": zinc / solvent_l,
        "modulator_zn_ratio": (_modulator_mmol(raw, solvent) / zinc).where(has_mod, 0.0),
        "temperature_C": _number(raw["Temperature"].replace({"RT": str(ROOM_TEMPERATURE)})),
        "time_min": _number(raw["Reaction_time"]),
        "stirring": raw["Stirring"].map(_STIRRING).astype(float),
        "size_nm": size.where(size > 0),
        "size_from_image": raw["TEM_SEM_Diameter"].str.contains("*", regex=False),
        "morphology": raw["Particle_morphology"].map(_MORPHOLOGY),
        "bet_m2_g": _number(raw["BET_surface_area"]),
    })
    df["log_size"] = np.log10(df["size_nm"])
    df["inconsistent"] = _inconsistent(raw, df["ligand_zn_ratio"], df["solvent_zn_ratio"])
    # One article was entered twice under different Paper_number values.
    key = ["doi", "zinc_salt", "solvent", "modulator_name", "ligand_zn_ratio",
           "temperature_C", "time_min", "stirring", "size_nm"]
    first_entry = raw.groupby(df["doi"])["Paper_number"].transform("first")
    second_entry = raw["Paper_number"] != first_entry
    df = df[~(second_entry & df.duplicated(key))]
    if drop_inconsistent:
        df = df[~df["inconsistent"]]
    return df.reset_index(drop=True)
