"""Prépare le dataset Credit Card Fraud.

Entrée : data/raw/creditcard.csv
Sorties : data/processed/train.csv, data/processed/test.csv
"""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "creditcard.csv"
OUT = ROOT / "data" / "processed"
TARGET = "Class"


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["prepare"]


def main() -> None:
    params = load_params()
    df = pd.read_csv(RAW)
    n_raw = len(df)

    # Doublons exacts : sans suppression, une même transaction peut se
    # retrouver à la fois dans le train et dans le test (fuite de données).
    df = df.drop_duplicates().reset_index(drop=True)

    # Contrôles qualité minimaux : la suite du pipeline en dépend
    assert df.isna().sum().sum() == 0, "valeurs manquantes inattendues"
    assert set(df[TARGET].unique()) <= {0, 1}, "cible non binaire"

    # Split stratifié : les fraudes (0,17 %) sont réparties dans les deux jeux
    train, test = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df[TARGET],
    )

    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)
    print(
        f"{n_raw - len(df)} doublons supprimés | "
        f"train : {len(train)} lignes ({int(train[TARGET].sum())} fraudes) | "
        f"test : {len(test)} lignes ({int(test[TARGET].sum())} fraudes)"
    )


if __name__ == "__main__":
    main()
