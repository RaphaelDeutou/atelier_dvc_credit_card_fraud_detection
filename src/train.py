"""Entraîne un modèle de détection de fraude.

Entrée : data/processed/train.csv, params.yaml (section train)
Sortie : models/model.pkl
"""

from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train.csv"
MODEL = ROOT / "models" / "model.pkl"
TARGET = "Class"


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["train"]


def build_model(params: dict) -> Pipeline:
    """Construit le pipeline sklearn à partir de params.yaml."""
    class_weight = params.get("class_weight")
    if params["model"] == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            class_weight=class_weight,
            random_state=params["random_state"],
            n_jobs=-1,
        )
    elif params["model"] == "logistic_regression":
        clf = LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            random_state=params["random_state"],
        )
    else:
        raise ValueError(f"modèle inconnu : {params['model']}")

    # Toutes les features sont numériques (V1..V28 issues d'une PCA, Time, Amount) :
    # une standardisation suffit (utile pour la régression logistique).
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def main() -> None:
    params = load_params()
    df = pd.read_csv(TRAIN)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    model = build_model(params)
    model.fit(X, y)

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL)
    print(f"{params['model']} entraîné sur {len(df)} lignes -> {MODEL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
