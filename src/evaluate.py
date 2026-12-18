"""Évalue le modèle sur le jeu de test.

Entrées : models/model.pkl, data/processed/test.csv, params.yaml (section evaluate)
Sorties : metrics.json, reports/confusion_matrix.png, reports/pr_curve.png
"""

import json
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
import yaml

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "processed" / "test.csv"
MODEL = ROOT / "models" / "model.pkl"
METRICS = ROOT / "metrics.json"
REPORTS = ROOT / "reports"
TARGET = "Class"


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["evaluate"]


def main() -> None:
    params = load_params()
    df = pd.read_csv(TEST)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    model = joblib.load(MODEL)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= params["threshold"]).astype(int)

    # PR AUC = métrique principale (classes très déséquilibrées)
    metrics = {
        "pr_auc": round(average_precision_score(y, proba), 4),
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "recall": round(recall_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred), 4),
        "accuracy": round(accuracy_score(y, pred), 4),
    }
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    REPORTS.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["normale", "fraude"])
    plt.title(f"Matrice de confusion (seuil {params['threshold']})")
    plt.savefig(REPORTS / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close()

    PrecisionRecallDisplay.from_predictions(y, proba, name="modèle")
    plt.title(f"Courbe précision-rappel (PR AUC = {metrics['pr_auc']})")
    plt.savefig(REPORTS / "pr_curve.png", dpi=120, bbox_inches="tight")
    plt.close()

    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
