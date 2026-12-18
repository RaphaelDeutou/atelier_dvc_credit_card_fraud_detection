"""Trace un run MLflow à partir des sorties du pipeline DVC.

Entrées : params.yaml, metrics.json, models/model.pkl, reports/*.png,
          data/processed/test.csv, data/raw/creditcard.csv.dvc
Sortie  : mlflow_run.json (identifiant du run, utilisé par l'étape register)

Chaque run est relié à son code (commit Git) et à ses données (hash DVC),
ce qui rend tout modèle traçable jusqu'à son jeu d'entraînement.
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from mlflow.models import infer_signature

ROOT = Path(__file__).resolve().parents[1]
PARAMS = ROOT / "params.yaml"
METRICS = ROOT / "metrics.json"
MODEL = ROOT / "models" / "model.pkl"
TEST = ROOT / "data" / "processed" / "test.csv"
DATA_DVC = ROOT / "data" / "raw" / "creditcard.csv.dvc"
REPORTS = ROOT / "reports"
RUN_INFO = ROOT / "mlflow_run.json"
TARGET = "Class"

# Tracking local par défaut : base SQLite (nécessaire au Model Registry)
DEFAULT_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_LOCATION = (ROOT / "mlartifacts").as_uri()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_name(train: dict) -> str:
    if train["model"] == "random_forest":
        return f"rf-n{train['n_estimators']}-d{train['max_depth']}"
    return "logreg"


def main() -> None:
    params = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    cfg = params["mlflow"]

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    if mlflow.get_experiment_by_name(cfg["experiment_name"]) is None:
        mlflow.create_experiment(cfg["experiment_name"], artifact_location=ARTIFACT_LOCATION)
    mlflow.set_experiment(cfg["experiment_name"])

    # Traçabilité : code (Git) et données (DVC)
    data_hash = yaml.safe_load(DATA_DVC.read_text(encoding="utf-8"))["outs"][0]["md5"]
    lineage = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        # True si le code, la config ou le pipeline diffèrent du commit loggé
        "git_dirty": str(bool(git("diff", "--name-only", "HEAD", "--", "src", "params.yaml", "dvc.yaml"))),
        "dvc_data_hash": data_hash,
        "dvc_model_hash": md5(MODEL),
    }

    test = pd.read_csv(TEST)
    X_test = test.drop(columns=[TARGET])
    model = joblib.load(MODEL)

    with mlflow.start_run(run_name=run_name(params["train"])) as run:
        # Paramètres : tout params.yaml (aplati) + lignage
        flat = {f"{section}.{k}": v for section, values in params.items() for k, v in values.items()}
        mlflow.log_params(flat)
        mlflow.log_params(lineage)
        mlflow.set_tags({**lineage, "model_type": params["train"]["model"], "pipeline": "dvc"})

        mlflow.log_metrics(metrics)

        # Artefacts : rapports, métriques, configuration
        for png in sorted(REPORTS.glob("*.png")):
            mlflow.log_artifact(str(png), artifact_path="reports")
        mlflow.log_artifact(str(METRICS))
        mlflow.log_artifact(str(PARAMS), artifact_path="config")

        # Jeu de test utilisé pour l'évaluation (empreinte + schéma)
        dataset = mlflow.data.from_pandas(
            test, source=str(TEST.relative_to(ROOT)), name="creditcard-test", targets=TARGET
        )
        mlflow.log_input(dataset, context="evaluation")

        # Modèle au format MLflow, avec signature et exemple d'entrée
        # MLflow sérialise avec skops : seul le type Tree (arbres sklearn) doit être
        # déclaré de confiance, car le modèle est produit par notre propre pipeline.
        sample = X_test.head(5)
        trusted = ["sklearn.tree._tree.Tree"] if params["train"]["model"] == "random_forest" else None
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(sample, model.predict_proba(sample)[:, 1]),
            input_example=sample,
            skops_trusted_types=trusted,
        )

        info = {
            "run_id": run.info.run_id,
            "run_name": run.info.run_name,
            "experiment_id": run.info.experiment_id,
            "model_uri": f"runs:/{run.info.run_id}/model",
            "pr_auc": metrics["pr_auc"],
        }

    RUN_INFO.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"run MLflow '{info['run_name']}' ({info['run_id']}) : pr_auc={metrics['pr_auc']}")


if __name__ == "__main__":
    main()
