"""Enregistre le modèle du dernier run dans le Model Registry MLflow.

Entrées : mlflow_run.json (run produit par l'étape track), params.yaml (section mlflow)
Sortie  : registered_model.json (version et alias, ou rejet par le quality gate)

Quality gate : le modèle n'est enregistré que si sa PR AUC atteint
mlflow.min_pr_auc. La nouvelle version reçoit l'alias défini par
mlflow.alias (@staging) ; la promotion en @champion se fait au déploiement.

Usage hors pipeline (sans écrire registered_model.json) :
    python src/register.py --run-id <run_id>
"""

import argparse
import json
import os
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
PARAMS = ROOT / "params.yaml"
RUN_INFO = ROOT / "mlflow_run.json"
OUT = ROOT / "registered_model.json"
DEFAULT_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

# Tags copiés du run vers la version : lien modèle -> code -> données
LINEAGE_KEYS = ["git_commit", "git_branch", "dvc_data_hash", "dvc_model_hash", "model_type"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", help="run à enregistrer (défaut : mlflow_run.json)")
    args = parser.parse_args()

    cfg = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))["mlflow"]
    run_id = args.run_id or json.loads(RUN_INFO.read_text(encoding="utf-8"))["run_id"]

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    client = MlflowClient()
    run = client.get_run(run_id)
    pr_auc = run.data.metrics["pr_auc"]
    name = cfg["registered_model_name"]

    # ---- Quality gate --------------------------------------------------------
    if pr_auc < cfg["min_pr_auc"]:
        result = {
            "status": "rejected",
            "reason": f"pr_auc {pr_auc} < seuil {cfg['min_pr_auc']}",
            "run_id": run_id,
            "run_name": run.info.run_name,
        }
        print(f"QUALITY GATE KO : {result['reason']} -> modèle non enregistré")
    else:
        if not client.search_registered_models(filter_string=f"name = '{name}'"):
            client.create_registered_model(
                name,
                description="Détection de fraude carte bancaire (dataset mlg-ulb). "
                "Métrique principale : PR AUC. Entrée : Time, V1..V28, Amount ; "
                "sortie : probabilité de fraude.",
                tags={"task": "binary-classification", "dataset": "mlg-ulb/creditcardfraud"},
            )

        # Le modèle loggé par l'étape track est enregistré tel quel : la version
        # garde le lien vers son run (source_run_id).
        mv = mlflow.register_model(f"runs:/{run_id}/model", name)
        tags = {k: run.data.tags[k] for k in LINEAGE_KEYS if k in run.data.tags}
        tags.update({"pr_auc": str(pr_auc), "run_name": run.info.run_name, "quality_gate": "passed"})
        for key, value in tags.items():
            client.set_model_version_tag(name, mv.version, key, value)
        client.update_model_version(
            name,
            mv.version,
            description=f"Run {run.info.run_name} ({run_id}) : PR AUC {pr_auc} "
            f"≥ seuil {cfg['min_pr_auc']}.",
        )
        client.set_registered_model_alias(name, cfg["alias"], mv.version)

        result = {
            "status": "registered",
            "model_name": name,
            "version": int(mv.version),
            "alias": cfg["alias"],
            "model_uri": f"models:/{name}@{cfg['alias']}",
            "run_id": run_id,
            "run_name": run.info.run_name,
            "pr_auc": pr_auc,
        }
        print(f"QUALITY GATE OK : {name} v{mv.version} -> @{cfg['alias']} (pr_auc={pr_auc})")

    if args.run_id is None:
        OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
