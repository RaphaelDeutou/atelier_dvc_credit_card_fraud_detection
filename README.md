# Détection de fraude à la carte bancaire : pipeline MLOps

Projet fil rouge de la formation CODA MLO : construire un pipeline MLOps
reproductible, traçable et déployable autour d'un modèle de détection de fraude.

> L'objectif n'est pas le meilleur modèle, mais le meilleur pipeline autour
> d'un modèle raisonnable.

## 1. Contexte et objectif métier

Détecter les transactions frauduleuses par carte bancaire afin de les bloquer
ou de les envoyer en revue manuelle, tout en limitant les fausses alertes.

## 2. Jeu de données

| Élément | Valeur |
|---|---|
| Source | Kaggle : [mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Volume | 284 807 transactions, 31 colonnes (~144 Mo) |
| Cible | `Class` (1 = fraude, 0 = normale), classification binaire |
| Features | `Time`, `Amount`, `V1`…`V28` (composantes PCA anonymisées) |
| Particularités | Très déséquilibré : 492 fraudes (0,17 %), aucune valeur manquante |
| Versioning | DVC (le CSV dépasse la limite de 100 Mo de GitHub) |

## 3. Métrique cible

- **Métrique principale : PR AUC (average precision)**. Avec 0,17 % de
  positifs, l'accuracy est trompeuse (99,8 % en prédisant toujours « normal »)
  et la ROC AUC est optimiste.
- Métriques secondaires : recall, precision, F1, ROC AUC.
- Quality gate : PR AUC ≥ 0,70 pour enregistrer un modèle dans le registre.

## 4. Structure du dépôt

```
.
├── data/raw/          # données brutes (suivies par DVC)
├── data/processed/    # train/test (sorties du pipeline DVC)
├── src/               # code : prepare, train, evaluate, register
├── app/               # service FastAPI (jour 4)
├── models/            # artefacts modèles locaux (suivis par DVC)
├── reports/           # matrice de confusion, courbes
├── monitoring/        # Prometheus, Grafana, Alertmanager (jours 3 et 6)
├── docker/            # Dockerfile, docker-compose (jour 4)
├── params.yaml        # hyperparamètres et seuils
├── dvc.yaml           # pipeline DVC
└── requirements.txt   # dépendances épinglées
```

## 5. Installation

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate    | Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
dvc version
```

## 6. Reproduction du pipeline

_À compléter (étapes DVC et MLflow)._

## 7. Journal de bord

- Version de Python : 3.12
- Version de DVC : 3.67.1
- Remote DVC :
- Hash DVC du dataset :
