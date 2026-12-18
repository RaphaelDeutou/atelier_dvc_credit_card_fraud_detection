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

## 6. Versioning des données (DVC)

Git versionne le code, la configuration et les pointeurs `.dvc` ; DVC stocke
les fichiers lourds dans son cache et sur le remote.

### Récupérer le dataset

```bash
# Option 1 : depuis le remote DVC (après un clone)
dvc pull

# Option 2 : depuis Kaggle (token API dans ~/.kaggle/kaggle.json)
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip
```

### Commandes utilisées pour la mise sous DVC

```bash
dvc init
git add .dvc/ .dvcignore && git commit -m "chore: initialise DVC"

mkdir -p C:/Users/user/dvc-storage
dvc remote add -d local C:/Users/user/dvc-storage
dvc remote list

dvc add data/raw/creditcard.csv
git add data/raw/creditcard.csv.dvc data/raw/.gitignore
git commit -m "data: versionne le dataset Credit Card Fraud (mlg-ulb)"
dvc push
dvc status -c        # "Cache and remote 'local' are in sync."
```

Le remote est un dossier local, adapté à l'atelier : seul le poste qui le
possède peut faire `dvc pull`. Pour un partage en équipe, le remplacer par un
stockage partagé (S3, Google Drive, DagsHub…).

## 7. Reproduction du pipeline

_À compléter (étapes DVC et MLflow)._

## 8. Journal de bord

- Version de Python : 3.12
- Version de DVC : 3.67.1
- Version du client Kaggle : 2.2.5
- Date de téléchargement du dataset : 2026-12-18
- Lignes × colonnes du CSV : 284 807 × 31 (492 fraudes, 0,173 %), 1 081 doublons, aucune valeur manquante
- Remote configuré : `local` → `C:/Users/user/dvc-storage` (par défaut)
- Hash DVC du dataset : `e90efcb83d69faf99fcab8b0255024de` (150 828 752 octets)
