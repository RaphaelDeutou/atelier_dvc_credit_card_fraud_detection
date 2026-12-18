# Détection de fraude à la carte bancaire : pipeline MLOps

Projet fil rouge de la formation CODA MLO : construire un pipeline MLOps
reproductible, traçable et déployable autour d'un modèle de détection de fraude.

> L'objectif n'est pas le meilleur modèle, mais le meilleur pipeline autour
> d'un modèle raisonnable.

# Participants:
  - **Raphael Deutou Toko**
  - **Klein Tene**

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
├── src/               # code : prepare, train, evaluate, track, register
├── app/               # service FastAPI (jour 4)
├── models/            # artefacts modèles locaux (suivis par DVC)
├── reports/           # matrice de confusion, courbes
├── monitoring/        # Prometheus, Grafana, Alertmanager (jours 3 et 6)
├── docker/            # Dockerfile, docker-compose (jour 4)
├── params.yaml        # hyperparamètres et seuils
├── FICHE_PROJET.md    # objectif, métrique, stratégie de déploiement, risques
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

## 7. Pipeline DVC

### Commande unique de reproduction

```bash
dvc pull      # récupère données et artefacts depuis le remote
dvc repro     # rejoue uniquement les étapes dont une dépendance a changé
dvc metrics show
```

### Étapes (`dvc.yaml`)

```
data/raw/creditcard.csv.dvc ──> prepare ──> train ──> evaluate ──> track (MLflow) ──> register (Model Registry)
```

| Étape | Script | Dépendances | Paramètres | Sorties |
|---|---|---|---|---|
| prepare | `src/prepare.py` | `creditcard.csv` | `prepare.test_size`, `prepare.random_state` | `data/processed/` (train.csv, test.csv) |
| train | `src/train.py` | `train.csv` | `train.model`, `n_estimators`, `max_depth`, `class_weight`, `random_state` | `models/model.pkl` |
| evaluate | `src/evaluate.py` | `model.pkl`, `test.csv` | `evaluate.threshold` | `metrics.json` (métriques), `reports/*.png` (plots) |
| track | `src/track.py` | modèle, métriques, rapports, `creditcard.csv` | `train`, `evaluate`, `mlflow.experiment_name` | run MLflow + `mlflow_run.json` |
| register | `src/register.py` | `mlflow_run.json` | `mlflow.registered_model_name`, `min_pr_auc`, `alias` | version du registre + `registered_model.json` |

- **prepare** : supprime les 1 081 doublons exacts (sinon fuite train/test),
  contrôle l'absence de valeurs manquantes, puis fait un split stratifié 80/20
  (378 fraudes en train, 95 en test).
- **train** : `StandardScaler` + `RandomForestClassifier` avec
  `class_weight=balanced` pour compenser le déséquilibre. Une régression
  logistique est disponible via `train.model: logistic_regression`.
- **evaluate** : PR AUC (métrique principale), ROC AUC, recall, precision, F1,
  accuracy ; matrice de confusion et courbe précision-rappel.

Le modèle a d'abord été versionné avec `dvc add models/model.pkl`, puis retiré
avec `dvc remove models/model.pkl.dvc` pour devenir la sortie de l'étape
`train` : un artefact est suivi soit par `dvc add`, soit comme sortie d'étape,
jamais les deux.

### Démonstration de la reproductibilité

| Action | Étapes rejouées | Étapes ignorées | PR AUC | Durée |
|---|---|---|---|---|
| Premier `dvc repro` | prepare, train, evaluate | aucune | 0,7847 | ~70 s |
| `dvc repro` sans changement | aucune | toutes (« up to date ») | 0,7847 | < 5 s |
| `train.n_estimators` 200 → 400 | train, evaluate | prepare | 0,7813 | ~60 s |
| Retour à 200 | aucune (restaurées du run-cache) | toutes | 0,7847 | 6 s |

`prepare` n'est pas rejouée car ni ses dépendances ni ses paramètres
(`prepare.*`) n'ont changé : DVC compare les hash avec `dvc.lock`. Le retour à
200 arbres est instantané car DVC retrouve ce résultat dans son run-cache.

```bash
dvc params diff     # train.n_estimators  200 -> 400
dvc metrics diff    # pr_auc 0.7847 -> 0.7813 (-0.0034)
```

### Résultats du premier run (n_estimators = 200, max_depth = 10, seuil 0,5)

| PR AUC | ROC AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|
| 0,7847 | 0,9785 | 0,7789 | 0,7789 | 0,7789 | 0,9993 |

Sur 95 fraudes du jeu de test, 74 sont détectées et 21 transactions normales
sont signalées à tort. L'accuracy à 99,93 % confirme qu'elle n'est pas
informative ici.

### Commandes DVC essentielles

- `dvc init` : initialise DVC dans le dépôt Git (`.dvc/`, `.dvcignore`)
- `dvc remote add -d` : ajoute un stockage distant, `-d` le rend par défaut
- `dvc remote list` : liste les remotes configurés
- `dvc add` : versionne un fichier ou dossier et crée le pointeur `.dvc`
- `dvc remove` : retire un fichier `.dvc` ou une étape du suivi DVC
- `dvc push` / `dvc pull` : envoie / récupère les fichiers du remote
- `dvc status` : compare l'espace de travail à `dvc.lock` (`-c` : au remote)
- `dvc repro` : exécute les étapes du pipeline dont une dépendance a changé
- `dvc dag` : affiche le graphe des dépendances
- `dvc metrics show` / `dvc metrics diff` : affiche / compare les métriques
- `dvc params diff` : compare les paramètres entre deux commits

## 8. Tracking des expériences (MLflow)

L'étape `track` du pipeline DVC crée un run MLflow à chaque `dvc repro` qui
modifie le modèle ou les métriques.

| Élément | Configuration |
|---|---|
| Backend | SQLite `mlflow.db` (nécessaire au Model Registry), surchargeable via `MLFLOW_TRACKING_URI` |
| Artefacts | `mlartifacts/` (local, ignoré par Git) |
| Expérience | `credit-card-fraud` |
| Nommage des runs | `rf-n{n_estimators}-d{max_depth}` ou `logreg` |

Chaque run contient :

- **Paramètres** : tout `params.yaml` (`prepare.*`, `train.*`, `evaluate.*`,
  `mlflow.*`) ;
- **Lignage** (paramètres et tags) : `git_commit`, `git_branch`, `git_dirty`,
  `dvc_data_hash` (hash du CSV brut), `dvc_model_hash` ;
- **Métriques** : `pr_auc`, `roc_auc`, `recall`, `precision`, `f1`, `accuracy` ;
- **Artefacts** : matrice de confusion, courbe PR, `metrics.json`,
  `config/params.yaml` ;
- **Dataset** : jeu de test loggé comme entrée (`creditcard-test`, contexte
  `evaluation`) ;
- **Modèle** : format MLflow sklearn, avec signature et exemple d'entrée.

`mlflow_run.json`, versionné dans Git, garde l'identifiant du dernier run : il
relie chaque commit au run MLflow qu'il a produit.

### Lancer l'UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
# puis http://localhost:5000 → mode « Model training » → expérience credit-card-fraud
```

### Protocole d'expérimentation

Pour qu'un run soit relié au code exact qui l'a produit :

```bash
# 1. modifier params.yaml, puis commiter AVANT le run
git commit -am "exp: random forest 400 arbres, profondeur 15"
# 2. exécuter le pipeline (le run MLflow logge ce commit)
dvc repro
# 3. commiter le résultat
git add dvc.lock metrics.json mlflow_run.json && git commit -m "run: ..."
dvc push
```

### Runs comparés

| Run | Modèle | PR AUC | ROC AUC | Recall | Precision | F1 | Décision |
|---|---|---|---|---|---|---|---|
| `rf-n400-d15` | RandomForest, 400 arbres, prof. 15 | **0,8035** | 0,9666 | 0,7368 | 0,9333 | 0,8235 | **retenu** |
| `rf-n200-d10` | RandomForest, 200 arbres, prof. 10 | 0,7847 | 0,9785 | 0,7789 | 0,7789 | 0,7789 | |
| `logreg` | Régression logistique | 0,6719 | 0,9657 | 0,8737 | 0,0564 | 0,1059 | rejeté (< 0,70) |

- `rf-n400-d15` maximise la PR AUC : 70 fraudes détectées sur 95, avec très
  peu de fausses alertes (precision 0,93).
- La régression logistique pondérée détecte plus de fraudes (recall 0,87) mais
  génère environ 17 fausses alertes pour une vraie fraude (precision 0,06),
  ce qui est inexploitable pour une équipe de revue.
- La ROC AUC classe les modèles dans un autre ordre : elle est peu
  discriminante sur des classes aussi déséquilibrées, d'où le choix de la PR AUC.
- Le run `rf-n400-d15` apparaît deux fois : une fois lors de l'expérience,
  une fois sur le commit qui retient cette configuration (`79f85cc`).

## 9. Model Registry

L'étape `register` enregistre le modèle du dernier run dans le registre
MLflow, sous le nom `fraud-detector`.

### Quality gate

Le modèle n'est enregistré que si `pr_auc ≥ mlflow.min_pr_auc` (0,70 dans
`params.yaml`). Le seuil est fixé sous la performance du modèle de référence
(0,78 à 0,80) mais au-dessus d'un modèle inexploitable : la régression
logistique (0,67, precision 0,06) est refusée.

```bash
python src/register.py --run-id 73fde87a4ceb417f952ab7a58533f6a0   # run logreg
# QUALITY GATE KO : pr_auc 0.6719 < seuil 0.7 -> modèle non enregistré
```

### Version enregistrée

| Version | Alias | Run source | PR AUC | Tags de lignage |
|---|---|---|---|---|
| 1 | `@staging` | `rf-n400-d15` (`f7224070…`) | 0,8035 | `git_commit`, `git_branch`, `dvc_data_hash`, `dvc_model_hash`, `model_type`, `pr_auc`, `quality_gate` |

Le lien est complet dans les deux sens :

- **registre → run → code et données** : la version pointe vers son run
  (`source_run_id`) et porte les tags `git_commit` et `dvc_data_hash` ;
- **commit → registre** : `registered_model.json`, versionné dans Git, indique
  la version et l'alias produits par ce commit.

### Charger le modèle par alias

Le service de prédiction (jour 4) ne référence jamais un numéro de version,
seulement l'alias :

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/fraud-detector@staging")
proba = model.predict_proba(X)[:, 1]   # PR AUC rechargée : 0,8035 (identique)
```

### Cycle de vie des alias

- `@staging` : posé automatiquement sur chaque nouvelle version qui passe le
  quality gate (candidat au déploiement).
- `@champion` : version servie en production, promue manuellement au moment du
  déploiement (jour 4).
- **Rollback** : réaffecter l'alias à la version précédente, sans redéployer
  de code :

```python
from mlflow import MlflowClient
MlflowClient().set_registered_model_alias("fraud-detector", "champion", "1")
```

> **Limite** : le tracking et le registre sont locaux (`mlflow.db`,
> `mlartifacts/`, non versionnés). Un clone du dépôt retrouve le code, les
> données (`dvc pull`) et les identifiants de run, mais pas l'historique MLflow.
> Piste : un serveur MLflow partagé (`MLFLOW_TRACKING_URI`), par exemple dans
> le `docker-compose` du jour 4.

## 10. Journal de bord

- Version de Python : 3.12
- Version de DVC : 3.67.1
- Version du client Kaggle : 2.2.5
- Date de téléchargement du dataset : 2026-12-18
- Lignes × colonnes du CSV : 284 807 × 31 (492 fraudes, 0,173 %), 1 081 doublons, aucune valeur manquante
- Remote configuré : `local` → `C:/Users/user/dvc-storage` (par défaut)
- Hash DVC du dataset : `e90efcb83d69faf99fcab8b0255024de` (150 828 752 octets)
- Modèle retenu : sortie de l'étape `train`, hash `8371134dfd697bda6608d50837dac7dc` (rf-n400-d15)
- Version de MLflow : 3.18.1, expérience `credit-card-fraud`, 4 runs actifs
- Run MLflow retenu : `rf-n400-d15` (`f7224070c0bc4644b3365c2db60fa905`)
- Model Registry : `fraud-detector` v1, alias `@staging` (`models:/fraud-detector@staging`)
- Commande unique de reproduction : `dvc repro`
- Métrique principale : PR AUC (average precision)
- Paramètre modifié pour la démonstration : `train.n_estimators` 200 → 400
- Étapes rejouées : train, evaluate ; étape non rejouée : prepare

## 11. Dépannage

- **Accents illisibles dans la console Windows** (`supprim�s`) : la console
  utilise cp1252. Solution : `set PYTHONIOENCODING=utf-8` (ou
  `$env:PYTHONIOENCODING="utf-8"` sous PowerShell).
- **Avertissements `CRLF will be replaced by LF`** : sans effet, liés à Git
  sous Windows.
- **`DVC file 'data/raw/creditcard.csv.dvc' cannot be a dependency`** :
  une étape ne peut pas dépendre d'un fichier `.dvc`. Solution : déclarer le
  fichier de données lui-même (`data/raw/creditcard.csv`), dont le hash est
  identique.
- **`The saved sklearn model references untrusted types ... sklearn.tree._tree.Tree`**
  (MLflow 3.18, sérialisation skops) : MLflow refuse par défaut les types non
  déclarés. Solution : `skops_trusted_types=["sklearn.tree._tree.Tree"]` dans
  `mlflow.sklearn.log_model`, uniquement pour ce type et parce que le modèle
  est produit par notre propre pipeline. Le run échoué a été supprimé de MLflow.
- **L'UI MLflow affiche une page « Send your first trace »** : elle s'ouvre en
  mode GenAI. Basculer sur « Model training » en haut à gauche.
