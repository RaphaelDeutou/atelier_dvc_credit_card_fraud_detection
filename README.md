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

## 7. Pipeline DVC

### Commande unique de reproduction

```bash
dvc pull      # récupère données et artefacts depuis le remote
dvc repro     # rejoue uniquement les étapes dont une dépendance a changé
dvc metrics show
```

### Étapes (`dvc.yaml`)

```
data/raw/creditcard.csv.dvc ──> prepare ──> train ──> evaluate
```

| Étape | Script | Dépendances | Paramètres | Sorties |
|---|---|---|---|---|
| prepare | `src/prepare.py` | `creditcard.csv` | `prepare.test_size`, `prepare.random_state` | `data/processed/` (train.csv, test.csv) |
| train | `src/train.py` | `train.csv` | `train.model`, `n_estimators`, `max_depth`, `class_weight`, `random_state` | `models/model.pkl` |
| evaluate | `src/evaluate.py` | `model.pkl`, `test.csv` | `evaluate.threshold` | `metrics.json` (métriques), `reports/*.png` (plots) |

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

### Résultats de référence (n_estimators = 200, seuil 0,5)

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

## 8. Journal de bord

- Version de Python : 3.12
- Version de DVC : 3.67.1
- Version du client Kaggle : 2.2.5
- Date de téléchargement du dataset : 2026-12-18
- Lignes × colonnes du CSV : 284 807 × 31 (492 fraudes, 0,173 %), 1 081 doublons, aucune valeur manquante
- Remote configuré : `local` → `C:/Users/user/dvc-storage` (par défaut)
- Hash DVC du dataset : `e90efcb83d69faf99fcab8b0255024de` (150 828 752 octets)
- Modèle : sortie de l'étape `train`, hash `6734a5b095875a7639578f3113739015` (n_estimators = 200)
- Commande unique de reproduction : `dvc repro`
- Métrique principale : PR AUC (average precision)
- Paramètre modifié pour la démonstration : `train.n_estimators` 200 → 400
- Étapes rejouées : train, evaluate ; étape non rejouée : prepare

## 9. Dépannage

- **Accents illisibles dans la console Windows** (`supprim�s`) : la console
  utilise cp1252. Solution : `set PYTHONIOENCODING=utf-8` (ou
  `$env:PYTHONIOENCODING="utf-8"` sous PowerShell).
- **Avertissements `CRLF will be replaced by LF`** : sans effet, liés à Git
  sous Windows.
