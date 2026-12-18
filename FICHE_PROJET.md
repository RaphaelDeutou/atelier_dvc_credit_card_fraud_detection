# Fiche projet : Credit Card Fraud Detection

## 1. Objectif métier

Détecter en temps réel les transactions frauduleuses par carte bancaire afin de
les bloquer ou de les envoyer en revue manuelle, en limitant les fausses
alertes qui dégradent l'expérience client et saturent l'équipe de revue.

## 2. Jeu de données

- Source : Kaggle : [mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
  (transactions de porteurs européens, septembre 2013, deux jours)
- Volume : 284 807 lignes, 31 colonnes (150 Mo)
- Cible : `Class` (1 = fraude, 0 = normale), classification binaire
- Particularités :
  - très fort déséquilibre : 492 fraudes (0,173 %) ;
  - features `V1`…`V28` anonymisées par PCA, plus `Time` et `Amount` ;
  - aucune valeur manquante ;
  - 1 081 doublons exacts, supprimés dans `prepare` pour éviter une fuite
    entre train et test ;
  - aucune feature à exclure (pas d'identifiant).
- Versionné avec DVC : oui, `data/raw/creditcard.csv.dvc`,
  hash `e90efcb83d69faf99fcab8b0255024de`

## 3. Métrique cible

- Métrique principale : **PR AUC** (average precision)
- Seuil d'acceptation : PR AUC ≥ 0,70 (quality gate avant enregistrement dans
  le Model Registry)
- Métriques suivies en complément : recall, precision, F1, ROC AUC
- Justification : avec 0,17 % de positifs, l'accuracy vaut 99,8 % pour un
  modèle qui ne détecte rien, et la ROC AUC reste élevée (> 0,96) même pour un
  modèle qui génère 17 fausses alertes par fraude. La PR AUC mesure
  directement le compromis entre fraudes détectées (recall) et fiabilité des
  alertes (precision), qui est le compromis métier.
- Résultat actuel : `fraud-detector` v1 (RandomForest, 400 arbres,
  profondeur 15) : PR AUC 0,8035, recall 0,74, precision 0,93

## 4. Stratégie de déploiement envisagée

- Stratégie : **shadow**, puis **canary**
  1. Shadow : le nouveau modèle (`@staging`) score toutes les transactions en
     parallèle du modèle en production (`@champion`), sans effet sur les
     décisions. On compare taux d'alerte, distributions de scores et latence.
  2. Canary : si le shadow est concluant, le nouveau modèle décide pour une
     petite part du trafic (5 %, puis 25 %, puis 100 %).
- Justification :
  - risque métier élevé : une régression laisse passer des fraudes (perte
    financière) ou bloque des clients légitimes ;
  - ground truth différée : une fraude n'est confirmée qu'après contestation
    du porteur (jours à semaines), donc la performance réelle d'un nouveau
    modèle ne peut pas être mesurée immédiatement. Le shadow permet de
    l'observer sans risque pendant ce délai ;
  - coût : le shadow double le coût d'inférence, acceptable pour un modèle
    léger (RandomForest, quelques millisecondes par prédiction).
- Rollback prévu : le service charge le modèle via l'alias
  `models:/fraud-detector@champion`. Revenir en arrière consiste à réaffecter
  l'alias à la version précédente
  (`set_registered_model_alias("fraud-detector", "champion", "<version>")`)
  puis à recharger le service, sans reconstruire l'image ni redéployer de code.

## 5. Répartition dans le groupe

| Brique | Responsable | Point de contact |
|---|---|---|
| Données et DVC | _Klein Tene_ | _Klein Tene_ |
| MLflow (tracking, registre) | _Raphael Deutou_ | _Raphael Deutou_ |
| Déploiement (FastAPI, Docker) | _pas encore fait_ | _pas encore fait_ |
| Monitoring et alertes | _pas encore fait_ | _pas encore fait_ |

## 6. Risques identifiés

| Risque | Impact | Mitigation |
|---|---|---|
| Dérive des données : les fraudeurs adaptent leurs comportements, les distributions de `V1`…`V28` et `Amount` évoluent | Baisse silencieuse du recall | Scores de drift KS et PSI par feature exposés sur `/metrics`, alerte Prometheus, réentraînement via `dvc repro` |
| Ground truth différée : la performance réelle n'est connue qu'après plusieurs semaines | Une régression peut passer inaperçue | Déploiement shadow, suivi du taux d'alerte et de la distribution des scores comme indicateurs avancés |
| Très peu de fraudes (95 dans le jeu de test) : métriques instables | Choix de modèle ou de seuil peu fiable | Split stratifié, seed fixée, PR AUC plutôt que l'accuracy ; piste : validation croisée stratifiée |
| Features anonymisées (PCA) | Explicabilité limitée auprès des équipes métier | Documenter la limite ; suivre l'importance des features entre versions |
