# Sentinel ML — Détection comportementale et première évasion

**Projet 6 · Red vs Blue ML · ENSA Fès · GDNC2 · 2026–2027**  
Développement d’applications sécurisées avec Python

| Membres | Contributions |
|---|---|
| Mhammed Kharchafi | Collecte, simulations locales, constitution des jeux de données et intégration |
| Hiba Sahbani | Détection, calibration, évaluation et tableau de bord |

## Résultat principal

Sur 30 fenêtres normales du test initial, V2 ramène les fausses alertes de **23 à 1**. Cette réduction a un coût. Sur 30 fenêtres suspectes du scénario modifié, V2 détecte **11 anomalies**, contre **29** pour V1. La calibration ne corrige donc pas la faiblesse observée sur ce scénario.

## Reproduire les résultats sous Windows

L’environnement du binôme utilise Python 3.15.3, scikit-learn 1.10.0 et psutil 7.2.2. Les 20 dépendances sont figées dans [requirements.txt](requirements.txt). Ouvrir PowerShell à la racine du dépôt après clonage. Utiliser une nouvelle copie pour préserver les modèles et résultats existants.

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Exécuter dans cet ordre avec les CSV fournis. Les scripts créent les modèles locaux dans `models/`. Les fichiers Joblib sont exclus du dépôt.

```powershell
.\.venv\Scripts\python.exe train_v1.py
.\.venv\Scripts\python.exe demo_v1.py
.\.venv\Scripts\python.exe eval_modified_v1.py
.\.venv\Scripts\python.exe train_v2.py
```

Vérifier les prédictions avant et après rechargement. Les essais de référence donnent 90/90 prédictions identiques pour V1 et 120/120 pour V2. Ces contrôles vérifient la sauvegarde, indépendamment du nombre de prédictions correctes.

### Test d’intégration en direct

```powershell
.\.venv\Scripts\python.exe test_integration.py
```

Ce test écrit `data/integration_normal.csv`. Sauvegarder toute ancienne mesure à conserver. Vérifier que trois fenêtres sont collectées et classées. Le nombre d’alertes dépend des mesures locales. Deux alertes ont été observées sur trois fenêtres normales lors de l’essai de référence. Cet échantillon est trop petit pour estimer le taux de faux positifs.

### Tableau de bord et figures

```powershell
Start-Process ".\Sentinel_ML_Graphiques\sentinel_ml\Sentinel_ML.html"
```

Le tableau de bord fonctionne hors ligne et présente des résultats préchargés. Pour actualiser les figures et le tableau de bord à partir des CSV, exécuter les commandes suivantes dans une copie de travail. Elles peuvent remplacer les visuels existants.

```powershell
.\.venv\Scripts\python.exe inspect_dataset.py
.\.venv\Scripts\python.exe .\Sentinel_ML_Graphiques\sentinel_ml\generer_visuels.py --data .\data
```

Le graphique produit par `graphique_v1_v2.py` reprend des valeurs de référence inscrites dans le script. Pour vérifier les mesures après un changement de données, consulter les sorties des scripts d’évaluation.

## Protocole expérimental

Le collecteur mesure le CPU et les entrées/sorties du processus Python avec psutil. Il compte les nouveaux fichiers dans un répertoire temporaire et les connexions réalisées par le simulateur. Les fenêtres visent une seconde et les débits utilisent la durée mesurée. Les cinq variables prédictives sont `cpu_percent`, `read_bytes_s`, `write_bytes_s`, `created_files_s` et `connections_s`.

Les activités comprennent un comportement normal, une création groupée de fichiers et des connexions répétées à trois services TCP ouverts par le simulateur sur 127.0.0.1. Ce dernier scénario représente une activité réseau intensive en laboratoire. Le collecteur ne surveille pas toutes les connexions de la machine.

| Fichier dans data/ | Fenêtres | Usage |
|---|---:|---|
| train.csv | 150 | 50 fenêtres normales disponibles pour l’apprentissage et la calibration |
| test.csv | 90 | Évaluation initiale sur 30 normales et 60 suspectes |
| modified.csv | 50 | Calibration de V2 sur la variante suspecte |
| modified_test.csv | 30 | Évaluation séparée de la variante |
| demo.csv | 9 | Illustration des prédictions sur les trois scénarios |

Les cinq fichiers totalisent 329 fenêtres. Les sessions sont identifiées par `run_id`. Le label 0 indique une activité normale et 1 une anomalie. Les labels, les identifiants et les noms de scénarios sont exclus des variables prédictives. Le script `generate_dataset.py` remplace le CSV sélectionné. Conserver les jeux fournis pour reproduire les chiffres ci-dessous.

**V1** entraîne Isolation Forest sur les 50 fenêtres normales avec un seuil automatique et une graine de 42.

**V2** entraîne 200 arbres sur 40 fenêtres normales avec la même graine. Les 10 fenêtres normales de la session réservée et les 50 anomalies de calibration servent à choisir le seuil qui maximise l’exactitude équilibrée. Le score utilisé est l’opposé de `score_samples`. V2 signale une anomalie lorsque ce score atteint ou dépasse le seuil sauvegardé. Le seuil de référence vaut environ 0,63883 et l’exactitude équilibrée en calibration atteint 72 %.

## Résultats de référence

| Indicateur | V1 | V2 |
|---|---:|---:|
| Anomalies détectées sur le test initial | 60/60 | 48/60 |
| Fausses alertes sur le test initial | 23/30 | 1/30 |
| Précision sur le test initial | 72,29 % | 97,96 % |
| Rappel sur le test initial | 100 % | 80 % |
| F1 sur le test initial | 83,92 % | 88,07 % |
| Anomalies détectées sur la variante | 29/30 | 11/30 |
| Rappel sur la variante | 96,67 % | 36,67 % |

V1 manque une fenêtre sur la variante, mais déclenche au moins une alerte dans chacune des trois sessions. L’expérience ne démontre donc pas un contournement complet à l’échelle d’une session. Le jeu modifié ne contient aucune fenêtre normale et ne permet pas d’estimer un taux de fausses alertes.

Les expériences restent limitées par la taille des jeux de données, la dépendance des fenêtres d’une même session et le caractère simulé des activités. Les mesures sur CSV sont à distinguer des nouvelles collectes en direct.
