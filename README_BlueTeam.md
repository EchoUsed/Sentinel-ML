# Sentinel ML — Guide Blue Team

## Reproduire la détection

Depuis PowerShell à la racine du dépôt, lancer `.\run_all.bat` pour l’exécution complète. Pour reprendre uniquement la partie détection dans l’environnement déjà installé, exécuter les commandes suivantes.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe train_v1.py
.\.venv\Scripts\python.exe demo_v1.py
.\.venv\Scripts\python.exe eval_modified_v1.py
.\.venv\Scripts\python.exe train_v2_temporelle.py
.\.venv\Scripts\python.exe .\Sentinel_ML_Graphiques\sentinel_ml\generer_visuels.py --data .\data
Start-Process ".\Sentinel_ML_Graphiques\sentinel_ml\Sentinel_ML.html"
```

Le générateur charge les modèles locaux `models/isolation_forest_v1.joblib` et `models/isolation_forest_v2_temporelle.joblib`. Après un changement de données, relancer les entraînements avant de générer les visuels. Charger uniquement des fichiers Joblib de confiance.

## Vérifier les prédictions

Le rechargement conserve les 90 prédictions de V1 et les 220 prédictions de V2 temporelle. Cette vérification porte sur la sauvegarde. La qualité des classifications se lit dans les matrices suivantes.

| Jeu | Modèle | Vrais négatifs | Faux positifs | Faux négatifs | Vrais positifs |
|---|---|---:|---:|---:|---:|
| Test initial | V1 | 7 | 23 | 0 | 60 |
| Test initial | V2 temporelle | 27 | 3 | 1 | 59 |
| Variante | V1 | 0 | 0 | 1 | 29 |
| Variante | V2 temporelle | 0 | 0 | 9 | 21 |
| Validation normale | V1 | 25 | 75 | 0 | 0 |
| Validation normale | V2 temporelle | 89 | 11 | 0 | 0 |

Sur le test initial, les 62 alertes de V2 temporelle comprennent 59 anomalies confirmées et 3 fausses alertes. La précision vaut 59/62 et le rappel 59/60. Sur la validation normale, les 11 fausses alertes se répartissent sur 5 sessions. Une seule alerte suffit pour compter une session.

## Comprendre la calibration

V1 apprend sur les 50 fenêtres normales de train.csv. La V2 temporelle trie les observations par session et par horodatage. Pour chaque mesure, elle calcule la moyenne de la fenêtre courante et des deux précédentes disponibles. Au début de chaque session, elle repart de zéro historique et utilise les seules observations disponibles.

Les sessions dont l’identifiant finit par `_4` dans train.csv et modified.csv sont réservées à la calibration. L’apprentissage de la forêt utilise les 40 autres fenêtres normales. Les exemples modifiés interviennent dans le choix du seuil. La forêt est ajustée uniquement sur les observations normales.

Le seuil maximise la moyenne du rappel des anomalies et du taux de vrais négatifs sur les 40 fenêtres de calibration. En cas d’égalité, le plus petit seuil est retenu. Une alerte est déclenchée si `-score_samples` atteint ou dépasse le seuil enregistré.

## Comparaisons complémentaires

```powershell
.\.venv\Scripts\python.exe validation_v2.py
.\.venv\Scripts\python.exe evaluer_v2_temporelle.py
.\.venv\Scripts\python.exe validation_normale.py
```

Le premier script effectue une validation interne par session. Les deux suivants comparent les variantes sur les jeux réservés. Dans les sorties historiques, « V2 actuelle » désigne l’ancienne V2 de `train_v2.py`, au seuil proche de 0,63883.

La V2 temporelle détecte 10 fenêtres supplémentaires sur la variante par rapport à l’ancienne V2, avec 6 fausses alertes supplémentaires sur la collecte normale. Les variables, les données de calibration et la règle de départage ont changé ensemble. Ces résultats ne permettent donc pas d’isoler l’effet de la moyenne mobile.

Par rapport à V1, la V2 temporelle réduit les fausses alertes mais manque huit fenêtres suspectes de plus sur la variante. Les [résultats complets](README.md#résultats-de-référence) documentent ce compromis.

## Comparaison avec une méthode de référence

Une règle simple a été ajoutée afin d’évaluer la valeur
ajoutée du modèle Isolation Forest sur les données du laboratoire.

Le script comparer_regle.py utilise les valeurs maximales
observées sur les 50 fenêtres normales d’entraînement :

- Fichiers créés par seconde : 2,9994
- Connexions par seconde : 0,9999

Une observation est signalée lorsqu’au moins une des deux
mesures dépasse strictement son seuil de référence.

### Résultats expérimentaux

| Indicateur | Règle simple |
|---|---:|
| Anomalies initiales détectées | 60/60 |
| Fausses alertes initiales | 0/30 |
| Anomalies modifiées détectées | 21/30 |
| Fausses alertes indépendantes | 0/100 |

La règle simple obtient de meilleurs résultats sur le test
initial et le même rappel que la V2 temporelle sur le scénario
modifié. La généralisation de ces résultats nécessite des
données plus diversifiées et de nouvelles sessions de test.

Cette évaluation est intégrée à la neuvième étape de
run_all.bat.