# Red vs Blue ML — Partie Blue Team

Ce guide permet de relancer la détection, la comparaison V1/V2 et le test d’intégration sous Windows, depuis le dossier `RedBlueML` dans VS Code.

## 1. Vérifier l’environnement

Ouvrir **Terminal → New Terminal** dans VS Code. L’invite PowerShell doit se trouver dans le dossier `RedBlueML`. Si le dossier `.venv` existe déjà, passer la commande de création.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install pandas scikit-learn joblib matplotlib psutil
```

Réentraîner V1 avec ce même environnement avant de recharger le modèle sauvegardé.

## 2. Vérifier les fichiers

| Fichier | Rôle |
|---|---|
| `data/train.csv` | 150 observations, dont les 50 normales utilisées pour entraîner V1 |
| `data/test.csv` | 90 observations pour le test initial, dont 60 anomalies et 30 normales |
| `data/modified.csv` | 50 observations suspectes utilisées pour calibrer V2 |
| `data/modified_test.csv` | 30 observations suspectes réservées au test de la variante |
| `data/demo.csv` | 9 observations pour la démonstration |
| `behavior_collector.py`, `scenarios.py` | Collecteur et scénarios fournis par Mhammed |

## 3. Relancer les scripts

Dans le terminal, exécuter les commandes une par une.

| Commande PowerShell | Résultat attendu |
|---|---|
| ` .\.venv\Scripts\python.exe train_v1.py ` | Entraînement et évaluation de V1. Sauvegarde du modèle dans `models/isolation_forest_v1.joblib`. |
| ` .\.venv\Scripts\python.exe eval_modified_v1.py ` | Évaluation de V1 sur `modified_test.csv`. |
| ` .\.venv\Scripts\python.exe train_v2.py ` | Entraînement et calibration de V2, puis comparaison sur les mêmes jeux de test que V1. |
| ` .\.venv\Scripts\python.exe test_integration.py ` | Trois lignes collectées en direct et trois lignes classées par V1. Le nombre d’alertes peut varier. |
| ` .\.venv\Scripts\python.exe demo_v1.py ` | Tableau des labels réels et des prédictions sur les neuf exemples. |
| ` .\.venv\Scripts\python.exe graphique_v1_v2.py ` | Génère `comparaison_v1_v2.png` à partir des résultats de référence consignés dans le script. |

Le test d’intégration utilise `data/integration_normal.csv`. Conserver les cinq CSV expérimentaux. Éviter de relancer `generate_dataset.py` sur le dossier de rendu, car il remplace le fichier du jeu sélectionné.

## 4. Résultats observés sur les CSV du projet

| Mesure | V1 | V2 |
|---|---:|---:|
| Anomalies détectées sur le test initial | 60/60 | 48/60 |
| Fausses alertes sur le test initial | 23/30 | 1/30 |
| Anomalies détectées sur le scénario modifié | 29/30 | 11/30 |
| Rappel sur le scénario modifié | 96,67 % | 36,67 % |

Sur le test initial, la précision de V1 est de **72,29 %** et son rappel de **100 %**. Le modèle sauvegardé a reproduit **90 prédictions sur 90** après rechargement. Le premier essai d’intégration sur le PC de Hiba a donné **3 lignes classées** et **2 fausses alertes**.

La correction V2 réduit les fausses alertes sur le test initial. Le rappel diminue sur le scénario modifié et cette correction n’améliore donc pas sa détection.

## 5. Présentation et rapport

Pour la démo en direct, lancer `demo_v1.py`, puis `train_v2.py`. Montrer d’abord la différence entre label réel et prédiction aux lignes 2 et 3 de la démo. Commenter ensuite la baisse des fausses alertes et la baisse du rappel du scénario modifié.

Pour la partie Blue Team du rapport, utiliser `matrice_confusion_v1.png` et `comparaison_v1_v2.png`. La capture `14_integration_collecteur_v1.png` peut illustrer le test d’intégration.
