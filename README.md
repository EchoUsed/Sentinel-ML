# Sentinel ML — Détection comportementale et première évasion

**Projet 6 · Red vs Blue ML · ENSA Fès · GDNC2 · 2026–2027**  
Développement d’applications sécurisées avec Python

| Membres | Contributions |
|---|---|
| Mhammed Kharchafi | Collecte, simulations locales, constitution des jeux de données et intégration |
| Hiba Sahbani | Détection, calibration, évaluation et tableau de bord |

## Résultat principal

Sur le test initial, la **V2 temporelle** réduit les fausses alertes de 23 à 3 et repère 59 des 60 anomalies. Sur la variante, elle détecte 21 anomalies sur 30, contre 29 pour V1 et 11 pour l’ancienne V2. Cette évolution améliore le rappel de l’ancienne V2 tout en laissant neuf fenêtres suspectes sans alerte.

## Reproduire les résultats sous Windows

Ouvrir PowerShell à la racine d’une copie du dépôt contenant la V2 temporelle. L’exécution a été vérifiée avec Python 3.14.5. Le script crée l’environnement si nécessaire, installe les [dépendances](requirements.txt), analyse les CSV, entraîne les modèles, exécute la démonstration et régénère le tableau de bord et sept figures. Les sorties existantes peuvent être remplacées.

```powershell
.\run_all.bat
```

Après le message `REPRODUCTION COMPLETED SUCCESSFULLY`, ouvrir le tableau de bord hors ligne.

```powershell
Start-Process ".\Sentinel_ML_Graphiques\sentinel_ml\Sentinel_ML.html"
```

Le tableau de bord compare V1 et V2 temporelle. Il affiche un instantané des résultats. Le script historique `graphique_v1_v2.py` contient des valeurs fixes. Utiliser les figures générées par `run_all.bat` pour cette version.

Voir le [guide Blue Team](README_BlueTeam.md) pour les commandes individuelles et les contrôles de sauvegarde.

### Test d’intégration en direct

```powershell
.\.venv\Scripts\python.exe test_integration.py
```

Ce test écrit `data/integration_normal.csv`. Sauvegarder toute ancienne mesure à conserver. Vérifier que trois fenêtres sont collectées et classées. Le nombre d’alertes dépend des mesures locales. Deux alertes ont été observées sur trois fenêtres normales lors de l’essai de référence. Cet échantillon est trop petit pour estimer le taux de faux positifs.

## Protocole expérimental

Le collecteur mesure le CPU et les entrées/sorties du processus Python avec psutil. Il compte les nouveaux fichiers dans un répertoire temporaire et les connexions réalisées par le simulateur. Les fenêtres visent une seconde et les débits utilisent la durée mesurée. Les cinq variables prédictives sont `cpu_percent`, `read_bytes_s`, `write_bytes_s`, `created_files_s` et `connections_s`.

Les activités comprennent un comportement normal, une création groupée de fichiers et des connexions répétées à trois services TCP ouverts par le simulateur sur 127.0.0.1. Ce dernier scénario représente une activité réseau intensive en laboratoire. Le collecteur ne surveille pas toutes les connexions de la machine.

| Fichier dans data/ | Fenêtres | Usage |
|---|---:|---|
| train.csv | 150 | 50 fenêtres normales disponibles pour l’apprentissage et la calibration |
| test.csv | 90 | Évaluation initiale sur 30 normales et 60 suspectes |
| modified.csv | 50 | Variante de développement, dont 10 fenêtres pour calibrer la V2 temporelle |
| modified_test.csv | 30 | Évaluation séparée de la variante |
| demo.csv | 9 | Illustration des prédictions sur les trois scénarios |
| validation_normal.csv | 100 | Nouvelle collecte normale, 10 sessions de 10 fenêtres |

Les six fichiers totalisent 429 fenêtres. Les sessions sont identifiées par `run_id`. Le label 0 indique une activité normale et 1 une anomalie. Les labels, les identifiants et les noms de scénarios sont exclus des variables prédictives. Le script `generate_dataset.py` remplace le CSV sélectionné. Conserver les jeux fournis pour reproduire les chiffres ci-dessous.

**V1** entraîne Isolation Forest sur les 50 fenêtres normales avec un seuil automatique et une graine de 42.

**V2 temporelle** entraîne 200 arbres sur 40 fenêtres normales. Elle ajoute aux cinq mesures leur moyenne mobile sur trois fenêtres au maximum, dans chaque session. Le seuil de 0,605141 est choisi sur 10 fenêtres normales et 30 suspectes réservées à la calibration.

## Résultats de référence

| Indicateur | V1 | Ancienne V2 | V2 temporelle |
|---|---:|---:|---:|
| Anomalies détectées sur le test initial | 60/60 | 48/60 | 59/60 |
| Fausses alertes sur le test initial | 23/30 | 1/30 | 3/30 |
| Précision sur le test initial | 72,29 % | 97,96 % | 95,16 % |
| Rappel sur le test initial | 100 % | 80 % | 98,33 % |
| F1 sur le test initial | 83,92 % | 88,07 % | 96,72 % |
| Anomalies détectées sur la variante | 29/30 | 11/30 | 21/30 |
| Rappel sur la variante | 96,67 % | 36,67 % | 70 % |
| Fausses alertes sur la nouvelle collecte | 75/100 | 5/100 | 11/100 |
| Sessions normales avec alerte | 10/10 | 4/10 | 5/10 |

V1 manque une fenêtre sur la variante, mais déclenche au moins une alerte dans chacune des trois sessions. L’expérience ne démontre donc pas un contournement complet à l’échelle d’une session. Le jeu modifié ne contient aucune fenêtre normale et ne permet pas d’estimer un taux de fausses alertes.

Les expériences restent limitées par la taille des jeux de données, la dépendance des fenêtres d’une même session et le caractère simulé des activités. Les mesures sur CSV sont à distinguer des nouvelles collectes en direct.


Les deux jeux de test ont servi à comparer plusieurs versions pendant le développement. La nouvelle collecte indépendante évalue uniquement les faux positifs. Il faudrait de nouvelles sessions suspectes pour confirmer le rappel.

## Comparaison avec une règle simple

Afin d'évaluer l'intérêt de l'apprentissage automatique,
une méthode de référence fondée sur deux seuils a été ajoutée.

| Indicateur | V1 | V2 temporelle | Règle simple |
|---|---:|---:|---:|
| Anomalies initiales détectées | 60/60 | 59/60 | 60/60 |
| Fausses alertes initiales | 23/30 | 3/30 | 0/30 |
| Anomalies modifiées détectées | 29/30 | 21/30 | 21/30 |
| Fausses alertes indépendantes | 75/100 | 11/100 | 0/100 |

Sur les données du laboratoire, la règle simple obtient
des performances compétitives. Ces résultats soulignent
la nécessité d'une évaluation sur des activités plus
diversifiées pour établir la valeur ajoutée du Machine Learning.

Le script comparer_regle.py est intégré à la neuvième étape
de run_all.bat.