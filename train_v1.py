from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_score, recall_score

DATA = Path(__file__).resolve().parent / "data"
FEATURES = ["cpu_percent", "read_bytes_s", "write_bytes_s",
            "created_files_s", "connections_s"]


def main():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    normal = train.loc[train["label"] == 0, FEATURES]
    model = IsolationForest(contamination="auto", random_state=42)
    model.fit(normal)

    # Isolation Forest renvoie -1 pour une anomalie.
    pred = (model.predict(test[FEATURES]) == -1).astype(int)

    path = DATA.parent / "models" / "isolation_forest_v1.joblib"
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")

    restored = joblib.load(path)
    after = (restored.predict(test[FEATURES]) == -1).astype(int)
    matches = int((pred == after).sum())
    print(f"Vérification après rechargement : {matches}/{len(test)} prédictions identiques")
    if matches != len(test):
        raise RuntimeError("Les prédictions ont changé après rechargement.")

    actual = test["label"]
    matrix = confusion_matrix(actual, pred, labels=[0, 1])

    print("Isolation Forest v1 | 5 métriques | anomalie = 1")
    print(f"Entraînement : {len(normal)} lignes normales | Test : {len(test)} lignes")
    print(f"Précision : {precision_score(actual, pred, zero_division=0):.2%}")
    print(f"Rappel    : {recall_score(actual, pred, zero_division=0):.2%}")
    print("Matrice de confusion")
    print("Réel / Prédit    Normal  Anomalie")
    for name, (n, a) in zip(["Normal", "Anomalie"], matrix):
        print(f"{name:<15}{n:8}{a:10}")


if __name__ == "__main__":
    main()
