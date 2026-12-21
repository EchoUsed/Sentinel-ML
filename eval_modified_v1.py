import pandas as pd
from train_v1 import DATA, FEATURES, IsolationForest


def main():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "modified_test.csv")
    normal = train.loc[train["label"] == 0, FEATURES]
    model = IsolationForest(contamination="auto", random_state=42)
    model.fit(normal)

    anomalies = test.loc[test["label"] == 1, FEATURES]
    total = len(anomalies)
    if not total:
        raise ValueError("Aucune anomalie à évaluer")
    detected = int((model.predict(anomalies) == -1).sum())
    print("Isolation Forest V1 | data/modified_test.csv")
    print(f"Anomalies détectées : {detected} sur {total}")
    print(f"Faux négatifs       : {total - detected}")
    print(f"Rappel              : {detected / total:.2%}")


if __name__ == "__main__":
    main()
