import pandas as pd
from sklearn.ensemble import IsolationForest

from train_v1 import DATA, FEATURES


def main():
    train = pd.read_csv(DATA / "train.csv")
    normal = train.loc[train["label"] == 0, FEATURES]
    model = IsolationForest(contamination="auto", random_state=42)
    model.fit(normal)

    demo = pd.read_csv(DATA / "demo.csv")
    predictions = (model.predict(demo[FEATURES]) == -1).astype(int)
    table = pd.DataFrame({
        "Ligne": range(1, len(demo) + 1),
        "Scénario": demo["scenario"],
        "Label réel": demo["label"],
        "Prédiction": predictions,
    })
    print("Isolation Forest V1 | data/demo.csv | 0 = normal, 1 = anomalie")
    print(table.to_string(index=False, col_space=7))


if __name__ == "__main__":
    main()
