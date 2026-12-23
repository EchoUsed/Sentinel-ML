"""Placer à la racine de Sentinel-ML. Lecture seule des CSV existants."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
COLS = ["created_files_s", "connections_s"]


def read(name):
    df = pd.read_csv(DATA / (name + ".csv"))
    if df[COLS].isna().any().any() or not df.label.isin([0, 1]).all():
        raise ValueError(f"Données manquantes ou invalides dans {name}")
    return df


def main():
    train = read("train")
    normal = train.loc[train.label.eq(0), COLS]
    if normal.empty:
        raise ValueError("Aucune fenêtre normale")
    bounds = normal.max()
    print("Maxima observés sur", len(normal), "fenêtres normales", bounds.to_dict())
    for name in ("test", "modified_test", "validation_normal"):
        df = read(name)
        alert = df[COLS].gt(bounds, axis="columns").any(axis=1)
        y = df.label.eq(1)
        print(name, "VN FP FN VP", (~alert & ~y).sum(), (alert & ~y).sum(),
              (~alert & y).sum(), (alert & y).sum())
        print("Médianes fichiers/s", df.groupby("scenario").created_files_s.median().to_dict())
        print("Alertes par session", alert.groupby(df.run_id).sum().to_dict())


if __name__ == "__main__":
    main()
