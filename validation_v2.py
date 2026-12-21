"""Validation par session de V2. Aucun fichier de test ou modele sauvegarde n'est ouvert."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from train_v1 import DATA, FEATURES


def evaluate(candidate):
    train = pd.read_csv(DATA / "train.csv")
    modified = pd.read_csv(DATA / "modified.csv")
    df = pd.concat([train, modified], ignore_index=True)
    groups = ["normal", "file_burst", "network_scan", "modified_burst"]
    ids = {}
    for group in groups:
        part = df[df.scenario == group]
        counts = part.groupby("run_id").size()
        if len(counts) != 5 or not counts.eq(10).all() or not part.label.eq(int(group != "normal")).all():
            raise ValueError(f"Verifier les sessions de {group}")
        ids[group] = sorted(counts.index)
    if df.run_id.nunique() != 20 or len(df) != 200:
        raise ValueError("Sessions inattendues")
    df = df.sort_values(["run_id", "timestamp"]).reset_index(drop=True)
    # Moyennes causales : jamais de fenetre future ni de melange entre sessions.
    rolling = df.groupby("run_id")[FEATURES].transform(
        lambda x: x.rolling(3, min_periods=1).mean()).add_suffix("_m3")
    x = pd.concat([df[FEATURES], rolling], axis=1)
    if not candidate:
        x = df[FEATURES]
    print("V2 temporelle" if candidate else "V2 - methode actuelle")
    totals = np.zeros(4, dtype=int)
    print("Session | Seuil  | FP normal | Burst | Reseau | Modifie")
    for i in range(5):
        # Une session de chaque type reste hors apprentissage et calibration.
        held = df.run_id.isin([ids[g][i] for g in groups])
        cal = df.run_id.isin([ids[g][(i+1) % 5] for g in groups])
        fit = ~held & ~cal & df.label.eq(0)
        model = IsolationForest(n_estimators=200, random_state=42).fit(x[fit])
        if not candidate:
            cal = (cal & df.label.eq(0)) | (~held & df.scenario.eq("modified_burst"))
        scores = -model.score_samples(x[cal])
        labels = df.loc[cal, "label"].to_numpy()
        # Equilibrer specificite et rappel. A egalite, choisir le seuil le plus bas.
        def quality(t):
            return ((scores[labels == 0] < t).mean() + (scores[labels == 1] >= t).mean()) / 2
        threshold = max(np.r_[np.unique(scores), np.inf], key=quality)
        if not candidate:
            threshold = max(np.unique(scores)[::-1], key=quality)
        flags = -model.score_samples(x[held]) >= threshold
        counts = np.array([flags[df.loc[held, "scenario"].to_numpy() == g].sum() for g in groups])
        totals += counts
        print(f"{i:7} | {threshold:.4f} | " + " | ".join(f"{v:2}/10" for v in counts))
    print("TOTAL   |        | " + " | ".join(f"{v:2}/50" for v in totals))
    print("Validation interne seulement. Aucun modele ni CSV modifie.")


if __name__ == "__main__":
    evaluate(False)
    evaluate(True)
