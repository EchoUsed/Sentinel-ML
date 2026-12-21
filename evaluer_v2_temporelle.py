"""Comparaison en lecture seule. Session 4 reservee pour la calibration."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from train_v1 import DATA, FEATURES


def features(df):
    # Fenetre courante et deux precedentes, sans franchir une limite de session.
    means = df.groupby("run_id")[FEATURES].transform(
        lambda s: s.rolling(3, min_periods=1).mean()).add_suffix("_m3")
    return pd.concat([df[FEATURES], means], axis=1)


def load(*names):
    return pd.concat([pd.read_csv(DATA / name) for name in names],
                     ignore_index=True).sort_values(["run_id", "timestamp"])


def main():
    dev = load("train.csv", "modified.csv")
    reserved = dev.run_id.str.endswith("_4")
    normal = dev.label.eq(0)
    fit = normal & ~reserved
    cal = reserved & normal
    modified = dev.scenario.eq("modified_burst")
    x = features(dev)
    models = []
    for name, cols, rows, reverse in [
        ("V2 actuelle", FEATURES, cal | modified, True),
        ("V2 temporelle", list(x.columns), reserved, False)]:
        model = IsolationForest(n_estimators=200, random_state=42).fit(x.loc[fit, cols])
        scores = -model.score_samples(x.loc[rows, cols])
        y = dev.loc[rows, "label"].to_numpy()
        if fit.sum() != 40 or (y == 0).sum() != 10 or y.sum() != (50 if reverse else 30):
            raise ValueError("Effectifs inattendus")
        def quality(t):
            return (scores[y == 0] < t).mean() + (scores[y == 1] >= t).mean()
        choices = np.unique(scores)
        threshold = max(choices[::-1] if reverse else np.r_[choices, np.inf], key=quality)
        models.append((name, cols, model, threshold))

    # Les seuils sont fixes avant la lecture des jeux de test.
    test = load("test.csv", "modified_test.csv")
    z = features(test)
    for name, cols, model, threshold in models:
        print(name, "| seuil", round(threshold, 6))
        pred = -model.score_samples(z[cols]) >= threshold
        for scenario, part in test.assign(alerte=pred).groupby("scenario"):
            print(f"{scenario:16} {part.alerte.sum()}/{len(part)} alertes")
        print("Rappel initial : %.2f %%" % (100 * pred[test.scenario.isin(["file_burst","network_scan"])].mean()))
        print("Rappel modifie : %.2f %%" % (100 * pred[test.scenario.eq("modified_burst")].mean()))


if __name__ == "__main__":
    main()
