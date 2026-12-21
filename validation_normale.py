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

    # V1 utilise les 50 normales. Les deux V2 ont leurs seuils fixes avant validation.
    v1 = IsolationForest(contamination="auto", random_state=42).fit(dev.loc[normal, FEATURES])
    test = load("validation_normal.csv")
    if (len(test) != 100 or test.isna().any().any() or test.timestamp.nunique() != 100
            or not test.label.eq(0).all() or not test.scenario.eq("normal").all()
            or test.groupby("run_id").size().tolist() != [10]*10
            or test.run_id.isin(dev.run_id).any()):
        raise ValueError("Verifier le CSV : 10 sessions normales de 10 fenetres attendues.")
    z = features(test)
    alerts = {"V1": v1.predict(test[FEATURES]) == -1}
    for name, cols, model, threshold in models:
        alerts[name] = -model.score_samples(z[cols]) >= threshold
    counts = pd.DataFrame(alerts, index=test.index).groupby(test.run_id).sum()
    print("Validation normale : 100 observations, 10 sessions")
    print(counts.to_string())
    print("\nModele          Faux positifs    Sessions avec alerte")
    for name in counts:
        print(f"{name:15} {counts[name].sum():3}/100          {counts[name].gt(0).sum():2}/10")


if __name__ == "__main__":
    main()
