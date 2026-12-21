import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from train_v1 import DATA, FEATURES


def calibrate(model, normal, anomalies):
    scores = -model.score_samples(pd.concat([normal, anomalies], ignore_index=True))
    n, p = len(normal), len(anomalies)

    def rank(threshold):
        tn = int(np.count_nonzero(scores[:n] < threshold))
        tp = int(np.count_nonzero(scores[n:] >= threshold))
        # Balanced accuracy multipliée par 2*n*p pour comparer sans arrondi.
        return tn * p + tp * n, threshold

    best, threshold = max(rank(t) for t in np.unique(scores))
    return threshold, best / (2 * n * p)


def main():
    train = pd.read_csv(DATA / "train.csv")
    normal = train.loc[train.label == 0]
    reserved = normal.run_id == "train_normal_4"
    fit = normal.loc[~reserved, FEATURES]
    calibration = normal.loc[reserved, FEATURES]
    modified = pd.read_csv(DATA / "modified.csv")
    anomalies = modified.loc[modified.label == 1, FEATURES]
    if (len(fit), len(calibration), len(anomalies)) != (40, 10, 50):
        raise ValueError("Effectifs inattendus pour l'entraînement ou la calibration")

    v2 = IsolationForest(n_estimators=200, random_state=42).fit(fit)
    threshold, accuracy = calibrate(v2, calibration, anomalies)

    # Reproduction de train_v1.py avec ses 50 normales et son seuil automatique.
    v1 = IsolationForest(contamination="auto", random_state=42).fit(normal[FEATURES])
    test = pd.read_csv(DATA / "test.csv")
    extra = pd.read_csv(DATA / "modified_test.csv")
    # Sauvegarder le seuil avec le modèle : predict() seul utilise le seuil automatique.
    path = DATA.parent / "models" / "isolation_forest_v2.joblib"
    path.parent.mkdir(exist_ok=True)
    joblib.dump({"model": v2, "threshold": float(threshold), "features": list(FEATURES)}, path)
    restored = joblib.load(path)
    verification = pd.concat([test, extra], ignore_index=True)
    before = -v2.score_samples(verification[FEATURES]) >= threshold
    after = -restored["model"].score_samples(verification[restored["features"]]) >= restored["threshold"]
    if not np.array_equal(before, after):
        raise RuntimeError("Prédictions V2 différentes après rechargement.")
    print(f"Modèle V2 et seuil sauvegardés : {path}")
    print(f"V2 rechargée : {len(after)}/{len(after)} prédictions identiques")

    positive = test.label.to_numpy() == 1
    negative = test.label.to_numpy() == 0
    target = extra.label.to_numpy() == 1

    print(f"V2 | Seuil = {threshold!s} | Balanced accuracy (calibration) = {accuracy:.2%}")
    rows = []
    for name, predict in [
        ("V1", lambda x: v1.predict(x) == -1),
        ("V2", lambda x: -v2.score_samples(x) >= threshold),
    ]:
        flags = predict(test[FEATURES])
        hits = predict(extra[FEATURES])
        tp = (flags & positive).sum()
        fp = (flags & negative).sum()
        detected = (hits & target).sum()
        missed = target.sum() - detected
        rows.append([name, f"{tp}/{positive.sum()}", f"{fp}/{negative.sum()}",
                     f"{detected}/{target.sum()}", missed, f"{detected / target.sum():.2%}"])

    columns = pd.MultiIndex.from_tuples([
        ("", "Modèle"), ("test.csv", "Détectées"), ("test.csv", "Fausses alertes"),
        ("modified_test.csv", "Détectées"), ("modified_test.csv", "Faux négatifs"),
        ("modified_test.csv", "Rappel"),
    ])
    print(pd.DataFrame(rows, columns=columns).to_string(index=False))


if __name__ == "__main__":
    main()
