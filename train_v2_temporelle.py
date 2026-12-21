"""Entraînement et vérification de la V2 temporelle sur des sessions complètes."""
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix
from evaluer_v2_temporelle import features, load
from train_v1 import DATA


def train():
    dev = load("train.csv", "modified.csv")
    cal = dev.run_id.str.endswith("_4")
    fit = ~cal & dev.label.eq(0)
    y = dev.loc[cal, "label"].to_numpy()
    if fit.sum() != 40 or len(y) != 40 or (y == 0).sum() != 10 or (y == 1).sum() != 30:
        raise ValueError("Effectifs de développement inattendus")
    x = features(dev)
    model = IsolationForest(n_estimators=200, random_state=42).fit(x.loc[fit])
    scores = -model.score_samples(x.loc[cal])

    def quality(t):
        return ((scores[y == 0] < t).mean() + (scores[y == 1] >= t).mean()) / 2

    # A égalité, garder le plus petit seuil.
    threshold = max(np.r_[np.unique(scores), np.inf], key=quality)
    return dict(model=model, threshold=float(threshold), features=list(x.columns),
                window=3, calibration=float(quality(threshold)))


def predict(bundle, df):
    """Retourne les alertes dans l'ordre d'entrée, avec historique par session."""
    if bundle["window"] != 3 or not df.index.is_unique:
        raise ValueError("Fenêtre ou index incompatible")
    ordered = df.sort_values(["run_id", "timestamp"])
    x = features(ordered)[bundle["features"]].reindex(df.index)
    return (-bundle["model"].score_samples(x) >= bundle["threshold"]).astype(int)


def main():
    bundle = train()
    path = DATA.parent / "models" / "isolation_forest_v2_temporelle.joblib"
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp")
    joblib.dump(bundle, temp)
    restored = joblib.load(temp)
    print(f"V2 temporelle | seuil {restored['threshold']:.6f}")
    total = 0
    for name, n in [("test", 90), ("modified_test", 30), ("validation_normal", 100)]:
        df = load(name + ".csv")
        if len(df) != n:
            raise ValueError(name + " : taille inattendue")
        pred = predict(restored, df)
        np.testing.assert_array_equal(pred, predict(bundle, df))
        total += n
        tn, fp, fn, tp = confusion_matrix(df.label, pred, labels=[0, 1]).ravel()
        print(f"{name} | TN={tn} FP={fp} FN={fn} TP={tp}")
        if tp + fn:
            print(f"Rappel : {tp/(tp+fn):.2%}")
        else:
            sessions = df.assign(alert=pred).groupby("run_id").alert.max()
            print(f"Sessions avec alerte : {sessions.sum()}/{len(sessions)}")
    temp.replace(path)
    print(f"Rechargement : {total}/{total} predictions identiques")
    print("Modele sauvegarde :", path.name)


if __name__ == "__main__":
    main()
