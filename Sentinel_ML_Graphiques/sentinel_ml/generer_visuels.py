from argparse import ArgumentParser
from pathlib import Path
import base64
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

FEATURES = ["cpu_percent", "read_bytes_s", "write_bytes_s", "created_files_s", "connections_s"]
NAMES = ["CPU (%)", "Lectures (octets/s)", "Écritures (octets/s)", "Fichiers créés/s", "Connexions/s"]
SCENARIOS = {"normal": "Activité normale", "file_burst": "Rafale de fichiers",
             "network_scan": "Connexions locales simulées", "modified_burst": "Rafale modifiée"}
BLUE, ORANGE, TEAL, INK = "#315E90", "#AD5628", "#207A73", "#182944"


def load_data(folder):
    files = ["train", "test", "modified", "modified_test", "demo"]
    sets = {name: pd.read_csv(folder / f"{name}.csv") for name in files}
    for name, df in sets.items():
        cols = FEATURES + ["label", "scenario", "run_id"]
        if not set(cols).issubset(df) or df[cols].isna().any().any():
            raise ValueError(f"{name}.csv : colonnes manquantes ou incomplètes")
        if not np.isfinite(df[FEATURES].to_numpy()).all():
            raise ValueError(f"{name}.csv : mesures invalides")
        if not df["label"].isin([0, 1]).all() or not df["scenario"].isin(SCENARIOS).all():
            raise ValueError(f"{name}.csv : labels ou scénarios invalides")
    combined = pd.concat(df.assign(source=name) for name, df in sets.items())
    if (combined.groupby("run_id")["source"].nunique() > 1).any():
        raise ValueError("Une session apparaît dans plusieurs jeux de données")
    return sets


def fit_models(sets):
    normal = sets["train"].loc[sets["train"]["label"].eq(0)]
    held_out = normal["run_id"].eq("train_normal_4")
    if held_out.sum() != 10 or (~held_out).sum() != 40:
        raise ValueError("La partition des sessions ne correspond pas au protocole V2")
    v1 = IsolationForest(n_estimators=200, random_state=42).fit(normal[FEATURES])
    v2 = IsolationForest(n_estimators=200, random_state=42).fit(normal.loc[~held_out, FEATURES])
    calibration = pd.concat([normal.loc[held_out], sets["modified"]])
    scores = -v2.score_samples(calibration[FEATURES])
    threshold = float(max(np.unique(scores), key=lambda t: (
        balanced_accuracy_score(calibration["label"], scores >= t), t
    )))
    return v1, v2, threshold


def collect_results(sets, v1, v2, threshold):
    result = {}
    for name in ("test", "modified_test", "demo"):
        df = sets[name]
        actual = df["label"].to_numpy()
        predictions = {
            "V1": (v1.predict(df[FEATURES]) == -1).astype(int),
            "V2": (-v2.score_samples(df[FEATURES]) >= threshold).astype(int),
        }
        result[name] = {}
        for version, prediction in predictions.items():
            tn, fp, fn, tp = map(int, confusion_matrix(actual, prediction, labels=[0, 1]).ravel())
            def ratio(a, b):
                return a / b if b else None
            result[name][version] = {
                "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                "accuracy": ratio(tn + tp, len(df)), "precision": ratio(tp, tp + fp),
                "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
                "rows": [[i, SCENARIOS[s], int(y), int(p)]
                         for i, (s, y, p) in enumerate(zip(df["scenario"], actual, prediction), 1)]
            }
    return result


def save(fig, output, name, title, subtitle):
    fig.suptitle(title, x=.04, y=.975, ha="left", color=INK, fontsize=22, fontweight="bold")
    fig.text(.04, .867, subtitle, color="#465773", fontsize=10)
    path = output / name
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


def grid(ax):
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def grouped_counts(sets, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), layout=None)
    fig.subplots_adjust(left=.08, right=.97, bottom=.16, top=.76, wspace=.32)
    for ax, group, names, title in [
        (axes[0], "label", [0, 1], "Classes"),
        (axes[1], "scenario", list(SCENARIOS)[:3], "Scénarios initiaux")
    ]:
        x = np.arange(len(names))
        for shift, (key, color) in zip([-.18, .18], [("train", BLUE), ("test", ORANGE)]):
            values = sets[key][group].value_counts().reindex(names, fill_value=0)
            bars = ax.bar(x + shift, values, .33, label=key, color=color)
            ax.bar_label(bars, padding=3, fontsize=10)
        labels = ["Normal", "Suspect"] if group == "label" else ["Normal", "Fichiers", "Connexions"]
        ax.set(xticks=x, xticklabels=labels, ylabel="Observations", title=title)
        ax.set_ylim(0, 124 if group == "label" else 62)
        ax.legend(frameon=False)
        grid(ax)
    save(fig, output, "01_distribution.png", "Distribution des classes et des scénarios",
         "train.csv (150 lignes) et test.csv (90 lignes)")


def correlation(sets, output):
    fig, ax = plt.subplots(figsize=(10, 7.5))
    fig.subplots_adjust(left=.25, right=.88, bottom=.25, top=.79)
    df = sets["train"][FEATURES].corr()
    heat = ax.imshow(df, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(5), NAMES, rotation=37, ha="right")
    ax.set_yticks(range(5), NAMES)
    for i, row in enumerate(df.to_numpy()):
        for j, val in enumerate(row):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color="white" if abs(val) > .65 else INK, fontsize=12)
    fig.colorbar(heat, ax=ax, fraction=.05, pad=.05)
    save(fig, output, "02_correlation.png", "Corrélation entre les métriques",
         "Pearson · observations de train.csv")


def boxplots(sets, output):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8))
    fig.subplots_adjust(left=.067, right=.98, top=.81, bottom=.135, hspace=.64, wspace=.37)
    df = sets["train"]
    keys = list(SCENARIOS)[:3]
    for ax, key, name in zip(axes.flat, FEATURES, NAMES):
        boxes = ax.boxplot([df.loc[df["scenario"].eq(k), key] for k in keys],
                           patch_artist=True, medianprops={"color": "#132239", "linewidth": 1.6},
                           flierprops={"markersize": 3})
        for box, color in zip(boxes["boxes"], [TEAL, ORANGE, BLUE]):
            box.set_facecolor(color)
            box.set_alpha(.58)
        ax.set_xticks([1, 2, 3], ["Normal", "Fichiers", "Connexions"], fontsize=9)
        ax.set_title(name, fontsize=11, fontweight="bold")
        grid(ax)
    axes.flat[-1].axis("off")
    save(fig, output, "03_comportements.png", "Comportements par scénario",
         "Cinq métriques de train.csv · les boîtes représentent les 50 % centraux des mesures")


def projection(sets, output):
    train = sets["train"][FEATURES]
    df = sets["test"]
    scaler = StandardScaler().fit(train)
    pca = PCA(n_components=2, random_state=42).fit(scaler.transform(train))
    coordinates = pca.transform(scaler.transform(df[FEATURES]))
    fig, ax = plt.subplots(figsize=(10, 6.2))
    fig.subplots_adjust(left=.10, right=.96, top=.80, bottom=.16)
    for key, marker, color in zip(list(SCENARIOS)[:3], ["o", "^", "s"], [TEAL, ORANGE, BLUE]):
        mask = df["scenario"].eq(key).to_numpy()
        ax.scatter(*coordinates[mask].T, label=SCENARIOS[key], marker=marker, color=color,
                   alpha=.72, s=50, edgecolors="white", linewidths=.45)
    ax.set_xlabel(f"Composante 1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"Composante 2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.legend(frameon=False)
    grid(ax)
    save(fig, output, "04_projection_pca.png", "Projection des observations du test initial",
         "PCA ajustée sur train.csv · couleurs selon le scénario réel · représentation en 2D")


def matrices(results, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4))
    fig.subplots_adjust(left=.12, right=.96, bottom=.20, top=.73, wspace=.35)
    for ax, version in zip(axes, ["V1", "V2"]):
        m = results["test"][version]
        matrix = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
        ax.imshow(matrix, vmin=0, vmax=60, cmap="Blues")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Anomalie"],
               yticklabels=["Normal", "Anomalie"], xlabel="Prédiction", ylabel="Classe réelle",
               title=version)
        for (i, j), val in np.ndenumerate(matrix):
            ax.text(j, i, str(val), ha="center", va="center", weight="bold",
                    fontsize=22, color="#fff" if val >= 36 else INK)
        ax.spines[:].set_visible(False)
    save(fig, output, "05_matrices_confusion.png", "Matrices de confusion V1 et V2",
         "Même jeu de test initial · 30 observations normales et 60 anomalies")


def metrics(results, output):
    fig, ax = plt.subplots(figsize=(10.5, 5.9))
    fig.subplots_adjust(left=.11, right=.96, top=.80, bottom=.16)
    x = np.arange(4)
    for shift, (version, color) in zip([-.18, .18], [("V1", BLUE), ("V2", ORANGE)]):
        vals = [100 * results["test"][version][m] for m in ("accuracy", "precision", "recall", "f1")]
        bars = ax.bar(x + shift, vals, .33, color=color, label=version)
        ax.bar_label(bars, [f"{v:.1f} %" for v in vals], padding=3, fontsize=10)
    ax.set(xticks=x, xticklabels=["Exactitude", "Précision", "Rappel", "F1-score"],
           ylim=(0, 113), ylabel="Pourcentage")
    ax.legend(loc="lower right", frameon=False)
    grid(ax)
    save(fig, output, "06_metriques_v1_v2.png", "Métriques avant et après calibration",
         "Comparaison sur test.csv · l’exactitude seule ne résume pas les erreurs")


def tradeoff(results, output):
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.subplots_adjust(left=.31, right=.90, bottom=.16, top=.79)
    specs = [
        ("Anomalies détectées\nTest initial", "test", "tp", "fn"),
        ("Fausses alertes\nTest initial", "test", "fp", "tn"),
        ("Anomalies détectées\nScénario modifié", "modified_test", "tp", "fn"),
    ]
    for offset, (version, color) in zip([.17, -.17], [("V1", BLUE), ("V2", ORANGE)]):
        for i, (_, dataset, key, other_key) in enumerate(specs):
            record = results[dataset][version]
            count, total = record[key], record[key] + record[other_key]
            value = 100 * count / total
            ax.barh(2-i+offset, value, .29, color=color, label=version if i == 0 else None)
            ax.text(value+1.8, 2-i+offset, f"{count}/{total}", va="center", fontsize=11)
    ax.set(yticks=[2, 1, 0], yticklabels=[x[0] for x in specs], xlim=(0, 113), xlabel="Pourcentage")
    ax.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.grid(axis="x", alpha=.20)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, -.25), ncols=2)
    save(fig, output, "07_compromis_detection.png", "Détection et fausses alertes",
         "V2 génère moins de fausses alertes et détecte moins d’anomalies sur la variante")


def main():
    parser = ArgumentParser(description="Générer les figures et le dashboard Sentinel ML.")
    here = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=here.parent / "data")
    parser.add_argument("--output", type=Path, default=here)
    args = parser.parse_args()
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    sets = load_data(args.data)
    v1, v2, threshold = fit_models(sets)
    results = collect_results(sets, v1, v2, threshold)
    for chart in (grouped_counts, correlation, boxplots, projection):
        chart(sets, figures)
    for chart in (matrices, metrics, tradeoff):
        chart(results, figures)
    names = ["Distribution", "Corrélation", "Comportements", "Projection PCA",
             "Matrices de confusion", "Métriques V1/V2", "Détection et fausses alertes"]
    gallery = [{"label": label, "file": path.name,
                "src": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")}
               for label, path in zip(names, sorted(figures.glob("0[1-7]_*.png")))]
    payload = json.dumps({"results": results, "gallery": gallery, "threshold": threshold},
                         ensure_ascii=False).replace("<", "\\u003c")
    template = (here / "modele_dashboard.html").read_text(encoding="utf-8")
    (args.output / "Sentinel_ML.html").write_text(template.replace("/*__PAYLOAD__*/", payload),
                                                encoding="utf-8")
    for key in ("test", "modified_test"):
        for version, r in results[key].items():
            print(key, version, "TN/FP/FN/TP :", r["tn"], r["fp"], r["fn"], r["tp"])
    print(f"Dashboard et {len(gallery)} figures : {args.output.resolve()}")


if __name__ == "__main__":
    main()
