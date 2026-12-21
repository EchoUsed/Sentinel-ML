from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    results = [
        ("Anomalies détectées · test initial", (60, 60), (48, 60)),
        ("Fausses alertes · test initial", (23, 30), (1, 30)),
        ("Anomalies détectées · scénario modifié", (29, 30), (11, 30)),
    ]
    colors = ["#294A76", "#B05A25"]
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 6.8), sharex=True)
    fig.subplots_adjust(left=0.13, right=0.88, bottom=0.14, top=0.81, hspace=0.68)
    fig.text(0.072, 0.94, "Red vs Blue ML", color="#294A76", fontsize=12, weight="bold")
    fig.text(0.072, 0.875, "Comparaison des détecteurs V1 et V2", fontsize=23, weight="bold")
    for ax, (title, v1, v2) in zip(axes, results):
        pairs = [v1, v2]
        values = [count / total for count, total in pairs]
        ax.barh([1, 0], values, height=0.61, color=colors)
        ax.set_yticks([1, 0], ["V1", "V2"])
        ax.set_title(title, fontsize=12, loc="left", weight="bold", pad=8)
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for y, (value, (count, total)) in zip([1, 0], zip(values, pairs)):
            ax.text(value + 0.018, y, f"{count}/{total}", va="center", color="#233146",
                    fontsize=11, weight="bold", clip_on=False)
    fig.text(0.072, 0.04, "Sources : test.csv et modified_test.csv · résultats mesurés dans VS Code",
             color="#465773", fontsize=10)
    destination = Path(__file__).resolve().parent / "comparaison_v1_v2.png"
    fig.savefig(destination, dpi=190, facecolor="white")
    plt.close(fig)
    print(f"Graphique créé : {destination.name}")


if __name__ == "__main__":
    main()
