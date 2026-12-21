import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


base = Path(__file__).resolve().parent

train = pd.read_csv(base / "data/train.csv")
test = pd.read_csv(base / "data/test.csv")

df = pd.concat([train, test], ignore_index=True)

print("Dimensions :", df.shape)

print("\nValeurs manquantes :")
print(df.isnull().sum())

print("\nDistribution des scenarios :")
print(df["scenario"].value_counts())

print("\nDistribution des labels :")
print(df["label"].value_counts())

features = [
    "cpu_percent",
    "read_bytes_s",
    "write_bytes_s",
    "created_files_s",
    "connections_s"
]

print("\nMedianes par scenario :")
print(df.groupby("scenario")[features].median())

results = base / "results"
results.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="scenario",
    hue="split",
    palette=["#2563EB", "#F97316"]
)

plt.title("Distribution des scenarios")
plt.xlabel("Scenario")
plt.ylabel("Nombre d'observations")
plt.tight_layout()

plt.savefig(
    results / "distribution.png",
    dpi=300
)

plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.boxplot(
    data=df,
    x="scenario",
    y="created_files_s",
    hue="scenario",
    legend=False,
    ax=axes[0]
)

axes[0].set_title("Creation de fichiers par seconde")

sns.boxplot(
    data=df,
    x="scenario",
    y="connections_s",
    hue="scenario",
    legend=False,
    ax=axes[1]
)

axes[1].set_title("Connexions par seconde")

plt.tight_layout()

plt.savefig(
    results / "behavior_comparison.png",
    dpi=300
)

plt.close()

plt.figure(figsize=(9, 6))

sns.heatmap(
    df[features].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.title("Matrice de correlation")
plt.tight_layout()

plt.savefig(
    results / "correlation_matrix.png",
    dpi=300
)

plt.close()

print("\nGraphiques generes avec succes.")
