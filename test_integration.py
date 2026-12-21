from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

from behavior_collector import BehaviorCollector
from scenarios import Scenarios

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "integration_normal.csv"


def main():
    with TemporaryDirectory(prefix="redblueml_") as tmp:
        directory = Path(tmp)
        with Scenarios(directory, seed=42) as scenarios:
            collector = BehaviorCollector(directory, scenarios)
            rows = [collector.collect("normal", duration=1.0) for _ in range(3)]

    pd.DataFrame(rows).assign(scenario="normal", label=0).to_csv(OUTPUT, index=False)
    model = joblib.load(ROOT / "models" / "isolation_forest_v1.joblib")
    data = pd.read_csv(OUTPUT)
    predictions = model.predict(data[model.feature_names_in_])
    if len(predictions) != len(rows):
        raise RuntimeError("Nombre de prédictions inattendu")

    print(f"CSV : {OUTPUT}")
    print(f"Lignes collectées : {len(rows)}")
    print(f"Lignes classées   : {len(predictions)}")
    print(f"Alertes           : {(predictions == -1).sum()}")


if __name__ == "__main__":
    main()
