import argparse
import csv
import random
import tempfile

from pathlib import Path
from scenarios import Scenarios
from behavior_collector import BehaviorCollector


parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["train", "test", "modified", "modified_test", "demo"],
    required=True
)

parser.add_argument("--runs", type=int, default=5)
parser.add_argument("--windows", type=int, default=10)

args = parser.parse_args()

base = Path(__file__).resolve().parent

data_dir = base / "data"
lab_dir = base / "sandbox"

data_dir.mkdir(exist_ok=True)
lab_dir.mkdir(exist_ok=True)

seeds = {
    "train": 100,
    "test": 200,
    "modified": 300,
    "modified_test": 400,
    "demo": 500
}

seed = seeds[args.split]
rng = random.Random(seed)

if args.split in ("modified", "modified_test"):
    scenarios = ["modified_burst"]
else:
    scenarios = [
        "normal",
        "file_burst",
        "network_scan"
    ]

jobs = [
    (scenario, run)
    for scenario in scenarios
    for run in range(args.runs)
]

rng.shuffle(jobs)

output = data_dir / f"{args.split}.csv"

fields = [
    "timestamp",
    "cpu_percent",
    "read_bytes_s",
    "write_bytes_s",
    "created_files_s",
    "connections_s",
    "scenario",
    "label",
    "run_id",
    "split"
]

total = 0

with output.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()

    for scenario, run in jobs:

        run_id = f"{args.split}_{scenario}_{run}"

        with tempfile.TemporaryDirectory(
            dir=lab_dir
        ) as directory:

            with Scenarios(
                Path(directory),
                rng.randrange(1000000)
            ) as workload:

                collector = BehaviorCollector(
                    Path(directory),
                    workload
                )

                print(f"\nScenario : {scenario}")
                print(f"Run : {run_id}")

                for window in range(args.windows):

                    row = collector.collect(scenario)

                    row.update({
                        "scenario": scenario,
                        "label": 0 if scenario == "normal" else 1,
                        "run_id": run_id,
                        "split": args.split
                    })

                    writer.writerow(row)
                    file.flush()

                    total += 1

                    print(
                        f"Fenetre {window + 1} | "
                        f"CPU : {row['cpu_percent']}% | "
                        f"Fichiers/s : {row['created_files_s']} | "
                        f"Connexions/s : {row['connections_s']}"
                    )

print(f"\nDataset enregistre : {output}")
print(f"Nombre d'observations : {total}")
