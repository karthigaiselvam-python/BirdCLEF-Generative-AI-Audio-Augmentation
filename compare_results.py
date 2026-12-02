import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import RESULTS_DIR, FIGURES_DIR


def load_result_files():
    result_files = list(RESULTS_DIR.glob("*_results.json"))

    if not result_files:
        raise FileNotFoundError(f"No result JSON files found in {RESULTS_DIR}")

    rows = []

    for file_path in result_files:
        with open(file_path, "r") as f:
            data = json.load(f)

        rows.append({
            "experiment": data.get("experiment", file_path.stem),
            "dataset": data.get("dataset", "Unknown"),
            "model": data.get("model", "Unknown"),
            "train_samples": data.get("train_samples", None),
            "val_samples": data.get("val_samples", None),
            "synthetic_samples": data.get("synthetic_samples", 0),
            "num_classes": data.get("num_classes", None),
            "accuracy": data.get("accuracy", None),
            "macro_f1": data.get("macro_f1", None),
            "weighted_f1": data.get("weighted_f1", None),
        })

    return pd.DataFrame(rows)


def plot_metric(df, metric_name, output_name):
    plt.figure(figsize=(10, 5))
    plt.bar(df["experiment"], df[metric_name])
    plt.xlabel("Experiment")
    plt.ylabel(metric_name)
    plt.title(f"{metric_name} comparison")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    output_path = FIGURES_DIR / output_name
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved figure: {output_path}")


def main():
    df = load_result_files()

    preferred_order = [
        "A1_birdnet_scores_ml",
        "A2_cnn_improved",
        "B1_birdnet_scores_ml_synthetic",
        "B2_cnn_synthetic",
    ]

    df["order"] = df["experiment"].apply(
        lambda x: preferred_order.index(x) if x in preferred_order else 999
    )

    df = df.sort_values(by=["order", "experiment"]).drop(columns=["order"])
    df = df.reset_index(drop=True)

    output_csv = RESULTS_DIR / "final_comparison.csv"
    df.to_csv(output_csv, index=False)

    print("\nFinal comparison table:")
    print(df.to_string(index=False))

    print(f"\nSaved comparison CSV to: {output_csv}")

    plot_metric(df, "accuracy", "accuracy_comparison.png")
    plot_metric(df, "macro_f1", "macro_f1_comparison.png")
    plot_metric(df, "weighted_f1", "weighted_f1_comparison.png")


if __name__ == "__main__":
    main()