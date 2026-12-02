import pandas as pd
from pathlib import Path

from config import PROCESSED_DATA_DIR, SYNTHETIC_DATA_DIR, ROOT_DIR


def main():
    train_csv = PROCESSED_DATA_DIR / "train_split.csv"
    plan_csv = PROCESSED_DATA_DIR / "synthetic_plan.csv"

    train_df = pd.read_csv(train_csv)
    plan_df = pd.read_csv(plan_csv)

    synthetic_rows = []

    for _, row in plan_df.iterrows():
        output_path = Path(row["output_path"])

        if not output_path.exists():
            print(f"Missing synthetic file, skipping: {output_path}")
            continue

        synthetic_rows.append({
            "primary_label": row["primary_label"],
            "secondary_labels": "[]",
            "type": "synthetic",
            "latitude": None,
            "longitude": None,
            "scientific_name": row.get("scientific_name", ""),
            "common_name": row.get("common_name", ""),
            "class_name": row["primary_label"],
            "iNat_taxon_id": None,
            "author": "AudioLDM2",
            "license": "synthetic",
            "rating": None,
            "url": "",
            "filename": row["filename"],
            "collection": "synthetic_audioldm2",
            "is_synthetic": 1,
        })

    synthetic_df = pd.DataFrame(synthetic_rows)

    train_df["is_synthetic"] = 0

    augmented_df = pd.concat(
        [train_df, synthetic_df],
        ignore_index=True,
    )

    output_csv = PROCESSED_DATA_DIR / "train_split_synthetic.csv"
    augmented_df.to_csv(output_csv, index=False)

    print("Augmented training CSV created!")
    print(f"Original train samples: {len(train_df)}")
    print(f"Synthetic samples added: {len(synthetic_df)}")
    print(f"Total augmented samples: {len(augmented_df)}")
    print(f"Saved to: {output_csv}")

    print("\nSynthetic class counts:")
    print(synthetic_df["primary_label"].value_counts())


if __name__ == "__main__":
    main()