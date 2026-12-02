import pandas as pd

from config import PROCESSED_DATA_DIR, SYNTHETIC_DATA_DIR, SEED


# Keep this small first
MAX_CLASSES_TO_SYNTHESIZE = 10
SYNTHETIC_PER_CLASS = 3


def clean_prompt_name(name):
    return str(name).replace("_", " ").replace("-", " ")


def main():
    train_csv = PROCESSED_DATA_DIR / "train_split.csv"
    val_csv = PROCESSED_DATA_DIR / "val_split.csv"

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    label_col = "primary_label"

    train_counts = train_df[label_col].value_counts()
    val_counts = val_df[label_col].value_counts()

    print("Train classes:", train_df[label_col].nunique())
    print("Validation classes:", val_df[label_col].nunique())

    # Classes that are in validation but missing or rare in training
    rare_classes = []

    for class_name in val_counts.index:
        train_count = train_counts.get(class_name, 0)

        if train_count <= 3:
            rare_classes.append((class_name, train_count, val_counts[class_name]))

    rare_df = pd.DataFrame(
        rare_classes,
        columns=["primary_label", "train_count", "val_count"],
    )

    rare_df = rare_df.sort_values(
        by=["train_count", "val_count"],
        ascending=[True, False],
    ).reset_index(drop=True)

    rare_df = rare_df.head(MAX_CLASSES_TO_SYNTHESIZE)

    plan_rows = []

    for _, row in rare_df.iterrows():
        label = row["primary_label"]

        # Try to get common/scientific names if available
        matching_rows = pd.concat([
            train_df[train_df[label_col] == label],
            val_df[val_df[label_col] == label],
        ])

        if "common_name" in matching_rows.columns and len(matching_rows) > 0:
            common_name = matching_rows.iloc[0]["common_name"]
        else:
            common_name = clean_prompt_name(label)

        if "scientific_name" in matching_rows.columns and len(matching_rows) > 0:
            scientific_name = matching_rows.iloc[0]["scientific_name"]
        else:
            scientific_name = ""

        for i in range(SYNTHETIC_PER_CLASS):
            prompt = (
                f"clear recording of a {common_name} bird call, "
                f"natural forest background, high quality, no human speech, no music"
            )

            negative_prompt = (
                "low quality, noise, human speech, music, distortion, unclear, rain, wind"
            )

            output_dir = SYNTHETIC_DATA_DIR / label
            output_dir.mkdir(parents=True, exist_ok=True)

            output_filename = f"{label}_synthetic_{i+1:03d}.wav"
            output_path = output_dir / output_filename

            plan_rows.append({
                "primary_label": label,
                "common_name": common_name,
                "scientific_name": scientific_name,
                "train_count": int(row["train_count"]),
                "val_count": int(row["val_count"]),
                "synthetic_index": i + 1,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "output_path": str(output_path),
                "filename": f"synthetic/{label}/{output_filename}",
            })

    plan_df = pd.DataFrame(plan_rows)

    output_csv = PROCESSED_DATA_DIR / "synthetic_plan.csv"
    plan_df.to_csv(output_csv, index=False)

    print("\nSynthetic plan created!")
    print(f"Classes selected: {rare_df['primary_label'].nunique()}")
    print(f"Synthetic samples planned: {len(plan_df)}")
    print(f"Saved to: {output_csv}")

    print("\nSelected classes:")
    print(rare_df)


if __name__ == "__main__":
    main()