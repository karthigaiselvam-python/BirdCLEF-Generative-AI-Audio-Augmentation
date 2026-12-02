import pandas as pd
from sklearn.utils import shuffle

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, SEED, VAL_RATIO


def find_metadata_file():
    """
    Try to automatically find the training metadata CSV.
    Usually Kaggle BirdCLEF datasets have a file like train_metadata.csv.
    """
    possible_files = [
        RAW_DATA_DIR / "train_metadata.csv",
        RAW_DATA_DIR / "train.csv",
        RAW_DATA_DIR / "metadata.csv",
    ]

    for file_path in possible_files:
        if file_path.exists():
            return file_path

    raise FileNotFoundError(
        "Could not find metadata CSV in data/raw. "
        "Expected one of: train_metadata.csv, train.csv, metadata.csv"
    )


def detect_label_column(df):
    """
    Detect the label column used by the dataset.
    BirdCLEF commonly uses primary_label.
    """
    possible_label_columns = [
        "primary_label",
        "label",
        "class",
        "species",
        "target",
    ]

    for col in possible_label_columns:
        if col in df.columns:
            return col

    raise ValueError(
        f"Could not detect label column. Available columns are: {list(df.columns)}"
    )


def make_custom_split(df, label_col):
    """
    Custom split rule:
    - Classes with only 1 example go to validation only.
    - Classes with 2+ examples are split into train/validation.
    """

    train_parts = []
    val_parts = []

    class_counts = df[label_col].value_counts()

    for class_name, count in class_counts.items():
        class_df = df[df[label_col] == class_name].copy()
        class_df = shuffle(class_df, random_state=SEED)

        if count == 1:
            # Assignment rule: single-example classes must be in validation
            val_parts.append(class_df)
        else:
            # Use around 20% validation, but keep at least 1 sample in train
            val_count = max(1, round(count * VAL_RATIO))
            val_count = min(val_count, count - 1)

            val_df = class_df.iloc[:val_count]
            train_df = class_df.iloc[val_count:]

            train_parts.append(train_df)
            val_parts.append(val_df)

    train_split = pd.concat(train_parts, ignore_index=True)
    val_split = pd.concat(val_parts, ignore_index=True)

    train_split = shuffle(train_split, random_state=SEED).reset_index(drop=True)
    val_split = shuffle(val_split, random_state=SEED).reset_index(drop=True)

    return train_split, val_split


def main():
    metadata_path = find_metadata_file()
    print(f"Using metadata file: {metadata_path}")

    df = pd.read_csv(metadata_path)
    print(f"Total samples: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    label_col = detect_label_column(df)
    print(f"Detected label column: {label_col}")

    train_split, val_split = make_custom_split(df, label_col)

    train_output = PROCESSED_DATA_DIR / "train_split.csv"
    val_output = PROCESSED_DATA_DIR / "val_split.csv"

    train_split.to_csv(train_output, index=False)
    val_split.to_csv(val_output, index=False)

    print("\nSplit complete!")
    print(f"Train samples: {len(train_split)}")
    print(f"Validation samples: {len(val_split)}")
    print(f"Train classes: {train_split[label_col].nunique()}")
    print(f"Validation classes: {val_split[label_col].nunique()}")

    single_example_classes = df[label_col].value_counts()
    single_example_classes = single_example_classes[single_example_classes == 1]

    print(f"Single-example classes placed in validation: {len(single_example_classes)}")

    print(f"\nSaved train split to: {train_output}")
    print(f"Saved validation split to: {val_output}")


if __name__ == "__main__":
    main()