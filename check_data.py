import pandas as pd
from pathlib import Path

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def find_audio_file(filename):
    """
    Try common locations for BirdCLEF audio files.
    """

    possible_paths = [
        RAW_DATA_DIR / filename,
        RAW_DATA_DIR / "train_audio" / filename,
        RAW_DATA_DIR / "train_audio" / Path(filename).name,
    ]

    for path in possible_paths:
        if path.exists():
            return path

    # slower fallback: search inside data/raw
    matches = list(RAW_DATA_DIR.rglob(Path(filename).name))
    if matches:
        return matches[0]

    return None


def main():
    train_csv = PROCESSED_DATA_DIR / "train_split.csv"
    val_csv = PROCESSED_DATA_DIR / "val_split.csv"

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    print("Train columns:", list(train_df.columns))
    print("Validation columns:", list(val_df.columns))

    if "filename" not in train_df.columns:
        raise ValueError("The column 'filename' was not found in train_split.csv")

    print("\nChecking first 10 training audio files...")

    for i, row in train_df.head(10).iterrows():
        filename = row["filename"]
        audio_path = find_audio_file(filename)

        print(f"\nCSV filename: {filename}")
        if audio_path is None:
            print("Status: NOT FOUND")
        else:
            print(f"Status: FOUND")
            print(f"Path: {audio_path}")

    print("\nChecking first 10 validation audio files...")

    for i, row in val_df.head(10).iterrows():
        filename = row["filename"]
        audio_path = find_audio_file(filename)

        print(f"\nCSV filename: {filename}")
        if audio_path is None:
            print("Status: NOT FOUND")
        else:
            print(f"Status: FOUND")
            print(f"Path: {audio_path}")


if __name__ == "__main__":
    main()