import pandas as pd
import birdnet
from pathlib import Path
import numpy as np

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def find_audio_file(filename):
    possible_paths = [
        RAW_DATA_DIR / filename,
        RAW_DATA_DIR / "train_audio" / filename,
        RAW_DATA_DIR / "train_audio" / Path(filename).name,
    ]

    for path in possible_paths:
        if path.exists():
            return path

    matches = list(RAW_DATA_DIR.rglob(Path(filename).name))
    if matches:
        return matches[0]

    return None


def search_arrays(obj, name="root", depth=0):
    """
    Recursively search inside the BirdNET result object
    to find numpy arrays that may contain embeddings.
    """
    if depth > 4:
        return

    if isinstance(obj, np.ndarray):
        print(f"FOUND ARRAY: {name}, shape={obj.shape}, dtype={obj.dtype}")
        return

    if isinstance(obj, (list, tuple)):
        print(f"{name}: list/tuple length={len(obj)}")
        for i, item in enumerate(obj[:5]):
            search_arrays(item, f"{name}[{i}]", depth + 1)
        return

    if isinstance(obj, dict):
        print(f"{name}: dict keys={list(obj.keys())}")
        for key, value in obj.items():
            search_arrays(value, f"{name}.{key}", depth + 1)
        return

    for attr in dir(obj):
        if attr.startswith("_"):
            continue

        try:
            value = getattr(obj, attr)
        except Exception:
            continue

        if callable(value):
            continue

        search_arrays(value, f"{name}.{attr}", depth + 1)


def main():
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split.csv")

    first_audio = train_df.iloc[0]["filename"]
    audio_path = find_audio_file(first_audio)

    print(f"Testing audio file: {audio_path}")

    if audio_path is None:
        raise FileNotFoundError("Could not find test audio file.")

    print("\nLoading BirdNET model...")
    model = birdnet.load("acoustic", "2.4", "tf")

    print("\nExtracting BirdNET embedding...")
    result = model.encode(str(audio_path))

    print("\nResult type:")
    print(type(result))

    print("\nTop-level attributes:")
    for attr in dir(result):
        if not attr.startswith("_"):
            try:
                value = getattr(result, attr)
                print(f"{attr}: {type(value)}")
            except Exception as e:
                print(f"{attr}: ERROR {e}")

    print("\nObject dictionary:")
    try:
        print(result.__dict__)
    except Exception as e:
        print("No __dict__:", e)

    print("\nSearching for numpy arrays inside the object...")
    search_arrays(result)

    print("\nBirdNET inspection complete!")


if __name__ == "__main__":
    main()