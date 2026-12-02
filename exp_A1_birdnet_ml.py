import json
from pathlib import Path

import birdnet
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, EMBEDDINGS_DIR, RESULTS_DIR, MODEL_DIR, SEED


MAX_TRAIN_SAMPLES = 50
MAX_VAL_SAMPLES = 20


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


def flatten_numeric_array(arr):
    arr = np.asarray(arr)

    if arr.size == 0:
        return None

    if not np.issubdtype(arr.dtype, np.number):
        return None

    arr = arr.astype(np.float32)

    if arr.ndim == 1:
        return arr

    # For segment embeddings, aggregate into one vector per audio file
    mean_vec = np.mean(arr, axis=0)
    max_vec = np.max(arr, axis=0)
    std_vec = np.std(arr, axis=0)

    return np.concatenate([mean_vec, max_vec, std_vec]).astype(np.float32)


def try_extract_from_object(obj):
    """
    Try to extract the actual embedding array from a BirdNET result object.
    This is intentionally robust because BirdNET result objects can vary by backend/version.
    """

    # Method 1: common export/conversion methods
    method_names = [
        "to_numpy",
        "numpy",
        "to_pandas",
        "to_dataframe",
        "to_df",
    ]

    for method_name in method_names:
        if hasattr(obj, method_name):
            try:
                method = getattr(obj, method_name)
                converted = method()

                if isinstance(converted, np.ndarray):
                    vector = flatten_numeric_array(converted)
                    if vector is not None and len(vector) > 10:
                        return vector

                if isinstance(converted, pd.DataFrame):
                    numeric_df = converted.select_dtypes(include=[np.number])
                    if numeric_df.shape[1] > 10:
                        vector = flatten_numeric_array(numeric_df.values)
                        if vector is not None and len(vector) > 10:
                            return vector

            except Exception:
                pass

    # Method 2: common attribute names
    attribute_names = [
        "embeddings",
        "embedding",
        "encodings",
        "encoding",
        "features",
        "feature",
        "outputs",
        "output",
        "data",
        "values",
    ]

    for attr in attribute_names:
        if hasattr(obj, attr):
            try:
                value = getattr(obj, attr)

                if isinstance(value, np.ndarray):
                    vector = flatten_numeric_array(value)
                    if vector is not None and len(vector) > 10:
                        return vector

                if isinstance(value, pd.DataFrame):
                    numeric_df = value.select_dtypes(include=[np.number])
                    if numeric_df.shape[1] > 10:
                        vector = flatten_numeric_array(numeric_df.values)
                        if vector is not None and len(vector) > 10:
                            return vector

                # xarray-like objects often have .values
                if hasattr(value, "values"):
                    arr = value.values
                    vector = flatten_numeric_array(arr)
                    if vector is not None and len(vector) > 10:
                        return vector

                # nested list/tuple
                if isinstance(value, (list, tuple)) and len(value) > 0:
                    arr = np.asarray(value)
                    vector = flatten_numeric_array(arr)
                    if vector is not None and len(vector) > 10:
                        return vector

            except Exception:
                pass

    # Method 3: recursive search through public and private attributes
    found_vectors = []

    def recursive_search(x, depth=0):
        if depth > 4:
            return

        try:
            if isinstance(x, np.ndarray):
                vector = flatten_numeric_array(x)
                if vector is not None and len(vector) > 10:
                    found_vectors.append(vector)
                return

            if isinstance(x, pd.DataFrame):
                numeric_df = x.select_dtypes(include=[np.number])
                if numeric_df.shape[1] > 10:
                    vector = flatten_numeric_array(numeric_df.values)
                    if vector is not None and len(vector) > 10:
                        found_vectors.append(vector)
                return

            if hasattr(x, "values"):
                try:
                    vector = flatten_numeric_array(x.values)
                    if vector is not None and len(vector) > 10:
                        found_vectors.append(vector)
                except Exception:
                    pass

            if isinstance(x, dict):
                for v in x.values():
                    recursive_search(v, depth + 1)
                return

            if isinstance(x, (list, tuple)):
                for item in x[:5]:
                    recursive_search(item, depth + 1)
                return

            if hasattr(x, "__dict__"):
                for v in vars(x).values():
                    recursive_search(v, depth + 1)

        except Exception:
            pass

    recursive_search(obj)

    if found_vectors:
        # choose largest vector because embedding should be high-dimensional
        found_vectors = sorted(found_vectors, key=lambda v: len(v), reverse=True)
        return found_vectors[0]

    return None


def get_birdnet_embedding(model, audio_path):
    result = model.encode(str(audio_path))
    vector = try_extract_from_object(result)

    if vector is None:
        raise ValueError(f"Could not extract embedding from BirdNET result for {audio_path}")

    return vector


def build_feature_matrix(df, label_col, model, split_name):
    X = []
    y = []

    missing = 0
    failed = 0

    cache_path = EMBEDDINGS_DIR / f"A1_birdnet_{split_name}_embeddings.npz"

    if cache_path.exists():
        print(f"Loading cached embeddings from: {cache_path}")
        cached = np.load(cache_path, allow_pickle=True)
        return cached["X"], cached["y"]

    for _, row in tqdm(df.iterrows(), total=len(df)):
        audio_path = find_audio_file(row["filename"])

        if audio_path is None:
            missing += 1
            continue

        try:
            embedding = get_birdnet_embedding(model, audio_path)
        except Exception as e:
            failed += 1
            print(f"\nFailed: {audio_path}")
            print(f"Reason: {e}")
            continue

        X.append(embedding)
        y.append(row[label_col])

    print(f"Missing files: {missing}")
    print(f"Failed embeddings: {failed}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    np.savez_compressed(cache_path, X=X, y=y)
    print(f"Saved embeddings to: {cache_path}")

    return X, y


def main():
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val_split.csv")

    label_col = "primary_label"

    train_df = train_df.sample(
        n=min(MAX_TRAIN_SAMPLES, len(train_df)),
        random_state=SEED,
    ).reset_index(drop=True)

    val_df = val_df.sample(
        n=min(MAX_VAL_SAMPLES, len(val_df)),
        random_state=SEED,
    ).reset_index(drop=True)

    print(f"Training samples used: {len(train_df)}")
    print(f"Validation samples used: {len(val_df)}")

    print("\nLoading BirdNET model...")
    model = birdnet.load("acoustic", "2.4", "tf")

    print("\nExtracting/loading BirdNET training embeddings...")
    X_train, y_train_text = build_feature_matrix(train_df, label_col, model, "train")

    print("\nExtracting/loading BirdNET validation embeddings...")
    X_val, y_val_text = build_feature_matrix(val_df, label_col, model, "val")

    print(f"\nTraining feature shape: {X_train.shape}")
    print(f"Validation feature shape: {X_val.shape}")

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_text)

    seen_labels = set(label_encoder.classes_)
    keep_mask = np.array([label in seen_labels for label in y_val_text])

    X_val = X_val[keep_mask]
    y_val_text = y_val_text[keep_mask]
    y_val = label_encoder.transform(y_val_text)

    print(f"Validation samples after removing unseen labels: {len(X_val)}")

    model_ml = RandomForestClassifier(
        n_estimators=300,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced",
    )

    print("\nTraining RandomForest on BirdNET embeddings...")
    model_ml.fit(X_train, y_train)

    print("\nPredicting validation data...")
    y_pred = model_ml.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)

    print("\nResults:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    report = classification_report(
        y_val,
        y_pred,
        labels=list(range(len(label_encoder.classes_))),
        target_names=label_encoder.classes_,
        zero_division=0,
        output_dict=True,
    )

    results = {
        "experiment": "A1_birdnet_ml",
        "dataset": "Original",
        "model": "BirdNET embeddings + RandomForest",
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "feature_shape_train": list(X_train.shape),
        "feature_shape_val": list(X_val.shape),
    }

    results_path = RESULTS_DIR / "A1_birdnet_ml_results.json"
    report_path = RESULTS_DIR / "A1_birdnet_ml_classification_report.json"
    model_path = MODEL_DIR / "A1_birdnet_ml_randomforest.joblib"
    encoder_path = MODEL_DIR / "A1_birdnet_ml_label_encoder.joblib"

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    dump(model_ml, model_path)
    dump(label_encoder, encoder_path)

    print(f"\nSaved results to: {results_path}")
    print(f"Saved classification report to: {report_path}")
    print(f"Saved model to: {model_path}")
    print(f"Saved label encoder to: {encoder_path}")


if __name__ == "__main__":
    main()