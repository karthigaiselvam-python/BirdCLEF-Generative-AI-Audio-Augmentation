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

from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SYNTHETIC_DATA_DIR,
    EMBEDDINGS_DIR,
    RESULTS_DIR,
    MODEL_DIR,
    SEED,
)


MAX_TRAIN_SAMPLES = 300
MAX_VAL_SAMPLES = 100


def find_audio_file(filename):
    filename = str(filename)

    possible_paths = [
        RAW_DATA_DIR / filename,
        RAW_DATA_DIR / "train_audio" / filename,
        RAW_DATA_DIR / "train_audio" / Path(filename).name,
        SYNTHETIC_DATA_DIR.parent / filename,
        SYNTHETIC_DATA_DIR / filename,
    ]

    for path in possible_paths:
        if path.exists():
            return path

    matches = list(RAW_DATA_DIR.rglob(Path(filename).name))
    if matches:
        return matches[0]

    matches = list(SYNTHETIC_DATA_DIR.rglob(Path(filename).name))
    if matches:
        return matches[0]

    return None


def birdnet_score_vector(model, audio_path):
    result = model.predict(str(audio_path))

    species_ids = np.asarray(result.species_ids)
    species_probs = np.asarray(result.species_probs)
    species_list = np.asarray(result.species_list)

    feature_dim = len(species_list)
    vector = np.zeros(feature_dim, dtype=np.float32)

    ids_flat = species_ids.reshape(-1)
    probs_flat = species_probs.reshape(-1)

    for species_id, prob in zip(ids_flat, probs_flat):
        species_id = int(species_id)
        prob = float(prob)

        if 0 <= species_id < feature_dim:
            vector[species_id] = max(vector[species_id], prob)

    return vector


def build_feature_matrix(df, label_col, model, split_name):
    cache_path = EMBEDDINGS_DIR / (
        f"B1_birdnet_scores_{split_name}_"
        f"train{MAX_TRAIN_SAMPLES}_val{MAX_VAL_SAMPLES}.npz"
    )

    if cache_path.exists():
        print(f"Loading cached features from: {cache_path}")
        cached = np.load(cache_path, allow_pickle=True)
        return cached["X"], cached["y"]

    X = []
    y = []

    missing = 0
    failed = 0

    for _, row in tqdm(df.iterrows(), total=len(df)):
        audio_path = find_audio_file(row["filename"])

        if audio_path is None:
            missing += 1
            continue

        try:
            vector = birdnet_score_vector(model, audio_path)
        except Exception as e:
            failed += 1
            print(f"\nFailed file: {audio_path}")
            print(f"Reason: {e}")
            continue

        X.append(vector)
        y.append(row[label_col])

    print(f"Missing files: {missing}")
    print(f"Failed feature extractions: {failed}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    np.savez_compressed(cache_path, X=X, y=y)
    print(f"Saved cached features to: {cache_path}")

    return X, y

def main():
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split_synthetic.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val_split.csv")

    label_col = "primary_label"

    # Include all synthetic samples, then fill the rest with real samples
    synthetic_df = train_df[train_df["is_synthetic"] == 1].copy()
    real_df = train_df[train_df["is_synthetic"] == 0].copy()

    real_needed = max(0, MAX_TRAIN_SAMPLES - len(synthetic_df))

    real_df = real_df.sample(
        n=min(real_needed, len(real_df)),
        random_state=SEED,
    )

    train_df = pd.concat([real_df, synthetic_df], ignore_index=True)
    train_df = train_df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    val_df = val_df.sample(
        n=min(MAX_VAL_SAMPLES, len(val_df)),
        random_state=SEED,
    ).reset_index(drop=True)

    print(f"Training samples used: {len(train_df)}")
    print(f"Validation samples used: {len(val_df)}")
    print(f"Synthetic samples in training subset: {train_df['is_synthetic'].sum()}")

    print("\nLoading BirdNET model...")
    model = birdnet.load("acoustic", "2.4", "tf")

    print("\nExtracting/loading BirdNET score features for training...")
    X_train, y_train_text = build_feature_matrix(train_df, label_col, model, "train")

    print("\nExtracting/loading BirdNET score features for validation...")
    X_val, y_val_text = build_feature_matrix(val_df, label_col, model, "val")

    print(f"\nTraining feature shape: {X_train.shape}")
    print(f"Validation feature shape: {X_val.shape}")

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_text)

    seen_labels = set(label_encoder.classes_)
    keep_mask = np.array([label in seen_labels for label in y_val_text])

    X_val = X_val[keep_mask]
    y_val_text = y_val_text[keep_mask]

    if len(y_val_text) == 0:
        raise ValueError("No validation samples have labels seen in training.")

    y_val = label_encoder.transform(y_val_text)

    print(f"Validation samples after removing unseen labels: {len(X_val)}")

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced",
    )

    print("\nTraining RandomForest on BirdNET score vectors with synthetic data...")
    clf.fit(X_train, y_train)

    print("\nPredicting validation data...")
    y_pred = clf.predict(X_val)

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
        "experiment": "B1_birdnet_scores_ml_synthetic",
        "dataset": "Original + AudioLDM2 synthetic",
        "model": "BirdNET score vectors + RandomForest",
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "synthetic_samples": int(train_df["is_synthetic"].sum()),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "feature_shape_train": list(X_train.shape),
        "feature_shape_val": list(X_val.shape),
    }

    results_path = RESULTS_DIR / "B1_birdnet_scores_ml_synthetic_results.json"
    report_path = RESULTS_DIR / "B1_birdnet_scores_ml_synthetic_classification_report.json"
    model_path = MODEL_DIR / "B1_birdnet_scores_ml_synthetic_randomforest.joblib"
    encoder_path = MODEL_DIR / "B1_birdnet_scores_ml_synthetic_label_encoder.joblib"

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    dump(clf, model_path)
    dump(label_encoder, encoder_path)

    print(f"\nSaved results to: {results_path}")
    print(f"Saved classification report to: {report_path}")
    print(f"Saved model to: {model_path}")
    print(f"Saved label encoder to: {encoder_path}")
if __name__ == "__main__":
    main()