import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, MODEL_DIR, SEED


N_MFCC = 20
SAMPLE_RATE = 32000
DURATION = 5
MAX_TRAIN_SAMPLES = 2000   # keep small first so we can test quickly
MAX_VAL_SAMPLES = 500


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


def extract_features(audio_path):
    """
    Extract simple audio features:
    - MFCC mean
    - MFCC std
    - spectral centroid mean/std
    - zero crossing rate mean/std
    """

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        duration=DURATION,
        mono=True,
    )

    if len(y) == 0:
        return None

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    centroid_mean = np.mean(centroid)
    centroid_std = np.std(centroid)

    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = np.mean(zcr)
    zcr_std = np.std(zcr)

    features = np.concatenate([
        mfcc_mean,
        mfcc_std,
        [centroid_mean, centroid_std, zcr_mean, zcr_std],
    ])

    return features


def build_feature_matrix(df, label_col):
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
            features = extract_features(audio_path)
        except Exception:
            failed += 1
            continue

        if features is None:
            failed += 1
            continue

        X.append(features)
        y.append(row[label_col])

    print(f"Missing files: {missing}")
    print(f"Failed feature extractions: {failed}")

    return np.array(X), np.array(y)


def main():
    train_csv = PROCESSED_DATA_DIR / "train_split.csv"
    val_csv = PROCESSED_DATA_DIR / "val_split.csv"

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    label_col = "primary_label"

    # small test subset first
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

    print("\nExtracting training features...")
    X_train, y_train_text = build_feature_matrix(train_df, label_col)

    print("\nExtracting validation features...")
    X_val, y_val_text = build_feature_matrix(val_df, label_col)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_text)

    # Filter validation samples to labels seen in training
    seen_labels = set(label_encoder.classes_)
    keep_mask = np.array([label in seen_labels for label in y_val_text])

    X_val = X_val[keep_mask]
    y_val_text = y_val_text[keep_mask]
    y_val = label_encoder.transform(y_val_text)

    print(f"\nValidation samples after removing unseen labels: {len(X_val)}")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced",
    )

    print("\nTraining RandomForest...")
    model.fit(X_train, y_train)

    print("\nPredicting validation data...")
    y_pred = model.predict(X_val)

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
        "experiment": "A1_baseline_ml",
        "dataset": "Original",
        "model": "MFCC + RandomForest",
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }

    results_path = RESULTS_DIR / "A1_baseline_ml_results.json"
    report_path = RESULTS_DIR / "A1_baseline_ml_classification_report.json"
    model_path = MODEL_DIR / "A1_baseline_ml_randomforest.joblib"
    encoder_path = MODEL_DIR / "A1_baseline_ml_label_encoder.joblib"

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    dump(model, model_path)
    dump(label_encoder, encoder_path)

    print(f"\nSaved results to: {results_path}")
    print(f"Saved classification report to: {report_path}")
    print(f"Saved model to: {model_path}")


if __name__ == "__main__":
    main()