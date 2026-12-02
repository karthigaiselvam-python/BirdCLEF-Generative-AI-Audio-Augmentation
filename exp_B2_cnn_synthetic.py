import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm

from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SYNTHETIC_DATA_DIR,
    RESULTS_DIR,
    MODEL_DIR,
    SEED,
)


# B2 settings
MAX_CLASSES = 50
MAX_TRAIN_SAMPLES = 1000
MAX_VAL_SAMPLES = 300

SAMPLE_RATE = 32000
DURATION = 5
N_MELS = 128
BATCH_SIZE = 16
EPOCHS = 8
LEARNING_RATE = 1e-4


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_audio_file(filename):
    filename = str(filename)

    possible_paths = [
        RAW_DATA_DIR / filename,
        RAW_DATA_DIR / "train_audio" / filename,
        RAW_DATA_DIR / "train_audio" / Path(filename).name,

        # synthetic/label/file.wav points to data/synthetic/label/file.wav
        SYNTHETIC_DATA_DIR.parent / filename,
        SYNTHETIC_DATA_DIR / filename,
        SYNTHETIC_DATA_DIR / Path(filename).name,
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


def audio_to_logmel(audio_path):
    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        duration=DURATION,
        mono=True,
    )

    target_len = SAMPLE_RATE * DURATION

    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=N_MELS,
        n_fft=1024,
        hop_length=512,
        power=2.0,
    )

    logmel = librosa.power_to_db(mel, ref=np.max)
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)

    return logmel.astype(np.float32)


class BirdAudioDataset(Dataset):
    def __init__(self, df, label_col, label_encoder, augment=False):
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        self.label_encoder = label_encoder
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = find_audio_file(row["filename"])

        if audio_path is None:
            raise FileNotFoundError(f"Audio file not found: {row['filename']}")

        logmel = audio_to_logmel(audio_path)

        if self.augment:
            # Time masking
            if np.random.rand() < 0.5:
                t = logmel.shape[1]
                mask_width = np.random.randint(5, min(30, t))
                start = np.random.randint(0, max(1, t - mask_width))
                logmel[:, start:start + mask_width] = 0

            # Frequency masking
            if np.random.rand() < 0.5:
                f = logmel.shape[0]
                mask_height = np.random.randint(5, min(20, f))
                start = np.random.randint(0, max(1, f - mask_height))
                logmel[start:start + mask_height, :] = 0

        x = torch.tensor(logmel).unsqueeze(0)

        # EfficientNet expects 3 channels
        x = x.repeat(3, 1, 1)

        label = self.label_encoder.transform([row[self.label_col]])[0]
        y = torch.tensor(label, dtype=torch.long)

        return x, y


def prepare_synthetic_training_data(train_df, val_df, label_col):
    """
    B2 uses original + synthetic training data.

    We force all synthetic samples to be included, then add real samples.
    We also keep synthetic classes in the class pool so they are not removed.
    """

    if "is_synthetic" not in train_df.columns:
        train_df["is_synthetic"] = 0

    synthetic_df = train_df[train_df["is_synthetic"] == 1].copy()
    real_df = train_df[train_df["is_synthetic"] == 0].copy()

    synthetic_classes = set(synthetic_df[label_col].unique())

    real_class_counts = real_df[label_col].value_counts()
    top_real_classes = list(real_class_counts.head(MAX_CLASSES).index)

    class_pool = []
    for c in synthetic_classes:
        class_pool.append(c)

    for c in top_real_classes:
        if c not in class_pool:
            class_pool.append(c)
        if len(class_pool) >= MAX_CLASSES:
            break

    train_df = train_df[train_df[label_col].isin(class_pool)].copy()
    val_df = val_df[val_df[label_col].isin(class_pool)].copy()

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

    return train_df, val_df


def create_weighted_sampler(train_df, label_col, label_encoder):
    labels = label_encoder.transform(train_df[label_col])
    class_counts = np.bincount(labels)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels]

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )

    return sampler


def create_model(num_classes):
    try:
        model = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            num_classes=num_classes,
        )
        print("Loaded pretrained EfficientNet-B0.")
    except Exception as e:
        print("Could not load pretrained weights. Using random initialization.")
        print(f"Reason: {e}")
        model = timm.create_model(
            "efficientnet_b0",
            pretrained=False,
            num_classes=num_classes,
        )

    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in tqdm(dataloader, desc="Training"):
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        outputs = model(x)
        loss = criterion(outputs, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

        preds = outputs.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


def evaluate(model, dataloader, device):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in tqdm(dataloader, desc="Validation"):
            x = x.to(device)

            outputs = model(x)
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    return np.array(all_labels), np.array(all_preds)


def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split_synthetic.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val_split.csv")

    label_col = "primary_label"

    train_df, val_df = prepare_synthetic_training_data(train_df, val_df, label_col)

    if len(train_df) == 0:
        raise ValueError("Training dataframe is empty.")

    if len(val_df) == 0:
        raise ValueError("Validation dataframe is empty.")

    print(f"Training samples used: {len(train_df)}")
    print(f"Validation samples used: {len(val_df)}")
    print(f"Classes used: {train_df[label_col].nunique()}")
    print(f"Synthetic samples used: {int(train_df['is_synthetic'].sum())}")

    label_encoder = LabelEncoder()
    label_encoder.fit(train_df[label_col])

    num_classes = len(label_encoder.classes_)
    print(f"Number of classes: {num_classes}")

    train_dataset = BirdAudioDataset(
        train_df,
        label_col,
        label_encoder,
        augment=True,
    )

    val_dataset = BirdAudioDataset(
        val_df,
        label_col,
        label_encoder,
        augment=False,
    )

    sampler = create_weighted_sampler(train_df, label_col, label_encoder)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = create_model(num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    best_macro_f1 = 0.0
    best_state = None

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        print(f"Train loss: {train_loss:.4f}")
        print(f"Train accuracy: {train_acc:.4f}")

        y_true, y_pred = evaluate(model, val_loader, device)

        val_acc = accuracy_score(y_true, y_pred)
        val_macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        print(f"Validation accuracy: {val_acc:.4f}")
        print(f"Validation macro F1: {val_macro_f1:.4f}")

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)

    y_true, y_pred = evaluate(model, val_loader, device)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print("\nFinal Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(label_encoder.classes_))),
        target_names=label_encoder.classes_,
        zero_division=0,
        output_dict=True,
    )

    results = {
        "experiment": "B2_cnn_synthetic",
        "dataset": "Original + AudioLDM2 synthetic",
        "model": "EfficientNet-B0 on log-mel spectrograms",
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "synthetic_samples": int(train_df["is_synthetic"].sum()),
        "num_classes": int(num_classes),
        "epochs": int(EPOCHS),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }

    results_path = RESULTS_DIR / "B2_cnn_synthetic_results.json"
    report_path = RESULTS_DIR / "B2_cnn_synthetic_classification_report.json"
    model_path = MODEL_DIR / "B2_cnn_synthetic_model.pth"

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "label_classes": label_encoder.classes_.tolist(),
            "results": results,
        },
        model_path,
    )

    print(f"\nSaved results to: {results_path}")
    print(f"Saved classification report to: {report_path}")
    print(f"Saved model to: {model_path}")


if __name__ == "__main__":
    main()