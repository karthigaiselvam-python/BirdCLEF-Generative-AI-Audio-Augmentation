import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, MODEL_DIR, SEED


# Start small for testing. Increase later.
MAX_TRAIN_SAMPLES = 3000
MAX_VAL_SAMPLES = 600

SAMPLE_RATE = 32000
DURATION = 5
N_MELS = 128
BATCH_SIZE = 16
EPOCHS = 8
LEARNING_RATE = 1e-3


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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

    # Normalize each spectrogram
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)

    return logmel.astype(np.float32)


class BirdAudioDataset(Dataset):
    def __init__(self, df, label_col, label_encoder):
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        self.label_encoder = label_encoder

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        audio_path = find_audio_file(row["filename"])

        if audio_path is None:
            raise FileNotFoundError(f"Audio file not found: {row['filename']}")

        logmel = audio_to_logmel(audio_path)

        # Shape: [channels, mel_bins, time]
        x = torch.tensor(logmel).unsqueeze(0)

        label = self.label_encoder.transform([row[self.label_col]])[0]
        y = torch.tensor(label, dtype=torch.long)

        return x, y


class SmallCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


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

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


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

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val_split.csv")

    label_col = "primary_label"

    train_df = train_df.sample(
        n=min(MAX_TRAIN_SAMPLES, len(train_df)),
        random_state=SEED,
    ).reset_index(drop=True)

    # Validation can contain unseen classes if training sample is small
    seen_train_labels = set(train_df[label_col].unique())
    val_df = val_df[val_df[label_col].isin(seen_train_labels)]

    val_df = val_df.sample(
        n=min(MAX_VAL_SAMPLES, len(val_df)),
        random_state=SEED,
    ).reset_index(drop=True)

    print(f"Training samples used: {len(train_df)}")
    print(f"Validation samples used: {len(val_df)}")
    print(f"Training classes: {train_df[label_col].nunique()}")

    label_encoder = LabelEncoder()
    label_encoder.fit(train_df[label_col])

    num_classes = len(label_encoder.classes_)
    print(f"Number of classes used: {num_classes}")

    train_dataset = BirdAudioDataset(train_df, label_col, label_encoder)
    val_dataset = BirdAudioDataset(val_df, label_col, label_encoder)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = SmallCNN(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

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

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print("\nResults:")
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
        "experiment": "A2_cnn_original",
        "dataset": "Original",
        "model": "Small CNN on log-mel spectrograms",
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "num_classes": int(num_classes),
        "epochs": int(EPOCHS),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }

    results_path = RESULTS_DIR / "A2_cnn_original_results.json"
    report_path = RESULTS_DIR / "A2_cnn_original_classification_report.json"
    model_path = MODEL_DIR / "A2_cnn_original_model.pth"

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