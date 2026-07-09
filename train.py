"""
train.py
--------
Trains the CNN+LSTM emotion recognizer.

By default, uses a SYNTHETIC MFCC dataset (see data_utils.py) so the whole
pipeline runs immediately without any external audio dataset.

To train on a REAL dataset (RAVDESS/TESS/EMO-DB):
    1. Download the dataset yourself (licensing requires manual download).
    2. Place .wav files under data/raw_audio/ (RAVDESS filename format expected,
       e.g. 03-01-06-01-02-01-12.wav -- see data_utils.py docstring).
    3. Run:  python train.py --real
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from data_utils import EMOTIONS, generate_synthetic_mfcc_dataset, build_ravdess_dataframe
from feature_extraction import extract_features_for_dataframe
from model import build_cnn_lstm_model, build_simple_cnn_model

MODEL_PATH = "emotion_model.keras"


def load_data(use_real: bool):
    if use_real:
        print("Loading real dataset from data/raw_audio ...")
        df = build_ravdess_dataframe("data/raw_audio")
        X, y = extract_features_for_dataframe(df)
    else:
        print("No --real flag passed -> generating synthetic MFCC dataset for demo/testing.")
        X, y = generate_synthetic_mfcc_dataset(n_samples_per_class=150)
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="Train on real audio data in data/raw_audio")
    parser.add_argument("--arch", choices=["cnn_lstm", "cnn"], default="cnn",
                         help="Model architecture ('cnn' is much faster on CPU)")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    X, y = load_data(args.real)

    # Normalize features
    X = (X - X.mean()) / (X.std() + 1e-8)
    X = X[..., np.newaxis]  # add channel dimension -> (N, n_mfcc, n_frames, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    input_shape = X.shape[1:]
    num_classes = len(EMOTIONS)

    if args.arch == "cnn_lstm":
        model = build_cnn_lstm_model(input_shape, num_classes)
    else:
        model = build_simple_cnn_model(input_shape, num_classes)

    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=args.epochs,
        batch_size=16,
        verbose=2,
    )

    # --- Evaluation ---
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=EMOTIONS, digits=3))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f}  |  Test Loss: {test_loss:.4f}")

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    # Plot training curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="val")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.title("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_curves.png")
    print("Training curves saved to training_curves.png")


if __name__ == "__main__":
    main()
