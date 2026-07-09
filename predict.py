"""
predict.py
----------
Loads the trained model and predicts the emotion for a given .wav file.

Usage:
    python predict.py path/to/audio.wav
"""

import sys
import numpy as np
from tensorflow import keras

from data_utils import EMOTIONS
from feature_extraction import extract_mfcc

MODEL_PATH = "emotion_model.keras"


def predict_emotion(filepath: str):
    model = keras.models.load_model(MODEL_PATH)
    mfcc = extract_mfcc(filepath)
    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
    mfcc = mfcc[np.newaxis, ..., np.newaxis]  # (1, n_mfcc, n_frames, 1)

    probs = model.predict(mfcc)[0]
    predicted_idx = np.argmax(probs)

    print(f"Predicted emotion: {EMOTIONS[predicted_idx]}  ({probs[predicted_idx]:.2%} confidence)")
    print("\nAll class probabilities:")
    for emotion, p in sorted(zip(EMOTIONS, probs), key=lambda x: -x[1]):
        print(f"  {emotion:>10}: {p:.2%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path/to/audio.wav")
        sys.exit(1)
    predict_emotion(sys.argv[1])
