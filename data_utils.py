"""
data_utils.py
-------------
Utilities for loading speech-emotion datasets.

Supports:
  1. Real datasets: RAVDESS, TESS, EMO-DB (or any folder of .wav files whose
     filenames/subfolders encode an emotion label).
  2. A synthetic fallback so the full pipeline (extraction -> training ->
     evaluation) can be demonstrated without downloading anything.

--------------------------------------------------------------------------
Using a REAL dataset
--------------------------------------------------------------------------
RAVDESS filenames look like: 03-01-06-01-02-01-12.wav
The 3rd number is the emotion code:
  01=neutral 02=calm 03=happy 04=sad 05=angry 06=fearful 07=disgust 08=surprised

Download RAVDESS/TESS/EMO-DB yourself (licensing requires manual download),
place the .wav files under `data/raw_audio/`, and call
`build_ravdess_dataframe("data/raw_audio")` from train.py instead of the
synthetic generator.
--------------------------------------------------------------------------
"""

import os
import glob
import numpy as np
import pandas as pd

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

RAVDESS_CODE_MAP = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}


def build_ravdess_dataframe(root_dir: str) -> pd.DataFrame:
    """Scan a directory of RAVDESS-style .wav files and build a (filepath, emotion) dataframe."""
    rows = []
    for wav_path in glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True):
        fname = os.path.basename(wav_path)
        parts = fname.replace(".wav", "").split("-")
        if len(parts) >= 3 and parts[2] in RAVDESS_CODE_MAP:
            rows.append({"filepath": wav_path, "emotion": RAVDESS_CODE_MAP[parts[2]]})
    if not rows:
        raise FileNotFoundError(
            f"No RAVDESS-style .wav files found under {root_dir}. "
            "Check the folder path and filename format."
        )
    return pd.DataFrame(rows)


def generate_synthetic_mfcc_dataset(n_samples_per_class: int = 150,
                                     n_mfcc: int = 40,
                                     n_frames: int = 130,
                                     random_state: int = 42):
    """
    Generates synthetic MFCC-like feature tensors with class-dependent statistics,
    standing in for real extracted audio features. Shape: (N, n_mfcc, n_frames).

    This lets the CNN/LSTM architecture, training loop, and evaluation metrics
    be fully exercised without needing real audio files.
    """
    rng = np.random.default_rng(random_state)
    X, y = [], []

    for class_idx, emotion in enumerate(EMOTIONS):
        # Give each emotion a distinct mean/variance "signature" across MFCC bands
        base_mean = rng.uniform(-20, 20, n_mfcc).reshape(-1, 1)
        base_std = rng.uniform(3, 10, n_mfcc).reshape(-1, 1)

        for _ in range(n_samples_per_class):
            sample = base_mean + base_std * rng.standard_normal((n_mfcc, n_frames))
            # Add a bit of temporal smoothness (real MFCCs are smooth over time)
            sample = np.apply_along_axis(
                lambda a: np.convolve(a, np.ones(3) / 3, mode="same"), axis=1, arr=sample
            )
            X.append(sample)
            y.append(class_idx)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    # Shuffle
    idx = rng.permutation(len(X))
    return X[idx], y[idx]
