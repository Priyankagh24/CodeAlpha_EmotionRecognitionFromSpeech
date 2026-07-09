"""
feature_extraction.py
----------------------
Extracts MFCC (Mel-Frequency Cepstral Coefficient) features from real .wav
audio files using librosa. Used when training on a real dataset
(RAVDESS / TESS / EMO-DB) rather than the synthetic fallback.
"""

import numpy as np
import librosa


def extract_mfcc(filepath: str, n_mfcc: int = 40, max_pad_frames: int = 130,
                  sr: int = 22050, duration: float = 3.0) -> np.ndarray:
    """
    Loads an audio file and extracts a fixed-size MFCC matrix of shape
    (n_mfcc, max_pad_frames), padding or truncating as needed so all
    samples have identical dimensions for batching.
    """
    signal, sample_rate = librosa.load(filepath, sr=sr, duration=duration)

    mfcc = librosa.feature.mfcc(y=signal, sr=sample_rate, n_mfcc=n_mfcc)

    if mfcc.shape[1] < max_pad_frames:
        pad_width = max_pad_frames - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode="constant")
    else:
        mfcc = mfcc[:, :max_pad_frames]

    return mfcc.astype(np.float32)


def extract_features_for_dataframe(df, n_mfcc: int = 40, max_pad_frames: int = 130):
    """
    Given a dataframe with a 'filepath' column (see data_utils.build_ravdess_dataframe),
    extracts MFCC features for every file. Returns (X, y) as numpy arrays, where
    y is the integer-encoded emotion label.
    """
    from data_utils import EMOTIONS

    label_to_idx = {label: i for i, label in enumerate(EMOTIONS)}

    X, y = [], []
    for _, row in df.iterrows():
        try:
            mfcc = extract_mfcc(row["filepath"], n_mfcc=n_mfcc, max_pad_frames=max_pad_frames)
            X.append(mfcc)
            y.append(label_to_idx[row["emotion"]])
        except Exception as e:
            print(f"Skipping {row['filepath']}: {e}")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)
