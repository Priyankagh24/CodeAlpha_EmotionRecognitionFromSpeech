# Task 2: Emotion Recognition from Speech

Recognizes human emotions (happy, sad, angry, neutral, calm, fearful, disgust,
surprised) from speech audio using MFCC features and a CNN(+LSTM) deep
learning model.

## Project Structure
```
task2_emotion_recognition/
├── data_utils.py           # Dataset loading (RAVDESS parser + synthetic fallback)
├── feature_extraction.py   # MFCC extraction with librosa
├── model.py                # CNN and CNN+LSTM architectures
├── train.py                # Training + evaluation
├── predict.py               # Predict emotion for a single .wav file
├── requirements.txt
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
```

## Using a Real Dataset (RAVDESS / TESS / EMO-DB)
These datasets require manual download due to licensing:
- **RAVDESS**: https://zenodo.org/record/1188976
- **TESS**: https://tspace.library.utoronto.ca/handle/1807/24487
- **EMO-DB**: http://emodb.bilderbar.info/

1. Download and place the `.wav` files under `data/raw_audio/`.
2. RAVDESS filenames encode emotion in the 3rd hyphen-separated field
   (e.g. `03-01-06-01-02-01-12.wav` → `06` = fearful). `data_utils.py`
   parses this automatically via `build_ravdess_dataframe()`.
3. For TESS/EMO-DB, adjust the label-parsing logic in `data_utils.py`
   to match their filename conventions.
4. Train on the real data:
   ```bash
   python train.py --real --arch cnn_lstm --epochs 30
   ```

## Quick Demo (No Dataset Needed)
Without `--real`, `train.py` generates a synthetic MFCC dataset with
class-distinct statistical signatures, so you can verify the full
pipeline (extraction → model → training → evaluation) immediately:
```bash
python train.py --arch cnn --epochs 15
```

## Model Architectures
- `build_simple_cnn_model`: Faster, CNN-only — good for CPU / quick iteration.
- `build_cnn_lstm_model`: CNN feature extractor + LSTM to model temporal
  dynamics across audio frames — typically higher accuracy on real speech.

Select with `--arch cnn` or `--arch cnn_lstm`.

## Output
- Trained model saved to `emotion_model.keras`
- Classification report (precision/recall/F1 per emotion) and confusion matrix
  printed to console
- Training curves saved to `training_curves.png`

## Predicting on New Audio
```bash
python predict.py path/to/your_clip.wav
```

## Notes on Real-World Performance
The synthetic data is only for pipeline verification — real accuracy depends
entirely on training on genuine emotional speech data (RAVDESS/TESS/EMO-DB or
your own labeled corpus). Expect to tune `n_mfcc`, `max_pad_frames`, batch
size, and epochs once real data is in place, and consider data augmentation
(pitch shift, time stretch, noise injection) for better generalization.
