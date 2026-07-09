"""
model.py
--------
CNN + LSTM architecture for speech emotion recognition from MFCC features.

Input shape: (n_mfcc, n_frames, 1)  -- treated like a single-channel "image"
for the CNN feature extractor, then reshaped into a sequence for the LSTM
to model temporal dynamics across frames.
"""

from tensorflow.keras import layers, models


def build_cnn_lstm_model(input_shape, num_classes: int):
    """
    input_shape: tuple (n_mfcc, n_frames, 1)
    num_classes: number of emotion classes
    """
    inputs = layers.Input(shape=input_shape)

    # --- CNN feature extractor ---
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # --- Reshape CNN output into a sequence for the LSTM ---
    shape = x.shape  # (batch, freq, time, channels)
    x = layers.Reshape((shape[2], shape[1] * shape[3]))(x)  # (batch, time, features)

    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.LSTM(64)(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="cnn_lstm_emotion_recognizer")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_simple_cnn_model(input_shape, num_classes: int):
    """A lighter, CNN-only alternative if LSTM training is too slow on CPU."""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ], name="cnn_emotion_recognizer")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
