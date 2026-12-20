"""
VisionMate Lite - Sign Language Model Training Script

Loads the .npy sequences you recorded with collect_data.py, trains an LSTM
model to recognize them, and saves everything main.py needs to run:
  model/best.keras
  model/actions.npy
  model/mean.npy
  model/std.npy

Run this AFTER collect_data.py has finished recording all your actions.

Setup (run once):
    pip install tensorflow scikit-learn numpy

Run:
    python train.py
"""

from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.utils import to_categorical

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "best.keras"
ACTIONS_PATH = MODEL_DIR / "actions.npy"
MEAN_PATH = MODEL_DIR / "mean.npy"
STD_PATH = MODEL_DIR / "std.npy"

EPOCHS = 150            # small dataset trains fast, early stopping will cut this short anyway
VALIDATION_SPLIT = 0.2  # 20% of recorded sequences held out to check real accuracy


def load_dataset():
    actions = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
    if not actions:
        raise RuntimeError(f"No action folders found in {DATA_DIR} - did you run collect_data.py first?")

    print(f"Found actions: {actions}")

    X = []
    y = []
    for action_idx, action in enumerate(actions):
        action_dir = DATA_DIR / action
        npy_files = sorted(action_dir.glob("*.npy"), key=lambda p: int(p.stem))
        print(f"  {action}: {len(npy_files)} sequences")
        for npy_file in npy_files:
            sequence = np.load(npy_file)
            X.append(sequence)
            y.append(action_idx)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    return X, y, actions


def build_model(sequence_length, feature_size, num_actions):
    model = Sequential([
        LSTM(64, return_sequences=True, activation="tanh", input_shape=(sequence_length, feature_size)),
        Dropout(0.3),
        LSTM(128, return_sequences=True, activation="tanh"),
        Dropout(0.3),
        LSTM(64, return_sequences=False, activation="tanh"),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(num_actions, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["categorical_accuracy"])
    return model


def main():
    X, y, actions = load_dataset()
    print(f"\nTotal sequences: {X.shape[0]}, sequence length: {X.shape[1]}, feature size: {X.shape[2]}")

    if X.shape[0] < 10:
        print("WARNING: very few sequences recorded - the model will likely be unreliable. "
              "Consider recording more with collect_data.py.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=VALIDATION_SPLIT, random_state=42, stratify=y
    )

    # Normalize using TRAINING data stats only (avoids leaking validation info)
    mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0)
    std = np.where(std == 0, 1.0, std)

    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std

    y_train_cat = to_categorical(y_train, num_classes=len(actions))
    y_val_cat = to_categorical(y_val, num_classes=len(actions))

    model = build_model(X.shape[1], X.shape[2], len(actions))
    model.summary()

    checkpoint = ModelCheckpoint(str(MODEL_PATH), monitor="val_categorical_accuracy",
                                  save_best_only=True, mode="max", verbose=1)
    early_stop = EarlyStopping(monitor="val_categorical_accuracy", patience=30,
                               restore_best_weights=True, mode="max")

    model.fit(
        X_train_norm, y_train_cat,
        validation_data=(X_val_norm, y_val_cat),
        epochs=EPOCHS,
        batch_size=8,
        callbacks=[checkpoint, early_stop],
        verbose=1,
    )

    # Save everything main.py needs
    np.save(ACTIONS_PATH, np.array(actions))
    np.save(MEAN_PATH, mean)
    np.save(STD_PATH, std)

    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved actions to {ACTIONS_PATH}")
    print(f"Saved mean/std to {MEAN_PATH} / {STD_PATH}")
    print("\nDone! You can now run main.py to test live recognition.")


if __name__ == "__main__":
    main()
