"""
One-time setup script for BloodGuard AI.

Generates a synthetic blood-panel dataset (no real patient data exists for
this project), then trains and saves the three artifacts utils/anomaly_detector.py
loads at request time:

    models/scaler.pkl            StandardScaler fit on the synthetic dataset
    models/isolation_forest.pkl  IsolationForest fit on the synthetic dataset
    models/autoencoder.h5        Keras autoencoder fit on normal samples only
    models/meta.json             feature order + score-normalization stats

Run this once before starting app.py:
    python train_model.py
"""
import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from utils.reference_ranges import FEATURE_ORDER, REFERENCE_RANGES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")

N_NORMAL = 3000
N_ABNORMAL = 1200
RANDOM_SEED = 42

ENSEMBLE_WEIGHTS = {"isolation_forest": 0.5, "autoencoder": 0.5}


def _sample_normal_row(rng: np.random.Generator) -> dict:
    row = {}
    for key in FEATURE_ORDER:
        info = REFERENCE_RANGES[key]
        mid = (info["low"] + info["high"]) / 2
        std = (info["high"] - info["low"]) / 6
        value = rng.normal(mid, std)
        value = float(np.clip(value, info["low"] * 0.85, info["high"] * 1.15))
        row[key] = round(value, 2)
    return row


def _sample_abnormal_row(rng: np.random.Generator) -> dict:
    row = _sample_normal_row(rng)
    n_perturbed = rng.integers(1, 5)  # push 1-4 parameters out of range
    perturbed_keys = rng.choice(FEATURE_ORDER, size=n_perturbed, replace=False)

    for key in perturbed_keys:
        info = REFERENCE_RANGES[key]
        span = info["high"] - info["low"]
        direction = rng.choice(["low", "high"])
        magnitude = abs(rng.normal(span * 0.4, span * 0.25)) + span * 0.1
        if direction == "high":
            value = info["high"] + magnitude
        else:
            value = info["low"] - magnitude
        row[key] = round(float(max(value, 0.05)), 2)

    return row


def generate_synthetic_data(n_normal: int, n_abnormal: int, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [_sample_normal_row(rng) for _ in range(n_normal)]
    labels = [0] * n_normal
    rows += [_sample_abnormal_row(rng) for _ in range(n_abnormal)]
    labels += [1] * n_abnormal

    df = pd.DataFrame(rows, columns=FEATURE_ORDER)
    df["label"] = labels
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle


def build_autoencoder(n_features: int):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(4, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(n_features, activation="linear"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATASETS_DIR, exist_ok=True)

    print(f"Generating synthetic dataset: {N_NORMAL} normal + {N_ABNORMAL} abnormal samples...")
    df = generate_synthetic_data(N_NORMAL, N_ABNORMAL)
    csv_path = os.path.join(DATASETS_DIR, "synthetic_blood_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved dataset to {csv_path}")

    X = df[FEATURE_ORDER].values
    y = df["label"].values

    # Fit the scaler on normal rows only. Fitting it on the full (contaminated)
    # dataset would let the extreme abnormal values inflate each feature's std,
    # which shrinks the standardized deviation of abnormal points and masks the
    # very signal both models are supposed to detect.
    scaler = StandardScaler()
    scaler.fit(X[y == 0])
    X_scaled = scaler.transform(X)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    print("Training Isolation Forest...")
    contamination = N_ABNORMAL / (N_NORMAL + N_ABNORMAL)
    iso_forest = IsolationForest(
        n_estimators=200, contamination=contamination, random_state=RANDOM_SEED
    )
    iso_forest.fit(X_scaled)
    joblib.dump(iso_forest, os.path.join(MODELS_DIR, "isolation_forest.pkl"))

    if_raw = iso_forest.decision_function(X_scaled)
    if_scale = float(np.std(if_raw)) or 1.0

    print("Training Autoencoder on normal samples only...")
    import tensorflow as tf

    X_normal_scaled = X_scaled[y == 0]
    autoencoder = build_autoencoder(n_features=len(FEATURE_ORDER))
    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    autoencoder.fit(
        X_normal_scaled, X_normal_scaled,
        epochs=60, batch_size=32, validation_split=0.1,
        callbacks=[early_stop], verbose=2,
    )
    autoencoder.save(os.path.join(MODELS_DIR, "autoencoder.h5"))

    reconstruction = autoencoder.predict(X_normal_scaled, verbose=0)
    ae_errors_normal = np.mean(np.square(X_normal_scaled - reconstruction), axis=1)
    # Centering the anomaly-score sigmoid on the *median* normal error would put
    # 50% of normal samples above the midpoint by construction. Centering on the
    # 90th percentile instead means only the highest-error tail of normal data
    # scores above 0.5, matching how genuine outliers should stand out.
    p50 = float(np.median(ae_errors_normal))
    p90 = float(np.percentile(ae_errors_normal, 90))
    ae_mid = p90
    ae_scale = max(p90 - p50, 1e-6)

    # Score the full dataset to calibrate risk thresholds against where the
    # ensemble score actually lands, rather than guessing fixed constants.
    recon_all = autoencoder.predict(X_scaled, verbose=0)
    ae_errors_all = np.mean(np.square(X_scaled - recon_all), axis=1)
    ae_score = 1 / (1 + np.exp(-(ae_errors_all - ae_mid) / ae_scale))
    if_score = 1 / (1 + np.exp(if_raw / if_scale))
    ensemble_score = ENSEMBLE_WEIGHTS["isolation_forest"] * if_score + ENSEMBLE_WEIGHTS["autoencoder"] * ae_score

    # moderate = only the highest-scoring 5% of genuinely normal samples reach
    # this; high = only the highest-scoring 0.5% do. Both are derived from the
    # normal class's own score distribution rather than picked by hand.
    normal_scores = ensemble_score[y == 0]
    moderate_threshold = round(float(np.percentile(normal_scores, 95)), 3)
    high_threshold = round(float(np.percentile(normal_scores, 99.5)), 3)
    risk_thresholds = {"moderate": moderate_threshold, "high": high_threshold}

    meta = {
        "feature_order": FEATURE_ORDER,
        "if_scale": if_scale,
        "ae_mid": ae_mid,
        "ae_scale": ae_scale,
        "risk_thresholds": risk_thresholds,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(MODELS_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    predicted_abnormal = ensemble_score >= moderate_threshold
    accuracy = float(np.mean(predicted_abnormal == y.astype(bool)))
    auc = float(roc_auc_score(y, ensemble_score))

    print("\nTraining complete.")
    print(f"  Risk thresholds: moderate>={moderate_threshold}  high>={high_threshold}")
    print(f"  Ensemble ROC-AUC vs synthetic labels: {auc:.4f}")
    print(f"  Synthetic-label agreement with ensemble (sanity check only): {accuracy * 100:.1f}%")
    print(f"  Models saved to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
