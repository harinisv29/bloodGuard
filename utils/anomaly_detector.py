"""
Loads the trained Isolation Forest, StandardScaler and Autoencoder produced
by train_model.py, and combines them into a single ensemble anomaly score.

Score convention used throughout this module: 0.0 = perfectly normal,
1.0 = maximally anomalous.
"""
import json
import os

import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

_scaler = None
_isolation_forest = None
_autoencoder = None
_meta = None


class ModelsNotTrainedError(RuntimeError):
    """Raised when models/*.pkl, autoencoder.h5 or meta.json are missing."""


def _models_exist() -> bool:
    required = ["scaler.pkl", "isolation_forest.pkl", "autoencoder.h5", "meta.json"]
    return all(os.path.exists(os.path.join(MODELS_DIR, name)) for name in required)


def _load_models():
    global _scaler, _isolation_forest, _autoencoder, _meta
    if _scaler is not None:
        return

    if not _models_exist():
        raise ModelsNotTrainedError(
            "Model files were not found in /models. Run `python train_model.py` "
            "once to generate the synthetic dataset and train the models."
        )

    import tensorflow as tf

    _scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    _isolation_forest = joblib.load(os.path.join(MODELS_DIR, "isolation_forest.pkl"))
    # compile=False: only .predict() is ever needed at inference time, and
    # loading the optimizer/loss config back out of a legacy HDF5 file hits a
    # Keras 3 deserialization bug ("Could not deserialize 'keras.metrics.mse'").
    _autoencoder = tf.keras.models.load_model(
        os.path.join(MODELS_DIR, "autoencoder.h5"), compile=False
    )
    with open(os.path.join(MODELS_DIR, "meta.json")) as f:
        _meta = json.load(f)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def classify_risk(ensemble_score: float, thresholds: dict) -> str:
    if ensemble_score >= thresholds["high"]:
        return "High Risk"
    if ensemble_score >= thresholds["moderate"]:
        return "Moderate Risk"
    return "Normal"


def analyze(feature_vector: np.ndarray) -> dict:
    """
    feature_vector: np.ndarray shape (1, n_features) in utils.reference_ranges.FEATURE_ORDER.

    Returns a dict with isolation_forest_score, autoencoder_score, ensemble_score
    (all 0-1, higher = more anomalous), risk_level, and confidence_percent.
    """
    _load_models()

    scaled = _scaler.transform(feature_vector)

    # IsolationForest.decision_function: positive = inlier, negative = outlier.
    # A sigmoid centered on that natural 0 boundary maps it smoothly to (0, 1)
    # anomaly space without needing hard-coded min/max clipping.
    if_raw = _isolation_forest.decision_function(scaled)[0]
    if_score = float(_sigmoid(-if_raw / _meta["if_scale"]))

    reconstruction = _autoencoder.predict(scaled, verbose=0)
    ae_raw = float(np.mean(np.square(scaled - reconstruction)))
    ae_score = float(_sigmoid((ae_raw - _meta["ae_mid"]) / _meta["ae_scale"]))

    weights = _meta["ensemble_weights"]
    ensemble_score = (
        weights["isolation_forest"] * if_score + weights["autoencoder"] * ae_score
    )

    risk_level = classify_risk(ensemble_score, _meta["risk_thresholds"])

    agreement = 1 - abs(if_score - ae_score)
    decisiveness = abs(ensemble_score - 0.5) * 2
    confidence_percent = round(float(np.clip((0.6 * agreement + 0.4 * decisiveness) * 100, 55, 99)), 1)

    return {
        "isolation_forest_score": round(if_score, 4),
        "autoencoder_score": round(ae_score, 4),
        "ensemble_score": round(ensemble_score, 4),
        "risk_level": risk_level,
        "confidence_percent": confidence_percent,
    }


def warmup() -> bool:
    """
    Loads the models and runs one throwaway prediction now, so the several
    seconds of TensorFlow/sklearn model loading happen at server startup
    instead of during a user's first analysis request. Returns False
    (without raising) if the models haven't been trained yet.
    """
    try:
        _load_models()
    except ModelsNotTrainedError:
        return False
    analyze(np.zeros((1, len(_meta["feature_order"]))))
    return True
