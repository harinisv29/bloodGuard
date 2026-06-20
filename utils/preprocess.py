"""
Turns the dict of OCR-extracted parameters into the fixed-order numeric
feature vector the ML models expect, imputing any biomarker OCR couldn't
find with its clinical reference midpoint.
"""
import numpy as np

from utils.reference_ranges import FEATURE_ORDER, reference_midpoint


def build_feature_vector(extracted: dict):
    """
    Returns (vector, imputed_keys):
      vector       -> np.ndarray shape (1, len(FEATURE_ORDER)), ready for scaler.transform
      imputed_keys -> list of parameter keys that were missing from OCR and
                      defaulted to their reference midpoint (surfaced in the
                      UI so users know which fields weren't actually read).
    """
    values = []
    imputed_keys = []

    for key in FEATURE_ORDER:
        if key in extracted and extracted[key] is not None:
            values.append(float(extracted[key]))
        else:
            values.append(reference_midpoint(key))
            imputed_keys.append(key)

    vector = np.array(values, dtype=np.float64).reshape(1, -1)
    return vector, imputed_keys
