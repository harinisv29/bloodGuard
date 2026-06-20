"""
Single source of truth for every blood biomarker BloodGuard AI understands:
clinical reference range, unit, category, and the text aliases OCR output
may use for that parameter. Every other module (feature extraction,
preprocessing, training, reporting) imports from here so the parameter
list never drifts between pipeline stages.
"""

# Order here defines FEATURE_ORDER, which the scaler / models are trained on.
REFERENCE_RANGES = {
    # ---- Complete Blood Count (CBC) ----
    "Hemoglobin": {
        "label": "Hemoglobin", "unit": "g/dL", "low": 12.0, "high": 16.5,
        "category": "CBC", "aliases": ["hemoglobin", "haemoglobin", "hgb", "hb"],
    },
    "WBC": {
        "label": "WBC Count", "unit": "x10³/µL", "low": 4.0, "high": 11.0,
        "category": "CBC", "aliases": ["wbc", "white blood cell", "total leucocyte", "tlc", "leukocyte"],
    },
    "RBC": {
        "label": "RBC Count", "unit": "x10⁶/µL", "low": 4.2, "high": 5.9,
        "category": "CBC", "aliases": ["rbc", "red blood cell", "erythrocyte"],
    },
    "Platelets": {
        "label": "Platelets", "unit": "x10³/µL", "low": 150, "high": 450,
        "category": "CBC", "aliases": ["platelet", "plt"],
    },
    "Hematocrit": {
        "label": "Hematocrit", "unit": "%", "low": 36, "high": 50,
        "category": "CBC", "aliases": ["hematocrit", "haematocrit", "hct", "pcv", "packed cell volume"],
    },
    "MCV": {
        "label": "MCV", "unit": "fL", "low": 80, "high": 100,
        "category": "CBC", "aliases": ["mcv", "mean corpuscular volume"],
    },
    "MCH": {
        "label": "MCH", "unit": "pg", "low": 27, "high": 33,
        "category": "CBC", "aliases": ["mch"],
    },
    "MCHC": {
        "label": "MCHC", "unit": "g/dL", "low": 32, "high": 36,
        "category": "CBC", "aliases": ["mchc"],
    },

    # ---- Diabetes panel ----
    "Glucose": {
        "label": "Glucose (Fasting)", "unit": "mg/dL", "low": 70, "high": 99,
        "category": "Diabetes", "aliases": ["glucose", "blood sugar", "fbs", "fasting blood sugar"],
    },
    "HbA1c": {
        "label": "HbA1c", "unit": "%", "low": 4.0, "high": 5.6,
        "category": "Diabetes", "aliases": ["hba1c", "glycated hemoglobin", "glycosylated hemoglobin"],
    },

    # ---- Kidney panel ----
    "Creatinine": {
        "label": "Creatinine", "unit": "mg/dL", "low": 0.6, "high": 1.3,
        "category": "Kidney", "aliases": ["creatinine"],
    },
    "Urea": {
        "label": "Urea", "unit": "mg/dL", "low": 7, "high": 20,
        "category": "Kidney", "aliases": ["urea", "blood urea", "bun"],
    },
    "Sodium": {
        "label": "Sodium", "unit": "mmol/L", "low": 135, "high": 145,
        "category": "Kidney", "aliases": ["sodium"],
    },
    "Potassium": {
        "label": "Potassium", "unit": "mmol/L", "low": 3.5, "high": 5.1,
        "category": "Kidney", "aliases": ["potassium"],
    },

    # ---- Liver panel ----
    "SGOT": {
        "label": "SGOT (AST)", "unit": "U/L", "low": 5, "high": 40,
        "category": "Liver", "aliases": ["sgot", "ast", "aspartate aminotransferase"],
    },
    "SGPT": {
        "label": "SGPT (ALT)", "unit": "U/L", "low": 7, "high": 56,
        "category": "Liver", "aliases": ["sgpt", "alt", "alanine aminotransferase"],
    },
    "Bilirubin": {
        "label": "Total Bilirubin", "unit": "mg/dL", "low": 0.1, "high": 1.2,
        "category": "Liver", "aliases": ["bilirubin"],
    },
    "Albumin": {
        "label": "Albumin", "unit": "g/dL", "low": 3.5, "high": 5.5,
        "category": "Liver", "aliases": ["albumin"],
    },

    # ---- Lipid profile ----
    "Cholesterol": {
        "label": "Total Cholesterol", "unit": "mg/dL", "low": 125, "high": 200,
        "category": "Lipid", "aliases": ["total cholesterol", "cholesterol"],
    },
    "HDL": {
        "label": "HDL Cholesterol", "unit": "mg/dL", "low": 40, "high": 60,
        "category": "Lipid", "aliases": ["hdl"],
    },
    "LDL": {
        "label": "LDL Cholesterol", "unit": "mg/dL", "low": 0, "high": 100,
        "category": "Lipid", "aliases": ["ldl"],
    },
    "Triglycerides": {
        "label": "Triglycerides", "unit": "mg/dL", "low": 0, "high": 150,
        "category": "Lipid", "aliases": ["triglyceride"],
    },
}

# Fixed column order used everywhere a model expects a numeric vector.
FEATURE_ORDER = list(REFERENCE_RANGES.keys())

CATEGORIES = ["CBC", "Diabetes", "Kidney", "Liver", "Lipid"]


def reference_midpoint(key: str) -> float:
    """Clinically 'normal' value used to impute a parameter OCR couldn't find."""
    rng = REFERENCE_RANGES[key]
    return round((rng["low"] + rng["high"]) / 2, 2)


def classify_value(key: str, value: float) -> str:
    """Return 'Low', 'High' or 'Normal' for a parameter value against its reference range."""
    rng = REFERENCE_RANGES[key]
    if value < rng["low"]:
        return "Low"
    if value > rng["high"]:
        return "High"
    return "Normal"
