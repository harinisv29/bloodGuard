# BloodGuard AI

BloodGuard AI is a Flask web app that screens blood test reports for abnormalities. Upload a lab report (PDF, JPG, or PNG) and it extracts the biomarker values via OCR, scores them with a hybrid Isolation Forest + Autoencoder ensemble, classifies an overall risk level, and presents the results on a dashboard with an AI-written summary and a downloadable PDF report.

> BloodGuard AI is a screening aid, not a diagnostic tool. It does not replace professional medical advice.

## Features

- Drag-and-drop upload for PDF, JPG and PNG lab reports
- OCR extraction (EasyOCR) of 22 biomarkers across 5 panels
- Isolation Forest + Autoencoder ensemble anomaly scoring
- Risk classification: Normal / Moderate Risk / High Risk, with a confidence score
- AI-generated medical summary (Gemini API, with a rule-based fallback if no key is configured)
- Abnormal-parameter highlighting against clinical reference ranges
- Downloadable PDF report (ReportLab) and a printable full-report view

## Biomarkers covered

| Panel     | Parameters |
|-----------|------------|
| CBC       | Hemoglobin, WBC, RBC, Platelets, Hematocrit, MCV, MCH, MCHC |
| Diabetes  | Glucose, HbA1c |
| Kidney    | Creatinine, Urea, Sodium, Potassium |
| Liver     | SGOT, SGPT, Bilirubin, Albumin |
| Lipid     | Cholesterol, HDL, LDL, Triglycerides |

## Tech stack

- **Backend:** Flask
- **OCR:** EasyOCR, OpenCV (preprocessing), pdf2image + Poppler (PDF rasterization)
- **ML:** Scikit-learn (Isolation Forest, StandardScaler), TensorFlow/Keras (Autoencoder)
- **AI summary:** Google Gemini API
- **PDF report:** ReportLab
- **Frontend:** HTML, CSS, vanilla JavaScript

## Project structure

```
BloodGuard/
├── app.py                     # Flask routes and request pipeline
├── train_model.py             # One-time: generates synthetic data, trains models
├── requirements.txt
├── .env                       # Local secrets (GEMINI_API_KEY) - not committed
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── uploads/               # Uploaded reports + result snapshots (not committed)
├── templates/
│   ├── index.html             # Upload page
│   ├── loading.html           # Analysis progress screen
│   ├── result.html            # Results dashboard
│   └── report.html            # Printable full report
├── models/                    # Trained model artifacts (generated, not committed)
│   ├── scaler.pkl
│   ├── isolation_forest.pkl
│   ├── autoencoder.h5
│   └── meta.json
├── datasets/                  # Synthetic training dataset (generated, not committed)
└── utils/
    ├── reference_ranges.py    # Biomarker reference ranges + aliases (single source of truth)
    ├── ocr.py                 # PDF/image -> text lines
    ├── feature_extractor.py   # Text lines -> {parameter: value}
    ├── preprocess.py          # Missing-value imputation, feature vector
    ├── anomaly_detector.py    # Ensemble scoring + risk classification
    └── report_generator.py    # AI summary + PDF generation
```

## Setup

### 1. Create a virtual environment and install dependencies

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Use Python 3.11 or 3.12 — TensorFlow and several other dependencies don't yet ship Windows wheels for newer Python versions.

### 2. Install Poppler (required for PDF uploads)

```
winget install --id oschwartz10612.Poppler -e
```

JPG/PNG uploads work without this; only PDF uploads need it.

### 3. Configure the AI summary (optional)

Copy `.env.example` to `.env` and paste a Gemini API key:

```
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-2.0-flash
```

Get a key at https://aistudio.google.com/apikey. If this is left as the placeholder or the API call fails, the app automatically falls back to a deterministic rule-based summary — no key is strictly required to run the app.

### 4. Train the models (one-time)

No real blood-test dataset exists for this project, so this generates a synthetic one and trains on it:

```
python train_model.py
```

This creates `datasets/synthetic_blood_data.csv` and saves `scaler.pkl`, `isolation_forest.pkl`, `autoencoder.h5`, and `meta.json` into `models/`.

### 5. Run the app

```
python app.py
```

Open `http://127.0.0.1:5000`. The first request after startup includes a one-time model warmup (~20-30s for EasyOCR + TensorFlow); subsequent analyses typically take a few seconds.

## Workflow

1. **Upload** — user drops a file on `/`; it's saved to `static/uploads/<report_id>.<ext>`.
2. **OCR** — PDFs are rasterized via Poppler; images go through OpenCV denoising/thresholding; EasyOCR reads the text and reconstructs table rows from text-box positions.
3. **Feature extraction** — alias/regex matching maps OCR text to the 22 known biomarkers.
4. **Preprocessing** — builds a fixed-order feature vector; any biomarker OCR couldn't find is imputed with its clinical reference midpoint.
5. **Anomaly scoring** — StandardScaler normalizes the vector; Isolation Forest and the Autoencoder each produce a 0-1 anomaly score, combined into an ensemble score and mapped to a risk level via calibrated thresholds.
6. **AI summary** — Gemini (or the rule-based fallback) writes a plain-language summary from the risk level, scores, and abnormal parameters.
7. **Results** — dashboard shows the risk card, confidence, anomaly meter, individual/ensemble scores, abnormal-parameters table, and AI summary, with options to view the full printable report or download a PDF.

## Disclaimer

This project uses a synthetic dataset (no real patient data exists for it) and is intended for demonstration/educational purposes. It is not a certified medical device and should not be used for actual clinical decision-making.
