"""
BloodGuard AI - Flask application entry point.

Pipeline per report: OCR -> feature extraction -> preprocessing (impute
missing values) -> Isolation Forest + Autoencoder ensemble scoring -> AI
summary + abnormal-parameter highlighting -> dashboard / PDF report.

Routes are split across the upload -> loading -> result flow so the
(several-second) OCR + ML pipeline runs behind a loading screen instead of
blocking the upload request itself.
"""
import json
import logging
import os
import re
import traceback
import uuid
from datetime import datetime

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from utils import feature_extractor, ocr, preprocess, report_generator
from utils.anomaly_detector import ModelsNotTrainedError, analyze
from utils.anomaly_detector import warmup as warmup_ml_models
from utils.reference_ranges import FEATURE_ORDER, REFERENCE_RANGES

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXTENSIONS = {"pdf", "jpg", "jpeg", "png"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB
REPORT_ID_RE = re.compile(r"^[0-9a-f]{32}$")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "bloodguard-dev-secret")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bloodguard")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def valid_report_id(report_id: str) -> bool:
    return bool(REPORT_ID_RE.match(report_id))


def upload_path(report_id: str, ext: str) -> str:
    return os.path.join(UPLOAD_FOLDER, f"{report_id}.{ext}")


def snapshot_path(report_id: str) -> str:
    return os.path.join(UPLOAD_FOLDER, f"{report_id}.json")


def pdf_path(report_id: str) -> str:
    # Suffixed so this never collides with an uploaded source file that was
    # itself a PDF (upload_path(report_id, "pdf") would be the same name otherwise).
    return os.path.join(UPLOAD_FOLDER, f"{report_id}_report.pdf")


def find_uploaded_file(report_id: str):
    for ext in ALLOWED_EXTENSIONS:
        path = upload_path(report_id, ext)
        if os.path.exists(path):
            return path
    return None


def save_snapshot(report_id: str, data: dict) -> None:
    with open(snapshot_path(report_id), "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_snapshot(report_id: str):
    path = snapshot_path(report_id)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_report_record(report_id: str, filepath: str, original_filename: str) -> dict:
    """Runs the full OCR -> feature extraction -> ensemble scoring -> summary pipeline."""
    lines = ocr.extract_text_lines(filepath)
    extracted = feature_extractor.extract_parameters(lines)

    if not extracted:
        raise ValueError(
            "Could not detect any recognizable blood parameters in this report. "
            "Try a clearer photo/scan, or a different file."
        )

    vector, imputed_keys = preprocess.build_feature_vector(extracted)
    scores = analyze(vector)

    parameters = []
    for idx, key in enumerate(FEATURE_ORDER):
        info = REFERENCE_RANGES[key]
        value = round(float(vector[0][idx]), 2)
        status = "Normal"
        if value < info["low"]:
            status = "Low"
        elif value > info["high"]:
            status = "High"
        parameters.append({
            "key": key, "label": info["label"], "unit": info["unit"],
            "category": info["category"], "value": value,
            "low": info["low"], "high": info["high"], "status": status,
            "imputed": key in imputed_keys,
        })

    abnormal_parameters = [p for p in parameters if p["status"] != "Normal"]

    ai_summary = report_generator.generate_ai_summary(
        scores["risk_level"], abnormal_parameters, scores, imputed_keys
    )

    return {
        "report_id": report_id,
        "filename": original_filename,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "parameters": parameters,
        "abnormal_parameters": abnormal_parameters,
        "imputed_keys": imputed_keys,
        "scores": scores,
        "ai_summary": ai_summary,
    }


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "report" not in request.files:
        return jsonify({"error": "No file was uploaded."}), 400

    file = request.files["report"]
    if file.filename == "":
        return jsonify({"error": "No file was selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Please upload a PDF, JPG or PNG."}), 400

    report_id = uuid.uuid4().hex
    ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    file.save(upload_path(report_id, ext))

    return jsonify({"report_id": report_id, "filename": secure_filename(file.filename)})


@app.route("/loading/<report_id>")
def loading(report_id):
    if not valid_report_id(report_id) or find_uploaded_file(report_id) is None:
        return render_template("index.html", error="Report not found. Please upload again."), 404
    return render_template("loading.html", report_id=report_id)


@app.route("/process/<report_id>", methods=["POST"])
def process(report_id):
    if not valid_report_id(report_id):
        return jsonify({"error": "Invalid report reference."}), 400

    filepath = find_uploaded_file(report_id)
    if filepath is None:
        return jsonify({"error": "Uploaded file not found. Please upload again."}), 404

    original_filename = request.json.get("filename", os.path.basename(filepath)) if request.is_json else os.path.basename(filepath)

    try:
        record = build_report_record(report_id, filepath, original_filename)
        save_snapshot(report_id, record)
        return jsonify({"redirect": f"/result/{report_id}"})
    except ModelsNotTrainedError as exc:
        logger.warning("Models not trained: %s", exc)
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception:
        logger.error("Unexpected error processing report %s:\n%s", report_id, traceback.format_exc())
        return jsonify({"error": "Something went wrong while analyzing this report. Please try again."}), 500


@app.route("/result/<report_id>")
def result(report_id):
    if not valid_report_id(report_id):
        return render_template("index.html", error="Invalid report reference."), 400

    record = load_snapshot(report_id)
    if record is None:
        return render_template("index.html", error="Report not found or has expired. Please upload again."), 404

    return render_template("result.html", report=record)


@app.route("/report/<report_id>")
def report_view(report_id):
    if not valid_report_id(report_id):
        return render_template("index.html", error="Invalid report reference."), 400

    record = load_snapshot(report_id)
    if record is None:
        return render_template("index.html", error="Report not found or has expired. Please upload again."), 404

    return render_template("report.html", report=record)


@app.route("/download/<report_id>")
def download(report_id):
    if not valid_report_id(report_id):
        return jsonify({"error": "Invalid report reference."}), 400

    record = load_snapshot(report_id)
    if record is None:
        return jsonify({"error": "Report not found or has expired."}), 404

    output_path = pdf_path(report_id)
    if not os.path.exists(output_path):
        report_generator.generate_pdf(record, output_path)

    return send_file(
        output_path, as_attachment=True,
        download_name=f"BloodGuardAI_Report_{report_id[:8]}.pdf",
    )


# --------------------------------------------------------------------------
# Error handlers
# --------------------------------------------------------------------------
@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_exc):
    if request.path.startswith(("/upload", "/process")):
        return jsonify({"error": "File is too large. Maximum upload size is 10 MB."}), 413
    return render_template("index.html", error="File is too large. Maximum upload size is 10 MB."), 413


@app.errorhandler(404)
def handle_not_found(_exc):
    if request.path.startswith("/api"):
        return jsonify({"error": "Not found."}), 404
    return render_template("index.html", error="Page not found."), 404


@app.errorhandler(500)
def handle_server_error(exc):
    logger.error("Unhandled server error:\n%s", traceback.format_exc())
    if request.accept_mimetypes.accept_json:
        return jsonify({"error": "An unexpected server error occurred."}), 500
    return render_template("index.html", error="An unexpected server error occurred."), 500


if __name__ == "__main__":
    USE_DEBUG = True

    # With the reloader on, Werkzeug re-executes this whole script in a
    # worker subprocess with WERKZEUG_RUN_MAIN set; the original process just
    # watches files and never serves requests. Warm up only in the process
    # that will actually serve them, so the ~20s EasyOCR model load (plus
    # the TensorFlow load) doesn't happen twice. Note: app.debug isn't True
    # yet at this point (app.run() below is what sets it), so the reloader
    # state has to be tracked via USE_DEBUG instead of app.debug.
    if not USE_DEBUG or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        logger.info("Warming up OCR engine (first run can take ~20s)...")
        ocr.warmup()
        if warmup_ml_models():
            logger.info("ML models warmed up.")
        else:
            logger.warning("Models not trained yet - run `python train_model.py` before uploading a report.")

    app.run(debug=USE_DEBUG)
