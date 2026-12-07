"""Flask application factory."""

from pathlib import Path
import os

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from .inference import load_predictor

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_app(model_path=None, classes_path=None):
    """Create the Flask app; model files are loaded lazily when present."""
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "frontend" / "templates"),
        static_folder=str(PROJECT_ROOT / "frontend" / "static"),
        static_url_path="/static",
    )
    app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
    model_path = Path(model_path or PROJECT_ROOT / "model" / "fruit_ripeness.keras")
    classes_path = Path(classes_path or PROJECT_ROOT / "model" / "class_names.json")
    predictor = load_predictor(model_path, classes_path)
    app.extensions["fruit_predictor"] = predictor
    allowed_origins = {
        origin.strip()
        for origin in os.getenv("FRONTEND_ORIGINS", "").split(",")
        if origin.strip()
    }

    @app.after_request
    def add_allowed_origin(response):
        origin = request.headers.get("Origin")
        if origin and origin in allowed_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
        return response

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_ready": predictor.ready,
                "message": (
                    "Model loaded."
                    if predictor.ready
                    else "Model files are missing. Train a model to enable predictions."
                ),
                "classes": predictor.class_names,
            }
        )

    @app.post("/predict")
    def predict():
        if "image" not in request.files or not request.files["image"].filename:
            return jsonify({"error": "Choose an image before asking for a prediction."}), 400
        if not predictor.ready:
            return (
                jsonify(
                    {
                        "error": "The model is not trained yet. Follow the README training steps, then restart the app."
                    }
                ),
                503,
            )
        upload = request.files["image"]
        try:
            result = predictor.predict(upload.stream)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            app.logger.exception("Prediction failed")
            return jsonify({"error": "The image could not be analyzed. Try another image."}), 500
        return jsonify(result)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify({"error": "Image is too large. Choose an image under 12 MB."}), 413

    return app
