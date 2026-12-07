"""Model loading, image preparation, and prediction response formatting."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class Predictor:
    def __init__(self, model=None, class_names=None, threshold=0.55):
        self.model = model
        self.class_names = class_names or []
        self.threshold = float(threshold)

    @property
    def ready(self):
        return self.model is not None and bool(self.class_names)

    def predict(self, stream):
        if not self.ready:
            raise RuntimeError("Model is not ready.")
        try:
            image = Image.open(stream)
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = image.resize((224, 224), Image.Resampling.BILINEAR)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("This file is not a readable image. Choose a JPG, PNG, or WEBP image.") from exc

        batch = np.asarray(image, dtype=np.float32)[None, ...]
        probabilities = np.asarray(self.model.predict(batch, verbose=0))[0]
        if probabilities.size != len(self.class_names):
            raise ValueError("The model output does not match its class list.")

        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index])
        fruit, stage = _split_label(self.class_names[best_index])

        if fruit == "non_fruit":
            return {
                "fruit_type": None,
                "ripeness_stage": "not_fruit",
                "confidence": confidence,
                "status": "not_fruit",
                "message": "This image looks outside the fruit classes the model learned.",
            }
        if confidence < self.threshold:
            return {
                "fruit_type": None,
                "ripeness_stage": "uncertain",
                "confidence": confidence,
                "status": "uncertain",
                "message": "The model is not confident enough to label this image.",
                "candidate": {"fruit_type": fruit, "ripeness_stage": stage},
            }

        return {
            "fruit_type": fruit,
            "ripeness_stage": stage,
            "confidence": confidence,
            "status": "prediction",
            "message": "Prediction complete.",
        }


def _split_label(label):
    normalized = str(label).strip().lower().replace("-", "_").replace(" ", "_")
    parts = [part for part in normalized.split("_") if part]
    if normalized in {"other", "background", "non_fruit", "nonfruit", "not_fruit", "notfruit", "not_a_fruit"}:
        return "non_fruit", "uncertain"
    if len(parts) < 2:
        return "unknown", normalized or "unknown"
    stage = parts[-1]
    stage = {
        "fresh": "ripe",
        "spoiled": "overripe",
        "rotten": "overripe",
        "rot": "overripe",
        "green": "unripe",
        "underripe": "unripe",
    }.get(stage, stage)
    fruit = "_".join(parts[:-1])
    return fruit, stage


def load_predictor(model_path, classes_path):
    """Load exported Keras weights if available; keep Flask usable without them."""
    model_path, classes_path = Path(model_path), Path(classes_path)
    if not model_path.is_file() or not classes_path.is_file():
        return Predictor(threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.55")))
    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(model_path)
        class_names = json.loads(classes_path.read_text(encoding="utf-8"))
        if not isinstance(class_names, list) or not class_names:
            raise ValueError("Class list is empty or invalid.")
        return Predictor(
            model=model,
            class_names=class_names,
            threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.55")),
        )
    except Exception as exc:
        print(f"Could not load model files: {exc}")
        return Predictor(threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.55")))
