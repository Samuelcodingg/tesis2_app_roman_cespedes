"""Minimal Flask backend for text classification."""

from __future__ import annotations

import logging
import json
import sys
from pathlib import Path
from typing import Any

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.anonymizer import anonymize_text
from services.normalizer import normalize_text


# Modelo baseline entrenado por el pipeline y metadatos con el umbral calibrado.
MODEL_PATH = PROJECT_ROOT / "outputs/models/logreg_tfidf/model.joblib"
METADATA_PATH = PROJECT_ROOT / "outputs/models/logreg_tfidf/metadata.json"
DISCLAIMER = "Resultado computacional, no diagnóstico clínico"

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_model() -> Any:
    """Carga desde disco el modelo baseline entrenado por el pipeline.

    Returns:
        Modelo scikit-learn listo para recibir textos preprocesados.

    Raises:
        FileNotFoundError: Si todavia no se genero `model.joblib` con la fase 3.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run: python scripts/pipeline/run_pipeline.py --phase 3"
        )
    return joblib.load(MODEL_PATH)


MODEL: Any | None = None
MODEL_METADATA: dict[str, Any] | None = None


def get_model() -> Any:
    """Obtiene el modelo de clasificacion usando cache en memoria.

    Returns:
        Instancia del modelo entrenado. La primera llamada lo carga desde disco y
        las siguientes reutilizan la misma instancia.
    """
    global MODEL
    if MODEL is None:
        MODEL = load_model()
    return MODEL


def get_model_metadata() -> dict[str, Any]:
    """Lee los parametros de inferencia asociados al modelo.

    Returns:
        Diccionario con el threshold calibrado en validacion y otros metadatos
        del entrenamiento. Si no existe el archivo, usa 0.5 como fallback.
    """
    global MODEL_METADATA
    if MODEL_METADATA is None:
        if METADATA_PATH.exists():
            MODEL_METADATA = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        else:
            MODEL_METADATA = {"threshold": 0.5}
    return MODEL_METADATA


@app.get("/health")
def health() -> Any:
    """Expone un endpoint simple para verificar que la API y el modelo existen.

    Returns:
        JSON con el estado del servicio y si el archivo del modelo esta disponible.
    """
    return jsonify({"status": "ok", "model_available": MODEL_PATH.exists()})


@app.post("/predict")
def predict() -> Any:
    """Clasifica un texto enviado desde la interfaz web.

    El flujo replica la inferencia del proyecto: valida entrada, anonimiza,
    normaliza opcionalmente, calcula score de clase positiva y aplica el
    threshold calibrado para devolver una clase binaria.

    Returns:
        JSON con clase, etiqueta, score, threshold, margen de confianza, texto
        anonimizado, texto normalizado y disclaimer.
    """
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    use_normalization = bool(payload.get("normalize", True))
    if not text:
        return jsonify({"error": "text is required", "disclaimer": DISCLAIMER}), 400

    # La inferencia replica el preprocesamiento usado en entrenamiento.
    anonymized = anonymize_text(text)
    normalized = normalize_text(anonymized) if use_normalization else anonymized
    model = get_model()
    metadata = get_model_metadata()
    threshold = float(metadata.get("threshold", 0.5))
    # predict_proba devuelve la probabilidad estimada de clase positiva.
    probability = float(model.predict_proba([normalized])[0][1])
    # El threshold transforma el score probabilistico en clase binaria.
    prediction = int(probability >= threshold)
    confidence_margin = abs(probability - threshold)
    return jsonify(
        {
            "class": prediction,
            "label": "posibles_signos_asociados" if prediction == 1 else "sin_senal_binaria",
            "score": probability,
            "threshold": threshold,
            "confidence_margin": confidence_margin,
            "text_anonymized": anonymized,
            "text_normalized": normalized,
            "disclaimer": DISCLAIMER,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
