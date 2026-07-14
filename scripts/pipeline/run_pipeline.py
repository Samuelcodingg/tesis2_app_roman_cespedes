"""Sequential thesis pipeline for Spanish depression-signal text classification."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.anonymizer import anonymize_text
from services.filters import should_keep_text
from services.normalizer import normalize_text
from scripts.experiments.collect_x_peru import X_CATEGORY_COUNTS


DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
METRICS_DIR = OUTPUTS_DIR / "metrics"
MODELS_DIR = OUTPUTS_DIR / "models"
LOGS_DIR = OUTPUTS_DIR / "logs"

# Rutas de entrada: MentalRiskES y X-Peru son los datasets supervisados.
MENTALRISK_DATA_DIR = DATA_DIR / "mentalRiskES/corpusMentalRiskES/processed/Depress/data"
MENTALRISK_GOLD_PATH = DATA_DIR / "mentalRiskES/corpusMentalRiskES/processed/Depress/gold/gold_label.csv"
X_PERU_PATH = PROCESSED_DIR / "x_peru_labeled.csv"

PHASE0_MENTALRISK_PATH = PROCESSED_DIR / "mentalriskes_depression_phase0.csv"
MENTALRISK_FINAL_PATH = PROCESSED_DIR / "mentalriskes_depression_supervised.csv"
X_SUPERVISED_FINAL_PATH = PROCESSED_DIR / "x_peru_supervised.csv"
COMBINED_SUPERVISED_FINAL_PATH = PROCESSED_DIR / "mentalriskes_x_supervised.csv"
DATASET_REPORT_PATH = REPORTS_DIR / "dataset_preparation_report.md"
X_PERU_REPORT_PATH = REPORTS_DIR / "x_peru_dataset_report.md"
ERROR_ANALYSIS_PATH = METRICS_DIR / "error_analysis.csv"
SUMMARY_METRICS_PATH = METRICS_DIR / "metrics_summary.csv"
LOG_PATH = LOGS_DIR / "pipeline.log"

SEED = 42
DISCLAIMER = "Resultado computacional, no diagnóstico clínico"
TRAINING_DATASETS = {
    "mentalrisk": MENTALRISK_FINAL_PATH,
    "x": X_SUPERVISED_FINAL_PATH,
    "combined": COMBINED_SUPERVISED_FINAL_PATH,
}
LOGREG_VARIANTS = {
    "logreg_tfidf_mentalrisk_only": "mentalrisk",
    "logreg_tfidf": "combined",
    "logreg_tfidf_x_only": "x",
}
BETO_VARIANTS = {
    "beto_mentalrisk_only": "mentalrisk",
    "beto_mentalrisk_x": "combined",
    "beto_x_only": "x",
}


@dataclass(frozen=True)
class PhaseResult:
    ok: bool
    message: str


def configure_logging() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()],
    )


def ensure_dirs() -> None:
    """Crea las carpetas de salida necesarias para una corrida reproducible.

    La funcion prepara directorios de datos procesados, reportes, metricas,
    modelos y logs antes de ejecutar cualquier fase del pipeline.
    """
    for path in [PROCESSED_DIR, REPORTS_DIR, METRICS_DIR, MODELS_DIR, LOGS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def read_mentalrisk_gold() -> pd.DataFrame:
    """Lee las etiquetas oficiales de MentalRiskES Depression.

    Returns:
        DataFrame con identificador de sujeto, etiqueta original `bs` y etiqueta
        binaria `label_binary` usada por los modelos.

    Raises:
        FileNotFoundError: Si no existe el archivo gold.
        ValueError: Si faltan columnas obligatorias.
    """
    if not MENTALRISK_GOLD_PATH.exists():
        raise FileNotFoundError(f"Missing MentalRiskES gold file: {MENTALRISK_GOLD_PATH}")
    gold = pd.read_csv(MENTALRISK_GOLD_PATH, sep="\t")
    required = {"nick", "bs"}
    missing = required - set(gold.columns)
    if missing:
        raise ValueError(f"MentalRiskES gold is missing columns: {sorted(missing)}")
    gold["label_binary"] = gold["bs"].astype(int)
    return gold[["nick", "bs", "label_binary"]]


def load_mentalrisk_depression() -> pd.DataFrame:
    """Construye el dataset supervisado principal desde MentalRiskES.

    Une los mensajes de cada sujeto, cruza con las etiquetas gold, filtra textos
    no aptos y genera versiones anonimizadas y normalizadas.

    Returns:
        DataFrame con `id_internal`, textos preprocesados y `label_binary`.
    """
    if not MENTALRISK_DATA_DIR.exists():
        raise FileNotFoundError(f"Missing MentalRiskES data dir: {MENTALRISK_DATA_DIR}")

    gold = read_mentalrisk_gold()
    gold_by_subject = dict(zip(gold["nick"], gold["label_binary"], strict=False))
    original_by_subject = dict(zip(gold["nick"], gold["bs"], strict=False))
    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for path in sorted(MENTALRISK_DATA_DIR.glob("subject*.json")):
        subject = path.stem
        if subject not in gold_by_subject:
            continue
        messages = json.loads(path.read_text(encoding="utf-8"))
        text = " ".join(str(item.get("message", "")).strip() for item in messages if item.get("message"))
        keep = should_keep_text(text, seen_hashes=seen_hashes, reject_urls=False, min_words=5)
        # Antes de persistir, cada texto pasa por filtros, anonimizado y normalizacion.
        if not keep.keep:
            logging.info("MentalRiskES discarded %s: %s", subject, keep.reason)
            continue
        anonymized = anonymize_text(text)
        normalized = normalize_text(anonymized)
        rows.append(
            {
                "id_internal": subject,
                "text_anonymized": anonymized,
                "text_normalized": normalized,
                "label_original": original_by_subject[subject],
                "label_binary": int(gold_by_subject[subject]),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("MentalRiskES Depression produced no usable rows.")
    return df


def stratified_split(df: pd.DataFrame) -> pd.DataFrame:
    """Divide el dataset en train, dev y test preservando la proporcion de clases.

    Args:
        df: Dataset supervisado con columna `label_binary`.

    Returns:
        DataFrame con una columna adicional `split` y particion 70/15/15.
    """
    rng = np.random.default_rng(SEED)
    frames: list[pd.DataFrame] = []
    for _label, group in df.groupby("label_binary"):
        shuffled = group.sample(frac=1, random_state=SEED).reset_index(drop=True)
        indices = np.arange(len(shuffled))
        rng.shuffle(indices)
        shuffled = shuffled.iloc[indices].reset_index(drop=True)
        n_total = len(shuffled)
        n_train = int(round(n_total * 0.70))
        n_dev = int(round(n_total * 0.15))
        split_values = ["train"] * n_train + ["dev"] * n_dev + ["test"] * (n_total - n_train - n_dev)
        frames.append(shuffled.assign(split=split_values))
    return pd.concat(frames, ignore_index=True).sort_values("id_internal")


def validate_x_peru() -> tuple[bool, str, pd.DataFrame]:
    """Valida el corpus X-Peru supervisado antes de usarlo.

    Verifica esquema, no vacio y ausencia de identificadores directos en el texto
    anonimizado.

    Returns:
        Tupla con estado de validacion, mensaje explicativo y DataFrame cargado.
    """
    required = [
        "id_internal",
        "query_group",
        "context_signal",
        "source_dataset",
        "text_anonymized",
        "text_normalized",
        "word_count",
        "label_binary",
    ]
    if not X_PERU_PATH.exists():
        return (
            False,
            f"Missing X-Peru CSV: {X_PERU_PATH}. Build it with scripts/experiments/collect_x_peru.py --build-dataset.",
            pd.DataFrame(),
        )
    df = pd.read_csv(X_PERU_PATH)
    missing = [column for column in required if column not in df.columns]
    if missing:
        return False, f"X-Peru missing columns: {missing}", df
    if df.empty:
        return False, "X-Peru CSV has the expected schema but zero rows.", df
    expected_rows = sum(X_CATEGORY_COUNTS.values())
    if len(df) != expected_rows:
        return False, f"X-Peru must contain {expected_rows} rows; found {len(df)}.", df
    expected_counts = X_CATEGORY_COUNTS
    observed_counts = df.groupby("query_group").size().to_dict()
    if observed_counts != expected_counts:
        return False, f"X-Peru category counts mismatch: {observed_counts}", df
    if set(df["label_binary"].unique()) != {0, 1}:
        return False, "X-Peru must contain binary labels 0 and 1.", df
    leak_patterns = [r"@\w+", r"https?://", r"www\.", r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"]
    leaked = df["text_anonymized"].fillna("").str.contains("|".join(leak_patterns), regex=True).sum()
    if leaked:
        return False, f"X-Peru has {leaked} rows with possible non-anonymized identifiers.", df
    return True, "X-Peru schema, anonymization and non-empty checks passed.", df


def write_dataset_report(mentalrisk: pd.DataFrame, x_peru: pd.DataFrame, x_message: str) -> None:
    """Genera el reporte Markdown de preparacion de datasets.

    Args:
        mentalrisk: Dataset supervisado ya dividido en train/dev/test.
        x_peru: Dataset X-Peru etiquetado.
        x_message: Resultado textual de la validacion de X-Peru.
    """
    split_counts = mentalrisk.groupby(["split", "label_binary"]).size().unstack(fill_value=0)
    split_lines = "\n".join(
        f"- {split}: clase 0 = {int(row.get(0, 0))}, clase 1 = {int(row.get(1, 0))}"
        for split, row in split_counts.iterrows()
    )
    x_category_counts = x_peru.groupby("query_group").size().to_dict() if not x_peru.empty else {}
    x_label_counts = x_peru.groupby("label_binary").size().to_dict() if not x_peru.empty else {}
    report = f"""# Dataset Preparation Report

## MentalRiskES - Depression

- Rows: {len(mentalrisk)}
- Columns: {", ".join(mentalrisk.columns)}
- Label column used for binary recoding: `bs`
- Splits stratified with seed {SEED}: 70/15/15

{split_lines}

## X-Peru supervisado

- {x_message}
- Rows: {len(x_peru)}
- Columns: {", ".join(x_peru.columns) if not x_peru.empty else "N/A"}
- Distribución por query_group: {x_category_counts}
- Distribución por label_binary: {x_label_counts}
- Uso: entrenamiento y evaluación supervisada en las variantes X y MentalRiskES+X.

## Fuera de alcance

- El corpus auxiliar previo fue retirado de esta version del experimento.
"""
    DATASET_REPORT_PATH.write_text(report, encoding="utf-8")


def run_phase0() -> PhaseResult:
    """Ejecuta la fase 0 del pipeline: preparacion y reporte de datasets.

    Returns:
        `PhaseResult` indicando si la fase termino y si hubo advertencias.
    """
    logging.info("Phase 0 started")
    mentalrisk = stratified_split(load_mentalrisk_depression())
    mentalrisk.to_csv(PHASE0_MENTALRISK_PATH, index=False)

    x_ok, x_message, x_peru = validate_x_peru()
    write_dataset_report(mentalrisk, x_peru, x_message)
    if not x_ok:
        logging.warning("Phase 0 completed with X-Peru warning: %s", x_message)
        return PhaseResult(True, f"Phase 0 completed. Warning: {x_message}")
    return PhaseResult(True, "Phase 0 completed.")


def verify_phase0_outputs() -> None:
    """Comprueba que la fase 0 produjo archivos y columnas esperadas.

    Raises:
        RuntimeError: Si faltan salidas, columnas, splits o alguna clase binaria.
    """
    if not PHASE0_MENTALRISK_PATH.exists() or not X_PERU_PATH.exists():
        raise RuntimeError("Phase 0 outputs are missing. Run phase 0 first.")
    df = pd.read_csv(PHASE0_MENTALRISK_PATH)
    required = {"id_internal", "text_anonymized", "text_normalized", "label_original", "label_binary", "split"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Phase 0 MentalRiskES output missing columns: {sorted(missing)}")
    if set(df["split"]) != {"train", "dev", "test"}:
        raise RuntimeError("Phase 0 MentalRiskES output has invalid splits.")
    if set(df["label_binary"].unique()) != {0, 1}:
        raise RuntimeError("Phase 0 MentalRiskES output must contain both binary classes.")
    x_ok, x_message, _x_df = validate_x_peru()
    if not x_ok:
        raise RuntimeError(f"Phase 0 X-Peru output is invalid: {x_message}")


def run_phase2() -> PhaseResult:
    """Ejecuta la fase 2: consolida el dataset supervisado final.

    Returns:
        `PhaseResult` y archivos con el dataset final y conteos por split/clase.
    """
    logging.info("Phase 2 started")
    verify_phase0_outputs()
    mentalrisk = pd.read_csv(PHASE0_MENTALRISK_PATH)
    mentalrisk_final = mentalrisk[["id_internal", "text_anonymized", "text_normalized", "label_binary", "split"]].copy()
    mentalrisk_final["source_dataset"] = "mentalriskes"
    mentalrisk_final.to_csv(MENTALRISK_FINAL_PATH, index=False)

    x_peru = pd.read_csv(X_PERU_PATH)
    x_split = stratified_split(x_peru)
    x_final = x_split[["id_internal", "text_anonymized", "text_normalized", "label_binary", "split", "source_dataset"]].copy()
    x_final.to_csv(X_SUPERVISED_FINAL_PATH, index=False)

    combined = pd.concat([mentalrisk_final, x_final], ignore_index=True)
    combined.to_csv(COMBINED_SUPERVISED_FINAL_PATH, index=False)

    counts = (
        combined.groupby(["source_dataset", "split", "label_binary"])
        .size()
        .reset_index(name="count")
    )
    counts.to_csv(METRICS_DIR / "supervised_split_counts.csv", index=False)
    return PhaseResult(True, "Phase 2 completed.")


def verify_supervised_dataset(dataset: str = "combined") -> pd.DataFrame:
    """Valida que el dataset supervisado final este listo para entrenar/evaluar.

    Returns:
        DataFrame supervisado con textos, etiquetas y split.

    Raises:
        RuntimeError: Si faltan archivo, columnas o clases.
    """
    path = TRAINING_DATASETS.get(dataset)
    if path is None:
        raise RuntimeError(f"Unknown supervised dataset: {dataset}")
    if not path.exists():
        raise RuntimeError(f"Supervised dataset missing: {path}. Run phase 2 first.")
    df = pd.read_csv(path)
    required = {"id_internal", "text_anonymized", "text_normalized", "label_binary", "split"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Supervised dataset missing columns: {sorted(missing)}")
    if df.empty or set(df["label_binary"].unique()) != {0, 1}:
        raise RuntimeError("Supervised dataset is empty or lacks both classes.")
    return df


def train_logistic(df: pd.DataFrame, *, variant: str, dataset_name: str) -> None:
    """Entrena el baseline TF-IDF + regresion logistica.

    Args:
        df: Dataset supervisado final con columnas `text_normalized`,
            `label_binary` y `split`.

    La funcion ajusta hiperparametros simples en dev, calibra el threshold que
    maximiza F1 y guarda `model.joblib` junto con `metadata.json`.
    """
    try:
        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics import f1_score
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.pipeline import FeatureUnion
    except ModuleNotFoundError as exc:
        raise RuntimeError("Missing ML dependency. Run: pip install -r requirements.txt") from exc

    train = df[df["split"] == "train"]
    dev = df[df["split"] == "dev"]
    candidates: list[tuple[float, Pipeline, float, float]] = []

    # Se prueban varios niveles de regularizacion y se elige el mejor en dev.
    for c_value in [0.25, 0.5, 1.0, 2.0, 4.0]:
        model = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            (
                                "word",
                                TfidfVectorizer(
                                    analyzer="word",
                                    ngram_range=(1, 3),
                                    min_df=2,
                                    max_features=70000,
                                    sublinear_tf=True,
                                    strip_accents="unicode",
                                ),
                            ),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    min_df=2,
                                    max_features=50000,
                                    sublinear_tf=True,
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=c_value,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=SEED,
                        solver="liblinear",
                    ),
                ),
            ]
        )
        model.fit(train["text_normalized"], train["label_binary"])
        dev_prob = model.predict_proba(dev["text_normalized"])[:, 1]
        best_threshold = 0.5
        best_f1 = -1.0
        # El umbral se calibra en dev para maximizar F1 de la clase positiva.
        for threshold in np.arange(0.25, 0.76, 0.01):
            dev_pred = (dev_prob >= threshold).astype(int)
            score = f1_score(dev["label_binary"], dev_pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = float(threshold)
        candidates.append((best_f1, model, best_threshold, c_value))

    best_f1, best_model, best_threshold, best_c = max(candidates, key=lambda item: item[0])
    model_dir = MODELS_DIR / variant
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_dir / "model.joblib")
    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "text_column": "text_normalized",
                "model": variant,
                "training_dataset": dataset_name,
                "seed": SEED,
                "threshold": best_threshold,
                "dev_f1_at_threshold": best_f1,
                "logistic_c": best_c,
                "features": "word_1_3_plus_char_wb_3_5",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_beto(
    df: pd.DataFrame,
    *,
    variant: str,
    dataset_name: str,
    epochs: int,
    dry_run: bool,
) -> None:
    """Configura o entrena una variante BETO para clasificacion binaria.

    Args:
        df: Dataset supervisado final.
        variant: Nombre estable de la variante experimental.
        dataset_name: Dataset usado para entrenamiento (`mentalrisk`, `x` o
            `combined`).
        epochs: Numero de epocas de entrenamiento.
        dry_run: Si es True solo guarda configuracion; si es False ejecuta
            fine-tuning real con Hugging Face Trainer.
    """
    model_name = "dccuchile/bert-base-spanish-wwm-uncased"
    model_dir = MODELS_DIR / variant
    model_dir.mkdir(parents=True, exist_ok=True)
    text_column = "text_normalized"
    config = {
        "base_model": model_name,
        "training_dataset": dataset_name,
        "text_column": text_column,
        "max_length": 128,
        "batch_size": 16,
        "learning_rate": 2e-5,
        "epochs": epochs,
        "seed": SEED,
        "dry_run": dry_run,
    }
    (model_dir / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if dry_run:
        logging.info("BETO %s dry-run config written only.", variant)
        return

    try:
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError("Missing BETO dependencies. Run: pip install -r requirements.txt") from exc

    set_seed(SEED)
    train = df[df["split"] == "train"][[text_column, "label_binary"]].rename(columns={"label_binary": "labels"})
    dev = df[df["split"] == "dev"][[text_column, "label_binary"]].rename(columns={"label_binary": "labels"})
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(batch[text_column], truncation=True, max_length=128)

    train_ds = Dataset.from_pandas(train, preserve_index=False).map(tokenize, batched=True)
    dev_ds = Dataset.from_pandas(dev, preserve_index=False).map(tokenize, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    args = TrainingArguments(
        output_dir=str(model_dir / "trainer"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=epochs,
        seed=SEED,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    trainer.train()
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    _ = torch.cuda.is_available()


def run_phase3(*, train_beto_live: bool, epochs: int) -> PhaseResult:
    """Ejecuta la fase 3: entrenamiento del baseline y variantes BETO.

    Args:
        train_beto_live: Activa fine-tuning real de BETO si es True.
        epochs: Epocas usadas para BETO.

    Returns:
        `PhaseResult` con el estado de la fase.
    """
    logging.info("Phase 3 started")
    for variant, dataset_name in LOGREG_VARIANTS.items():
        train_logistic(
            verify_supervised_dataset(dataset_name),
            variant=variant,
            dataset_name=dataset_name,
        )
    for variant, dataset_name in BETO_VARIANTS.items():
        train_beto(
            verify_supervised_dataset(dataset_name),
            variant=variant,
            dataset_name=dataset_name,
            epochs=epochs,
            dry_run=not train_beto_live,
        )
    return PhaseResult(True, "Phase 3 completed.")


def evaluate_logistic(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Evalua el baseline en test usando el threshold calibrado en dev.

    Args:
        df: Dataset supervisado final.

    Returns:
        DataFrame de una fila con precision, recall, F1, accuracy y matriz de
        confusion resumida. Tambien guarda analisis de errores.
    """
    import joblib
    from sklearn.metrics import classification_report, confusion_matrix

    model_path = MODELS_DIR / variant / "model.joblib"
    if not model_path.exists():
        raise RuntimeError(f"Logistic model missing for {variant}. Run phase 3 first.")
    model = joblib.load(model_path)
    metadata_path = MODELS_DIR / variant / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    threshold = float(metadata.get("threshold", 0.5))
    test = df[df["split"] == "test"].copy()
    probabilities = model.predict_proba(test["text_normalized"])[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    report = classification_report(test["label_binary"], predictions, output_dict=True, zero_division=0)
    cm = confusion_matrix(test["label_binary"], predictions, labels=[0, 1])
    metrics = {
        "model": variant,
        "threshold": threshold,
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": report["1"]["f1-score"],
        "accuracy": report["accuracy"],
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }
    error_mask = predictions != test["label_binary"].to_numpy()
    errors = test[error_mask].copy()
    errors["model"] = variant
    errors["prediction"] = predictions[error_mask]
    errors["score"] = probabilities[error_mask]
    frame = pd.DataFrame([metrics])
    errors.to_csv(METRICS_DIR / f"{variant}_errors.csv", index=False)
    return frame


def evaluate_beto_placeholder(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    config_path = MODELS_DIR / variant / "training_config.json"
    if not config_path.exists():
        return pd.DataFrame()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("dry_run"):
        return pd.DataFrame(
            [
                {
                    "model": variant,
                    "precision": np.nan,
                    "recall": np.nan,
                    "f1": np.nan,
                    "accuracy": np.nan,
                    "tn": np.nan,
                    "fp": np.nan,
                    "fn": np.nan,
                    "tp": np.nan,
                    "note": "dry_run_config_only",
                }
            ]
        )
    try:
        import torch
        from sklearn.metrics import classification_report, confusion_matrix, f1_score
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ModuleNotFoundError as exc:
        raise RuntimeError("Missing BETO evaluation dependencies. Run: pip install -r requirements.txt") from exc

    model_dir = MODELS_DIR / variant
    text_column = str(config["text_column"])
    if not (model_dir / "config.json").exists():
        raise RuntimeError(f"BETO model files missing for {variant}. Run phase 3 with --train-beto-live first.")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    def predict_probabilities(frame: pd.DataFrame) -> np.ndarray:
        probabilities: list[np.ndarray] = []
        texts = frame[text_column].fillna("").astype(str).tolist()
        with torch.no_grad():
            for start in range(0, len(texts), 16):
                batch_texts = texts[start : start + 16]
                encoded = tokenizer(
                    batch_texts,
                    truncation=True,
                    max_length=int(config.get("max_length", 128)),
                    padding=True,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                logits = model(**encoded).logits
                batch_probabilities = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
                probabilities.append(batch_probabilities)
        return np.concatenate(probabilities) if probabilities else np.array([])

    dev = df[df["split"] == "dev"].copy()
    test = df[df["split"] == "test"].copy()
    dev_probabilities = predict_probabilities(dev)
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.arange(0.25, 0.76, 0.01):
        dev_predictions = (dev_probabilities >= threshold).astype(int)
        score = f1_score(dev["label_binary"], dev_predictions, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    probabilities = predict_probabilities(test)
    predictions = (probabilities >= best_threshold).astype(int)
    report = classification_report(test["label_binary"], predictions, output_dict=True, zero_division=0)
    cm = confusion_matrix(test["label_binary"], predictions, labels=[0, 1])
    metrics = {
        "model": variant,
        "threshold": best_threshold,
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": report["1"]["f1-score"],
        "accuracy": report["accuracy"],
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
        "note": f"dev_f1_at_threshold={best_f1:.6f}",
    }
    (model_dir / "evaluation_metadata.json").write_text(
        json.dumps(
            {
                "threshold": best_threshold,
                "dev_f1_at_threshold": best_f1,
                "test_size": int(len(test)),
                "device": str(device),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return pd.DataFrame([metrics])


def run_phase4() -> PhaseResult:
    logging.info("Phase 4 started")
    df = verify_supervised_dataset("combined")
    frames = [
        *(evaluate_logistic(df, variant) for variant in LOGREG_VARIANTS),
        *(evaluate_beto_placeholder(df, variant) for variant in BETO_VARIANTS),
    ]
    summary = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)
    summary.to_csv(SUMMARY_METRICS_PATH, index=False)
    logreg_summary = summary[summary["model"].isin(LOGREG_VARIANTS)].copy()
    logreg_summary.to_csv(METRICS_DIR / "logreg_tfidf_metrics.csv", index=False)
    error_frames = []
    for variant in LOGREG_VARIANTS:
        path = METRICS_DIR / f"{variant}_errors.csv"
        if path.exists():
            error_frames.append(pd.read_csv(path))
    if error_frames:
        pd.concat(error_frames, ignore_index=True).to_csv(ERROR_ANALYSIS_PATH, index=False)
    return PhaseResult(True, "Phase 4 completed.")


def run_phase8() -> PhaseResult:
    logging.info("Phase 8 started")
    x_ok, x_message, x_df = validate_x_peru()
    if x_df.empty:
        content = f"# X-Peru Dataset Report\n\n- Estado: {x_message}\n"
    else:
        group_counts = x_df.groupby("query_group").size().to_dict()
        label_counts = x_df.groupby("label_binary").size().to_dict()
        content = (
            "# X-Peru Supervised Dataset Report\n\n"
            f"- Estado: {x_message}\n"
            f"- Filas: {len(x_df)}\n"
            f"- Columnas: {', '.join(x_df.columns)}\n"
            f"- Palabras promedio: {x_df['word_count'].mean():.2f}\n"
            f"- Distribución por query_group: {group_counts}\n"
            f"- Distribución por label_binary: {label_counts}\n"
            "- Uso: entrenamiento/evaluación supervisada para variantes X y MentalRiskES+X.\n"
        )
    X_PERU_REPORT_PATH.write_text(content, encoding="utf-8")
    if not SUMMARY_METRICS_PATH.exists():
        pd.DataFrame().to_csv(SUMMARY_METRICS_PATH, index=False)
    if not ERROR_ANALYSIS_PATH.exists():
        pd.DataFrame().to_csv(ERROR_ANALYSIS_PATH, index=False)
    return PhaseResult(x_ok or True, "Phase 8 completed.")


def run_all(args: argparse.Namespace) -> None:
    phases = [
        ("0", lambda: run_phase0()),
        ("2", lambda: run_phase2()),
        ("3", lambda: run_phase3(train_beto_live=args.train_beto_live, epochs=args.epochs)),
        ("4", lambda: run_phase4()),
        ("8", lambda: run_phase8()),
    ]
    for name, fn in phases:
        result = fn()
        logging.info("Phase %s: %s", name, result.message)
        if not result.ok:
            raise RuntimeError(f"Phase {name} failed: {result.message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run thesis NLP pipeline phases.")
    parser.add_argument("--phase", choices=["0", "1", "2", "3", "4", "8", "all"], default="all")
    parser.add_argument("--train-beto-live", action="store_true", help="Actually fine-tune BETO.")
    parser.add_argument("--epochs", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)
    ensure_dirs()
    configure_logging()
    args = parse_args()
    if args.phase == "all":
        run_all(args)
    elif args.phase == "0":
        logging.info(run_phase0().message)
    elif args.phase == "1":
        logging.info("Phase 1 services are implemented in services/*.py")
    elif args.phase == "2":
        logging.info(run_phase2().message)
    elif args.phase == "3":
        logging.info(run_phase3(train_beto_live=args.train_beto_live, epochs=args.epochs).message)
    elif args.phase == "4":
        logging.info(run_phase4().message)
    elif args.phase == "8":
        logging.info(run_phase8().message)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        logging.exception("Pipeline failed: %s", exc)
        raise SystemExit(1)
