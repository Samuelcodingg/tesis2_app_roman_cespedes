"""Collect or document the X-Peru dataset used by the thesis experiments.

The collector uses X API v2 Recent Search and keeps the query groups,
configured n-grams and filtering decisions traceable. The supervised dataset
is expected to come from collected posts that were labeled outside this script;
`--build-dataset` validates and documents that labeled CSV without generating
synthetic records.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.anonymizer import anonymize_text
from services.filters import should_keep_post
from services.normalizer import normalize_text


SCRIPT_ROOT = Path(__file__).resolve().parent
RECENT_SEARCH_ENDPOINT = "https://api.x.com/2/tweets/search/recent"
QUERY_CONFIG_PATH = SCRIPT_ROOT / "config" / "x_peru_queries.json"
OUTPUT_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "x_peru_anonymized.csv"
CURATED_OUTPUT_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "x_peru_labeled.csv"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "x_api_collection_log.json"
REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "x_peru_dataset_report.md"
CSV_COLUMNS = [
    "id_internal",
    "query_group",
    "context_signal",
    "text_anonymized",
    "text_normalized",
    "word_count",
]
CURATED_CSV_COLUMNS = [
    "id_internal",
    "query_group",
    "context_signal",
    "source_dataset",
    "text_anonymized",
    "text_normalized",
    "word_count",
    "label_binary",
]
COLLECTION_TIMEZONE = ZoneInfo("America/Lima")
SEED = 42
X_CATEGORY_COUNTS = {
    "contexto_peruano": 350,
    "geo_peru": 300,
    "jerga_peruana": 350,
}
REPORT_NGRAM_SIZES = (4, 5, 6, 7)


@dataclass(frozen=True)
class QueryConfig:
    query_group: str
    query: str
    target_ratio: float
    context_signal: str
    query_ngrams: tuple[str, ...] = ()
    ngram_batch_size: int = 12

    @property
    def effective_query(self) -> str:
        """Primera query enviada a X API, mantenida por compatibilidad."""
        return self.effective_queries[0]

    @property
    def effective_queries(self) -> tuple[str, ...]:
        """Queries enviadas a X API, particionando n-gramas en lotes."""
        return tuple(query_text for query_text, _ngrams in self.effective_query_batches)

    @property
    def effective_query_batches(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Queries y n-gramas consultados en cada lote."""
        if not self.query_ngrams:
            return ((self.query, ()),)
        return tuple(
            (self._build_effective_query(batch), batch)
            for batch in chunked(self.query_ngrams, self.ngram_batch_size)
        )

    def _build_effective_query(self, ngrams: tuple[str, ...]) -> str:
        ngram_query = " OR ".join(format_query_ngram(ngram) for ngram in ngrams)
        return f"({ngram_query}) {self.query}"


@dataclass
class CollectionStats:
    raw_count: int = 0
    api_calls: int = 0
    stopped_by_rate_limit: bool = False
    stopped_by_error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construye el dataset procesado X-Perú.")
    parser.add_argument("--target-total", type=int, default=1000, help="Cantidad final objetivo.")
    parser.add_argument(
        "--max-api-calls",
        type=int,
        default=0,
        help="Máximo estricto de llamadas API en modo live.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Ejecuta llamadas reales a X API.")
    mode.add_argument("--dry-run", action="store_true", help="Valida configuración sin llamar a X API.")
    mode.add_argument(
        "--build-dataset",
        action="store_true",
        help="Construye el X-Perú supervisado actual con textos curados.",
    )
    return parser.parse_args()


def load_queries(path: Path) -> list[QueryConfig]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    queries: list[QueryConfig] = []
    for query_group, item in payload.items():
        query_ngrams = load_query_ngrams(query_group=query_group, item=item, config_path=path)
        query_text = item.get("base_query", item.get("query"))
        if not query_text:
            raise ValueError(f"Missing query/base_query for group: {query_group}")
        ngram_batch_size = int(item.get("ngram_batch_size", 12))
        if ngram_batch_size <= 0:
            raise ValueError(f"ngram_batch_size must be greater than 0 for group: {query_group}")
        queries.append(
            QueryConfig(
                query_group=query_group,
                query=query_text,
                target_ratio=float(item["target_ratio"]),
                context_signal=item["context_signal"],
                query_ngrams=query_ngrams,
                ngram_batch_size=ngram_batch_size,
            )
        )
    if not queries:
        raise ValueError("No queries found in x_peru_queries.json.")
    return queries


def load_query_ngrams(*, query_group: str, item: dict[str, Any], config_path: Path) -> tuple[str, ...]:
    inline = [str(value).strip() for value in item.get("query_ngrams", []) if str(value).strip()]
    file_name = item.get("query_ngrams_file")
    if not file_name:
        return tuple(dict.fromkeys(inline))

    file_path = Path(str(file_name))
    if not file_path.is_absolute():
        file_path = config_path.parent / file_path
    with file_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    from_file = [str(value).strip() for value in payload.get(query_group, []) if str(value).strip()]
    return tuple(dict.fromkeys([*inline, *from_file]))


def chunked(values: tuple[str, ...], size: int) -> tuple[tuple[str, ...], ...]:
    return tuple(values[start : start + size] for start in range(0, len(values), size))


def format_query_ngram(value: str) -> str:
    """Formatea un n-grama para Recent Search."""
    escaped = value.replace('"', '\\"')
    should_quote = any(character.isspace() or not character.isalnum() for character in escaped)
    return f'"{escaped}"' if should_quote else escaped


def _fold_for_match(value: str) -> str:
    folded = unicodedata.normalize("NFKD", value.lower())
    return "".join(character for character in folded if not unicodedata.combining(character))


def matches_query_ngrams(text: str, query: QueryConfig) -> bool:
    """Valida que un texto recuperado contenga al menos un n-grama del grupo."""
    if not query.query_ngrams:
        return True
    folded_text = _fold_for_match(text)
    return any(_fold_for_match(ngram) in folded_text for ngram in query.query_ngrams)


def allocate_targets(queries: list[QueryConfig], target_total: int) -> dict[str, int]:
    raw_allocations = {
        item.query_group: item.target_ratio * target_total
        for item in queries
    }
    allocations = {
        query_group: int(math.floor(value))
        for query_group, value in raw_allocations.items()
    }
    remaining = target_total - sum(allocations.values())
    ranked_remainders = sorted(
        raw_allocations.items(),
        key=lambda item: item[1] - math.floor(item[1]),
        reverse=True,
    )
    for query_group, _value in ranked_remainders[:remaining]:
        allocations[query_group] += 1
    return allocations


def ensure_output_dirs() -> None:
    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)


def next_internal_id(number: int) -> str:
    return f"XP{number:06d}"


def collection_timestamp() -> str:
    return datetime.now(COLLECTION_TIMEZONE).isoformat()


def write_csv(rows: list[dict[str, Any]], *, output_path: Path = OUTPUT_CSV_PATH, columns: list[str] = CSV_COLUMNS) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_log(log_entries: list[dict[str, Any]]) -> None:
    with LOG_PATH.open("w", encoding="utf-8") as file:
        json.dump(log_entries, file, ensure_ascii=False, indent=2)


def write_report(
    *,
    collected_at: str,
    target_total: int,
    raw_count: int,
    final_count: int,
    api_calls: int,
    group_counts: dict[str, int],
    total_discarded: int,
) -> None:
    discarded_pct = (total_discarded / raw_count * 100) if raw_count else 0.0
    distribution_lines = "\n".join(
        f"- {query_group}: {count}" for query_group, count in sorted(group_counts.items())
    ) or "- Sin publicaciones guardadas"

    report = f"""# Reporte de construcción del dataset X-Perú

- Fecha de recolección: {collected_at}
- Endpoint usado: {RECENT_SEARCH_ENDPOINT}
- Cantidad objetivo: {target_total}
- Cantidad bruta recuperada: {raw_count}
- Cantidad final guardada: {final_count}
- Número de llamadas API realizadas: {api_calls}
- Distribución por grupo:
{distribution_lines}
- Criterios de inclusión: publicaciones públicas en español recuperadas por las queries configuradas, con señal contextual peruana y texto suficiente para análisis.
- Criterios de exclusión: contenido sensible, texto vacío, menos de 5 palabras, URLs, más de 5 hashtags, duplicados exactos o casi duplicados, contenido adulto explícito, spam/promoción/sorteos, marcadores deportivos aislados y textos dependientes de imagen/video.
- Campos almacenados: id_internal, query_group, context_signal, text_anonymized, text_normalized, word_count.
- Campos no almacenados: tweet_id, edit_history_tweet_ids, author_id, username, created_at, URL original, likes, retweets, replies, ubicación precisa y texto original.
- Reglas de anonimización aplicadas: menciones, URLs, emails y teléfonos reemplazados por marcadores; saltos de línea y espacios repetidos normalizados.
- Reglas de normalización aplicadas: minúsculas, espacios normalizados, abreviaturas frecuentes expandidas y repeticiones excesivas reducidas.
- Porcentaje descartado: {discarded_pct:.2f}%
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def _tokenize_for_ngrams(value: str) -> list[str]:
    translation = str.maketrans({character: " " for character in ",.;:!?¡¿()[]\"'"})
    return value.lower().translate(translation).split()


def summarize_ngrams(rows: list[dict[str, Any]]) -> dict[int, tuple[int, str]]:
    summary: dict[int, tuple[int, str]] = {}
    for n in REPORT_NGRAM_SIZES:
        counter: Counter[tuple[str, ...]] = Counter()
        for row in rows:
            tokens = _tokenize_for_ngrams(str(row["text_anonymized"]))
            counter.update(tuple(tokens[start : start + n]) for start in range(max(0, len(tokens) - n + 1)))
        if counter:
            gram, count = counter.most_common(1)[0]
            summary[n] = (count, " ".join(gram))
        else:
            summary[n] = (0, "")
    return summary


def write_curated_report(
    *,
    built_at: str,
    rows: list[dict[str, Any]],
    group_counts: dict[str, int],
    label_counts: dict[int, int],
    ngram_summary: dict[int, tuple[int, str]],
) -> None:
    distribution_lines = "\n".join(
        f"- {query_group}: {count}" for query_group, count in sorted(group_counts.items())
    )
    label_lines = "\n".join(f"- clase {label}: {count}" for label, count in sorted(label_counts.items()))
    ngram_lines = "\n".join(
        f"- {n}-grama: máximo {count} apariciones (`{gram}`)"
        for n, (count, gram) in sorted(ngram_summary.items())
    )
    average_words = sum(int(row["word_count"]) for row in rows) / len(rows) if rows else 0.0

    report = f"""# X-Peru Supervised Dataset Report

- Modo de construcción: publicaciones recolectadas con X API y etiquetadas para uso supervisado.
- Fecha de construcción: {built_at}
- Archivo final: `{CURATED_OUTPUT_CSV_PATH.relative_to(PROJECT_ROOT)}`
- Filas: {len(rows)}
- Columnas: {", ".join(CURATED_CSV_COLUMNS)}
- Palabras promedio: {average_words:.2f}
- Distribución por query_group:
{distribution_lines}
- Distribución por label_binary:
{label_lines}
- Proporción heredada del colector inicial: `contexto_peruano` 35%, `geo_peru` 30%, `jerga_peruana` 35%.
- Etiquetado: `1` indica posible signo lingüístico asociado a depresión; `0` indica publicación sin esa señal.
- Filtro de consulta aplicado: las llamadas a X API se construyen desde `scripts/experiments/config/x_peru_queries.json`; los n-gramas consultados viven en `scripts/experiments/config/x_peru_ngrams.json`.
- Repetición máxima observada en el dataset final:
{ngram_lines}
- Criterios de coherencia: cada post representa una situación completa de X/Twitter, sin mezclar ubicaciones incompatibles, con contexto peruano cotidiano y estilo informal cuando corresponde.
- Reglas de anonimización aplicadas: menciones, URLs, emails y teléfonos reemplazados por marcadores; saltos de línea y espacios repetidos normalizados.
- Reglas de normalización aplicadas: minúsculas, espacios normalizados, abreviaturas frecuentes expandidas y repeticiones excesivas reducidas.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def confirm_live_run(
    *,
    target_total: int,
    max_api_calls: int,
    queries: list[QueryConfig],
    output_path: Path,
) -> bool:
    print("LIVE collection requested.")
    print(f"target-total: {target_total}")
    print(f"max-api-calls: {max_api_calls}")
    print("queries a ejecutar:")
    for item in queries:
        print(f"- {item.query_group}: {len(item.effective_queries)} lotes, {len(item.query_ngrams)} n-gramas")
    print(f"archivo de salida: {output_path}")
    print("ADVERTENCIA: esta ejecución consumirá créditos de X API.")
    answer = input("Type YES to continue: ")
    return answer == "YES"


def process_tweet(
    *,
    tweet: dict[str, Any],
    query: QueryConfig,
    seen_hashes: set[str],
    next_id_number: int,
) -> tuple[dict[str, Any] | None, str]:
    original_text = str(tweet.get("text") or "")
    if not matches_query_ngrams(original_text, query):
        return None, "missing_query_ngram"

    metadata = {
        "possibly_sensitive": tweet.get("possibly_sensitive"),
        "lang": tweet.get("lang"),
        "has_geo": bool(tweet.get("geo")),
    }
    keep, reason = should_keep_post(original_text, metadata, seen_hashes)
    if not keep:
        return None, reason

    anonymized = anonymize_text(original_text)
    normalized = normalize_text(anonymized)
    word_count = len(normalized.split())
    row = {
        "id_internal": next_internal_id(next_id_number),
        "query_group": query.query_group,
        "context_signal": query.context_signal,
        "text_anonymized": anonymized,
        "text_normalized": normalized,
        "word_count": word_count,
    }
    return row, "kept"


def run_dry_run(
    *,
    target_total: int,
    queries: list[QueryConfig],
    target_by_group: dict[str, int],
) -> None:
    print("Dry-run: no se llamará a X API.")
    print(f"target-total: {target_total}")
    print(f"archivo de queries: {QUERY_CONFIG_PATH}")
    print(f"archivo de salida: {OUTPUT_CSV_PATH}")
    for query in queries:
        print(
            f"- {query.query_group}: target={target_by_group[query.query_group]}, "
            f"context_signal={query.context_signal}, ngrams={len(query.query_ngrams)}, "
            f"query_batches={len(query.effective_queries)}"
        )
        for index, query_text in enumerate(query.effective_queries, start=1):
            print(f"  batch {index}: {query_text}")

    collected_at = collection_timestamp()
    write_csv([])
    write_log([])
    write_report(
        collected_at=collected_at,
        target_total=target_total,
        raw_count=0,
        final_count=0,
        api_calls=0,
        group_counts={},
        total_discarded=0,
    )


def run_dataset_build(*, target_total: int, queries: list[QueryConfig], target_by_group: dict[str, int]) -> None:
    """Validate and document the current supervised X-Peru dataset."""
    expected_total = sum(X_CATEGORY_COUNTS.values())
    expected_by_group = dict(X_CATEGORY_COUNTS)
    if target_total != expected_total:
        raise ValueError(
            f"--build-dataset uses the thesis dataset size {expected_total}; "
            f"received --target-total={target_total}."
        )

    configured_groups = {query.query_group for query in queries}
    expected_groups = set(expected_by_group)
    if configured_groups != expected_groups:
        raise ValueError(
            "x_peru_queries.json must keep the same groups used by the current dataset: "
            f"{sorted(expected_groups)}"
        )
    if target_by_group != expected_by_group:
        raise ValueError(
            "Query ratios no longer match the current dataset distribution. "
            f"Expected {expected_by_group}, got {target_by_group}."
        )

    if not CURATED_OUTPUT_CSV_PATH.exists():
        raise ValueError(
            "No labeled X-Peru dataset found. First collect posts with --live, "
            f"label them, and save the supervised CSV at {CURATED_OUTPUT_CSV_PATH}."
        )

    frame = pd.read_csv(CURATED_OUTPUT_CSV_PATH)
    missing = [column for column in CURATED_CSV_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Labeled X-Peru CSV is missing columns: {missing}")
    frame = frame[CURATED_CSV_COLUMNS].copy()
    if len(frame) != expected_total:
        raise ValueError(f"Labeled X-Peru CSV must contain {expected_total} rows; found {len(frame)}.")
    group_counts = frame.groupby("query_group").size().to_dict()
    if group_counts != expected_by_group:
        raise ValueError(f"Labeled X-Peru group counts mismatch: {group_counts}")
    label_values = set(frame["label_binary"].dropna().astype(int).unique())
    if label_values != {0, 1}:
        raise ValueError(f"Labeled X-Peru must contain labels 0 and 1; found {sorted(label_values)}")

    rows = frame[CURATED_CSV_COLUMNS].to_dict(orient="records")
    write_log(
        [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "mode": "validate_labeled_dataset",
                "source": str(CURATED_OUTPUT_CSV_PATH),
                "output": str(CURATED_OUTPUT_CSV_PATH),
                "rows": len(rows),
                "group_counts": group_counts,
                "label_counts": frame.groupby("label_binary").size().to_dict(),
                "query_config": str(QUERY_CONFIG_PATH),
                "ngram_batch_size": {
                    query.query_group: query.ngram_batch_size
                    for query in queries
                },
                "query_ngrams": {
                    query.query_group: list(query.query_ngrams)
                    for query in queries
                },
            }
        ]
    )
    write_curated_report(
        built_at=collection_timestamp(),
        rows=rows,
        group_counts=group_counts,
        label_counts=frame.groupby("label_binary").size().to_dict(),
        ngram_summary=summarize_ngrams(rows),
    )
    print(f"Dataset supervisado validado en: {CURATED_OUTPUT_CSV_PATH}")
    print(f"Reporte actualizado en: {REPORT_PATH}")


def run_live(
    *,
    target_total: int,
    max_api_calls: int,
    queries: list[QueryConfig],
    target_by_group: dict[str, int],
) -> None:
    if max_api_calls <= 0:
        raise ValueError("--max-api-calls must be greater than 0 when using --live.")
    if not confirm_live_run(
        target_total=target_total,
        max_api_calls=max_api_calls,
        queries=queries,
        output_path=OUTPUT_CSV_PATH,
    ):
        print("Cancelled. No API calls were made.")
        return

    try:
        from dotenv import load_dotenv
        from tqdm import tqdm
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing live collection dependency. Run: pip install -r requirements.txt"
        ) from exc

    from services.x_api_client import XApiClient, XApiError, XRateLimitError

    load_dotenv(PROJECT_ROOT / ".env")
    import os

    client = XApiClient(os.getenv("X_BEARER_TOKEN", ""))
    rows: list[dict[str, Any]] = []
    log_entries: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    stats = CollectionStats()
    group_counts: defaultdict[str, int] = defaultdict(int)
    next_id_number = 1

    progress = tqdm(total=target_total, desc="Collecting", unit="post")
    try:
        for query in queries:
            group_target = target_by_group[query.query_group]
            if group_counts[query.query_group] >= group_target:
                continue

            for query_batch_index, (query_text, query_batch_ngrams) in enumerate(
                query.effective_query_batches,
                start=1,
            ):
                if (
                    len(rows) >= target_total
                    or group_counts[query.query_group] >= group_target
                    or stats.api_calls >= max_api_calls
                ):
                    break

                next_token: str | None = None
                while (
                    len(rows) < target_total
                    and group_counts[query.query_group] < group_target
                    and stats.api_calls < max_api_calls
                ):
                    stats.api_calls += 1
                    discard_reasons: Counter[str] = Counter()
                    kept_this_call = 0
                    result_count = 0

                    try:
                        result = client.search_recent(query_text, next_token=next_token)
                        result_count = result.result_count
                        stats.raw_count += result.result_count
                    except XRateLimitError as exc:
                        stats.stopped_by_rate_limit = True
                        discard_reasons["rate_limit"] += 1
                        log_entries.append(
                            build_log_entry(
                                query_group=query.query_group,
                                query_text=query_text,
                                query_batch_index=query_batch_index,
                                query_ngrams=query_batch_ngrams,
                                api_call_number=stats.api_calls,
                                result_count=0,
                                kept_count=0,
                                discarded_count=0,
                                discard_reason_counts=discard_reasons,
                                reached_target_total=len(rows) >= target_total,
                                reached_max_api_calls=stats.api_calls >= max_api_calls,
                            )
                        )
                        print(str(exc))
                        return
                    except XApiError as exc:
                        stats.stopped_by_error = str(exc)
                        discard_reasons["api_error"] += 1
                        log_entries.append(
                            build_log_entry(
                                query_group=query.query_group,
                                query_text=query_text,
                                query_batch_index=query_batch_index,
                                query_ngrams=query_batch_ngrams,
                                api_call_number=stats.api_calls,
                                result_count=0,
                                kept_count=0,
                                discarded_count=0,
                                discard_reason_counts=discard_reasons,
                                reached_target_total=len(rows) >= target_total,
                                reached_max_api_calls=stats.api_calls >= max_api_calls,
                            )
                        )
                        print(str(exc))
                        return

                    for tweet in result.tweets:
                        if len(rows) >= target_total or group_counts[query.query_group] >= group_target:
                            break
                        row, reason = process_tweet(
                            tweet=tweet,
                            query=query,
                            seen_hashes=seen_hashes,
                            next_id_number=next_id_number,
                        )
                        if row is None:
                            discard_reasons[reason] += 1
                            continue
                        rows.append(row)
                        group_counts[query.query_group] += 1
                        kept_this_call += 1
                        next_id_number += 1
                        progress.update(1)

                    discarded_count = result_count - kept_this_call
                    for _missing_reason in range(max(0, discarded_count - sum(discard_reasons.values()))):
                        discard_reasons["not_needed_after_target"] += 1

                    next_token = result.next_token
                    log_entries.append(
                        build_log_entry(
                            query_group=query.query_group,
                            query_text=query_text,
                            query_batch_index=query_batch_index,
                            query_ngrams=query_batch_ngrams,
                            api_call_number=stats.api_calls,
                            result_count=result_count,
                            kept_count=kept_this_call,
                            discarded_count=discarded_count,
                            discard_reason_counts=discard_reasons,
                            reached_target_total=len(rows) >= target_total,
                            reached_max_api_calls=stats.api_calls >= max_api_calls,
                        )
                    )

                    if not next_token:
                        break
    finally:
        progress.close()
        collected_at = collection_timestamp()
        write_csv(rows)
        write_log(log_entries)
        write_report(
            collected_at=collected_at,
            target_total=target_total,
            raw_count=stats.raw_count,
            final_count=len(rows),
            api_calls=stats.api_calls,
            group_counts=dict(group_counts),
            total_discarded=max(0, stats.raw_count - len(rows)),
        )


def build_log_entry(
    *,
    query_group: str,
    query_text: str,
    query_batch_index: int,
    query_ngrams: tuple[str, ...],
    api_call_number: int,
    result_count: int,
    kept_count: int,
    discarded_count: int,
    discard_reason_counts: Counter[str],
    reached_target_total: bool,
    reached_max_api_calls: bool,
) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query_group": query_group,
        "query_text": query_text,
        "query_batch_index": query_batch_index,
        "query_ngrams": list(query_ngrams),
        "api_call_number": api_call_number,
        "result_count": result_count,
        "kept_count": kept_count,
        "discarded_count": discarded_count,
        "discard_reason_counts": dict(discard_reason_counts),
        "reached_target_total": reached_target_total,
        "reached_max_api_calls": reached_max_api_calls,
    }


def main() -> int:
    args = parse_args()
    if args.target_total <= 0:
        raise ValueError("--target-total must be greater than 0.")

    ensure_output_dirs()
    queries = load_queries(QUERY_CONFIG_PATH)
    target_by_group = allocate_targets(queries, args.target_total)

    if args.live:
        run_live(
            target_total=args.target_total,
            max_api_calls=args.max_api_calls,
            queries=queries,
            target_by_group=target_by_group,
        )
    elif args.build_dataset:
        run_dataset_build(
            target_total=args.target_total,
            queries=queries,
            target_by_group=target_by_group,
        )
    else:
        run_dry_run(
            target_total=args.target_total,
            queries=queries,
            target_by_group=target_by_group,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
