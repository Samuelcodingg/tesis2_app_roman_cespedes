"""Filtering rules for public texts before dataset persistence."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass


# Listas simples para descartar textos que no aportan a la tarea o introducen ruido.
ADULT_BLOCKLIST = [
    "porno",
    "porn",
    "xxx",
    "travesti",
    "femboy",
    "crossdresser",
    "lenceria",
    "onlyfans",
    "pack",
    "cogidas",
    "gemidos",
]
SPAM_BLOCKLIST = [
    "sorteo",
    "gana dinero",
    "promoción",
    "descuento",
    "compra aquí",
    "suscríbete",
    "link en bio",
]
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HASHTAG_RE = re.compile(r"(?<!\w)#\w+")
WORD_RE = re.compile(r"\b[\wáéíóúñü]+\b", re.IGNORECASE)
SCORE_ONLY_RE = re.compile(
    r"^\s*[\w\sáéíóúñü.-]{2,40}\s+\d+\s*[-:]\s*\d+\s+[\w\sáéíóúñü.-]{2,40}\s*$",
    re.IGNORECASE,
)
MEDIA_DEPENDENT_PHRASES = (
    "miren esto",
    "mira esto",
    "vean esto",
    "ver video",
    "en la foto",
    "esta imagen",
    "sin palabras",
)


@dataclass(frozen=True)
class FilterResult:
    keep: bool
    reason: str


def _fold(text: str) -> str:
    """Reduce variaciones de mayusculas y tildes para comparar textos.

    Args:
        text: Texto que sera usado en reglas de filtrado.

    Returns:
        Cadena en minusculas y sin marcas diacriticas.
    """
    folded = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in folded if not unicodedata.combining(char))


def stable_hash(value: str) -> str:
    """Genera una huella estable para detectar duplicados.

    Args:
        value: Texto o firma normalizada.

    Returns:
        Hash SHA-256 en hexadecimal.
    """
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def near_duplicate_signature(text: str) -> str:
    """Construye una firma flexible para detectar casi duplicados.

    Args:
        text: Texto original antes de persistirlo en el dataset.

    Returns:
        Version plegada del texto sin URLs, menciones ni puntuacion fuerte, util
        para comparar publicaciones similares.
    """
    folded = _fold(text)
    folded = re.sub(r"https?://\S+|www\.\S+", "", folded)
    folded = re.sub(r"@\w+", "", folded)
    folded = re.sub(r"[^\w\sáéíóúñü]", " ", folded)
    return re.sub(r"\s+", " ", folded).strip()


def should_keep_text(
    text: str,
    *,
    seen_hashes: set[str] | None = None,
    metadata: dict | None = None,
    reject_urls: bool = False,
    min_words: int = 5,
) -> FilterResult:
    """Evalua si un texto cumple las reglas minimas de calidad del corpus.

    Args:
        text: Texto a evaluar.
        seen_hashes: Conjunto mutable usado para registrar duplicados exactos y
            casi duplicados durante una corrida del pipeline.
        metadata: Metadatos externos del post, por ejemplo `possibly_sensitive`.
        reject_urls: Si es True, descarta textos que contengan enlaces.
        min_words: Cantidad minima de palabras requeridas.

    Returns:
        `FilterResult` con `keep=True` si el texto se conserva o `keep=False`
        junto con la razon de descarte.
    """
    metadata = metadata or {}
    if metadata.get("possibly_sensitive") is True:
        return FilterResult(False, "possibly_sensitive")

    clean_text = str(text).strip()
    if not clean_text:
        return FilterResult(False, "empty_text")

    words = WORD_RE.findall(clean_text)
    if len(words) < min_words:
        return FilterResult(False, "less_than_5_words")

    if reject_urls and URL_RE.search(clean_text):
        return FilterResult(False, "contains_url")

    if len(HASHTAG_RE.findall(clean_text)) > 5:
        return FilterResult(False, "too_many_hashtags")

    folded = _fold(clean_text)
    if any(term in folded for term in (_fold(item) for item in ADULT_BLOCKLIST)):
        return FilterResult(False, "adult_explicit_content")

    if any(term in folded for term in (_fold(item) for item in SPAM_BLOCKLIST)):
        return FilterResult(False, "spam_or_promotion")

    if SCORE_ONLY_RE.match(clean_text):
        return FilterResult(False, "sports_score_only")

    if any(phrase in folded for phrase in MEDIA_DEPENDENT_PHRASES):
        return FilterResult(False, "media_dependent")

    if seen_hashes is not None:
        # Se registran duplicados exactos y casi duplicados para no sesgar el dataset.
        exact_key = f"exact:{stable_hash(clean_text)}"
        if exact_key in seen_hashes:
            return FilterResult(False, "duplicate_exact")

        near_signature = near_duplicate_signature(clean_text)
        near_key = f"near:{stable_hash(near_signature)}"
        if near_signature and near_key in seen_hashes:
            return FilterResult(False, "duplicate_near")

        seen_hashes.add(exact_key)
        if near_signature:
            seen_hashes.add(near_key)

    return FilterResult(True, "kept")


def should_keep_post(text: str, metadata: dict, seen_hashes: set[str]) -> tuple[bool, str]:
    """Adapta `should_keep_text` al formato usado por el recolector X-Peru.

    Args:
        text: Texto del post recolectado.
        metadata: Metadatos devueltos por la fuente de datos.
        seen_hashes: Registro compartido para evitar duplicados.

    Returns:
        Tupla `(keep, reason)` compatible con el script de recoleccion.
    """
    result = should_keep_text(
        text,
        seen_hashes=seen_hashes,
        metadata=metadata,
        reject_urls=True,
        min_words=5,
    )
    return result.keep, result.reason

