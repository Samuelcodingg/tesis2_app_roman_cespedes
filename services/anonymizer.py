"""Text anonymization helpers."""

from __future__ import annotations

import re


# Patrones de identificadores directos que no deben conservarse en los textos.
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<![\w@])@[\w_]{1,30}")
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?51[\s.-]*)?(?:9[\s.-]*)?\d(?:[\s.-]*\d){6,8}(?!\d)"
)
WHITESPACE_RE = re.compile(r"\s+")


def anonymize_text(text: str) -> str:
    """Reemplaza identificadores directos sin destruir el contexto textual.

    Args:
        text: Texto original proveniente de dataset o entrada manual.

    Returns:
        Texto con URLs, correos, menciones y telefonos sustituidos por etiquetas
        genericas como `<URL>`, `<EMAIL>`, `<USUARIO>` y `<TELEFONO>`.
    """
    anonymized = str(text).replace("\n", " ").replace("\r", " ")
    anonymized = URL_RE.sub("<URL>", anonymized)
    anonymized = EMAIL_RE.sub("<EMAIL>", anonymized)
    anonymized = MENTION_RE.sub("<USUARIO>", anonymized)
    anonymized = PHONE_RE.sub("<TELEFONO>", anonymized)
    return WHITESPACE_RE.sub(" ", anonymized).strip()

