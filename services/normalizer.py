"""Spanish text normalization helpers with Peruvian colloquial forms."""

from __future__ import annotations

import re
import unicodedata


WHITESPACE_RE = re.compile(r"\s+")
REPEATED_CHAR_RE = re.compile(r"([a-záéíóúñü])\1{2,}", re.IGNORECASE)
PUNCTUATION = ".,;:!?¡¿()[]{}\"'"
# Frases coloquiales peruanas que se normalizan antes de tokenizar.
PHRASE_MAP = {
    "asu mare": "expresión de asombro",
    "ala mela": "expresión de asombro",
    "a la mela": "expresión de asombro",
    "ni cagando": "de ninguna manera",
    "me llega": "me molesta",
    "me llega al pincho": "me molesta mucho",
    "que roche": "qué vergüenza",
    "palta causa": "vergüenza amigo",
}
# Diccionario de abreviaturas, jerga y escritura informal frecuente en redes.
SLANG_MAP = {
    "q": "que",
    "qe": "que",
    "k": "que",
    "ke": "que",
    "xq": "porque",
    "xk": "porque",
    "porq": "porque",
    "porqe": "porque",
    "pq": "porque",
    "pk": "porque",
    "pqe": "porque",
    "tmb": "también",
    "tmr": "expresión de frustración",
    "tb": "también",
    "bn": "bien",
    "bno": "bueno",
    "weno": "bueno",
    "wenas": "buenas",
    "ola": "hola",
    "toy": "estoy",
    "toi": "estoy",
    "stoy": "estoy",
    "tas": "estás",
    "stas": "estás",
    "ta": "está",
    "sta": "está",
    "toi": "estoy",
    "pa": "para",
    "p": "para",
    "ps": "pues",
    "px": "pues",
    "pe": "pues",
    "oe": "oye",
    "mano": "hermano",
    "causa": "amigo",
    "bro": "amigo",
    "amix": "amigo",
    "ntp": "no te preocupes",
    "npi": "no tengo idea",
    "nose": "no sé",
    "noc": "no sé",
    "ns": "no sé",
    "csm": "concha su madre",
    "ctm": "concha tu madre",
    "ptm": "puta madre",
    "asu": "expresión de asombro",
    "xvr": "chévere",
    "chevere": "chévere",
    "chvr": "chévere",
    "chvere": "chévere",
    "bacan": "bacán",
    "bakan": "bacán",
    "jato": "casa",
    "jatea": "duerme",
    "jatear": "dormir",
    "chamba": "trabajo",
    "chambear": "trabajar",
    "floro": "discurso",
    "florear": "convencer",
    "roche": "vergüenza",
    "palta": "vergüenza",
    "piña": "mala suerte",
    "pina": "mala suerte",
    "misio": "sin dinero",
    "manyas": "entiendes",
    "manya": "entiende",
    "manyaba": "entendía",
    "yapa": "extra",
    "flaca": "pareja",
    "flaco": "pareja",
    "jerma": "pareja",
    "gil": "pareja",
    "tonight": "esta noche",
    "finde": "fin de semana",
    "find": "fin de semana",
    "cel": "celular",
    "msj": "mensaje",
    "msgs": "mensajes",
    "dm": "mensaje directo",
    "wsp": "whatsapp",
    "wasap": "whatsapp",
    "wpp": "whatsapp",
    "fb": "facebook",
    "ig": "instagram",
    "tiktok": "tik tok",
    "tmp": "tampoco",
    "tampco": "tampoco",
    "dnd": "donde",
    "dnde": "donde",
    "nd": "nada",
    "na": "nada",
    "xfa": "por favor",
    "xfi": "por favor",
    "plis": "por favor",
    "pls": "por favor",
    "grax": "gracias",
    "grcs": "gracias",
    "thx": "gracias",
    "sorry": "perdón",
    "sry": "perdón",
    "perdon": "perdón",
    "tranki": "tranquilo",
    "tranqui": "tranquilo",
    "depre": "depresión",
    "ansieda": "ansiedad",
    "ansiedad": "ansiedad",
    "bajon": "bajón",
    "bajoneado": "bajoneado",
}


def _strip_token_for_lookup(token: str) -> str:
    """Prepara un token para buscarlo en el diccionario de jerga.

    Args:
        token: Palabra o expresion con posible puntuacion alrededor.

    Returns:
        Token normalizado en Unicode NFC y sin puntuacion externa.
    """
    return unicodedata.normalize("NFC", token.strip(PUNCTUATION))


def normalize_text(text: str) -> str:
    """Normaliza texto informal en espanol peruano para alimentar el modelo.

    Args:
        text: Texto anonimizado o crudo que puede contener abreviaturas, jerga,
            repeticiones de letras y expresiones coloquiales.

    Returns:
        Texto en minusculas, con repeticiones reducidas y equivalencias de jerga
        reemplazadas cuando aparecen en `PHRASE_MAP` o `SLANG_MAP`.
    """
    normalized = str(text).replace("\n", " ").replace("\r", " ").lower()
    normalized = REPEATED_CHAR_RE.sub(r"\1", normalized)
    # Primero se reemplazan frases completas para no partir expresiones idiomaticas.
    for phrase, replacement in PHRASE_MAP.items():
        normalized = re.sub(rf"\b{re.escape(phrase)}\b", replacement, normalized)
    tokens: list[str] = []

    for token in WHITESPACE_RE.split(normalized.strip()):
        lookup = _strip_token_for_lookup(token)
        replacement = SLANG_MAP.get(lookup)
        # Si el token no esta en el diccionario, se conserva como aparece.
        if replacement is None:
            tokens.append(token)
            continue

        prefix_len = len(token) - len(token.lstrip(PUNCTUATION))
        suffix_start = len(token.rstrip(PUNCTUATION))
        prefix = token[:prefix_len]
        suffix = token[suffix_start:]
        tokens.append(f"{prefix}{replacement}{suffix}")

    return WHITESPACE_RE.sub(" ", " ".join(tokens)).strip()
