"""Deterministic Inference-Time Unicode Normalization Pipeline.

Strict 4-stage pipeline:
1. Map Cyrillic, Greek, fullwidth, and stylized Latin homoglyphs, smart quotes, dashes, fractions to ASCII.
2. NFKD decomposition, strip combining marks, recompose with NFC.
3. Strip all Unicode format characters (category Cf: ZWSP, ZWJ, ZWNJ, BOM, RLM/LRM).
4. Collapse repeated whitespace into single spaces and trim edges.
"""

import unicodedata
try:
    import regex as re
except ImportError:
    import re

# Common homoglyph mappings (Cyrillic, Greek, Math/Stylized, Fullwidth -> ASCII Latin)
HOMOGLYPH_MAP = {
    # Cyrillic homoglyphs
    "а": "a", "А": "A", "с": "c", "С": "C", "е": "e", "Е": "E",
    "о": "o", "О": "O", "р": "p", "Р": "P", "х": "x", "Х": "X",
    "у": "y", "У": "Y", "і": "i", "І": "I", "ј": "j", "Ј": "J",
    "ѕ": "s", "Ѕ": "S", "ԁ": "d", "Ԃ": "D", "ԛ": "q", "Ԛ": "Q",
    "ԝ": "w", "Ԝ": "W", "п": "n", "т": "m", "В": "B", "Н": "H",
    "М": "M", "Т": "T", "К": "K",
    # Greek homoglyphs
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I",
    "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T",
    "Υ": "Y", "Χ": "X", "ο": "o", "ν": "v", "ι": "i", "κ": "k",
    # Smart quotes & dashes
    "“": '"', "”": '"', "‘": "'", "’": "'", "‚": "'", "„": '"',
    "–": "-", "—": "-", "―": "-", "−": "-", "‒": "-", "‑": "-",
    "…": "...",
    # Common fractions
    "½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3",
}


def normalize_text_inference(raw_text: str) -> str:
    """Executes deterministic 4-stage normalization pipeline in strict order."""
    if not raw_text:
        return ""

    # Stage 1: Homoglyph and character substitution
    chars = []
    for ch in raw_text:
        # Check explicit homoglyph table
        if ch in HOMOGLYPH_MAP:
            chars.append(HOMOGLYPH_MAP[ch])
        else:
            # Check fullwidth / stylized Latin (e.g. U+FF01-U+FF5E)
            code = ord(ch)
            if 0xFF01 <= code <= 0xFF5E:
                chars.append(chr(code - 0xFEE0))
            else:
                chars.append(ch)
    text_s1 = "".join(chars)

    # Stage 2: NFKD decomposition, strip combining marks (Mn, Mc, Me), recompose NFC
    nfkd = unicodedata.normalize("NFKD", text_s1)
    stripped_combining = "".join(
        c for c in nfkd if not unicodedata.category(c).startswith("M")
    )
    text_s2 = unicodedata.normalize("NFC", stripped_combining)

    # Stage 3: Strip Unicode format characters (Category 'Cf': ZWSP, ZWJ, ZWNJ, BOM, RLM, LRM)
    text_s3 = "".join(
        c for c in text_s2 if unicodedata.category(c) != "Cf" and c not in {
            "\u200B", "\u200C", "\u200D", "\uFEFF", "\u200E", "\u200F",
            "\u202A", "\u202B", "\u202C", "\u202D", "\u202E",
        }
    )

    # Stage 4: Collapse repeated whitespace into single space and trim edges
    text_s4 = re.sub(r"[ \t\f\v\r\n]+", " ", text_s3)
    return text_s4.strip()
