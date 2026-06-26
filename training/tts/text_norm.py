"""Text normalization + Character Error Rate helpers for ASR verification.

Extracted verbatim from ``record_web.py`` (behavior-preserving). Pure string
math — no FastAPI dependency — re-imported back into ``record_web.py`` for the
preprocess routes.
"""

import re


def _int_to_words(n: int) -> str:
    """Convert integer to English words (0 to 999,999,999)."""
    if n == 0:
        return "zero"
    if n < 0:
        return "minus " + _int_to_words(-n)
    ones = [
        "",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    parts = []
    if n >= 1_000_000:
        parts.append(_int_to_words(n // 1_000_000) + " million")
        n %= 1_000_000
    if n >= 1000:
        parts.append(_int_to_words(n // 1000) + " thousand")
        n %= 1000
    if n >= 100:
        parts.append(ones[n // 100] + " hundred")
        n %= 100
    if n >= 20:
        parts.append(tens[n // 10] + (" " + ones[n % 10] if n % 10 else ""))
    elif n > 0:
        parts.append(ones[n])
    return " ".join(parts)


def _normalize_for_cer(text: str) -> str:
    """Normalize text so digit forms and word forms compare equal."""
    text = text.lower()
    text = re.sub(r"(\d),(\d)", r"\1\2", text)
    text = re.sub(r"(\d)\s*%", r"\1 percent", text)
    text = re.sub(r"\$\s*(\d)", r"\1 dollars", text)

    def _decimal_to_words(m):
        whole_w = _int_to_words(int(m.group(1)))
        frac_w = _int_to_words(int(m.group(2)))
        return whole_w + " point " + frac_w

    text = re.sub(r"\b(\d+)\.(\d+)\b", _decimal_to_words, text)

    ordinal_special = {
        1: "first",
        2: "second",
        3: "third",
        5: "fifth",
        8: "eighth",
        9: "ninth",
        12: "twelfth",
    }
    irregular_last = {
        "one": "first",
        "two": "second",
        "three": "third",
        "five": "fifth",
        "eight": "eighth",
        "nine": "ninth",
        "twelve": "twelfth",
    }

    def _ordinal_to_words(m):
        n = int(m.group(1))
        if n in ordinal_special:
            return ordinal_special[n]
        w = _int_to_words(n)
        prefix, last = (w.rsplit(" ", 1) + [""])[:2] if " " in w else ("", w)
        if last in irregular_last:
            last = irregular_last[last]
        elif last.endswith("y"):
            last = last[:-1] + "ieth"
        else:
            last = last + "th"
        return (prefix + " " + last).strip()

    text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", _ordinal_to_words, text)

    text = re.sub(r"\b\d+\b", lambda m: _int_to_words(int(m.group())), text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate via edit distance, with number normalization."""
    ref = _normalize_for_cer(reference)
    hyp = _normalize_for_cer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            ins = dp[j] + 1
            delete = dp[j - 1] + 1
            sub = prev + (0 if ref[i - 1] == hyp[j - 1] else 1)
            prev = dp[j]
            dp[j] = min(ins, delete, sub)
    return dp[m] / n
