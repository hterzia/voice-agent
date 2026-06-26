"""Text streaming flusher and audio crossfade utilities for the voice agent pipeline."""

from __future__ import annotations

import re

import numpy as np


def is_predominantly_non_latin(text: str, threshold: float = 0.5) -> bool:
    """Return True when the alphabetic content of *text* is mostly non-Latin.

    The decision is based on Unicode code points, not the ASR language tag.
    This tolerates the common mis-tagging of short English audio as Arabic /
    Hindi by Qwen3-ASR: real English text stays in the ASCII/Latin range and
    passes through; genuine CJK/Arabic/Devanagari etc. contains non-ASCII
    letters that are caught here.

    Parameters
    ----------
    text:
        The ASR transcript to inspect.
    threshold:
        Fraction of alphabetic characters that must be non-ASCII (``ord > 0x7F``)
        to return ``True``.  Default is ``0.5`` (majority rule).

    Returns
    -------
    bool
        ``True``  → caller should treat *text* as non-English and silently drop it.
        ``False`` → treat *text* as English (or undecidable) and process normally.

    Examples
    --------
    >>> is_predominantly_non_latin("就是。")
    True
    >>> is_predominantly_non_latin("What are you talking about?")
    False
    >>> is_predominantly_non_latin("café")
    False
    >>> is_predominantly_non_latin("")
    False
    """
    alpha_chars = [c for c in text if c.isalpha()]
    if not alpha_chars:
        return False
    non_ascii_count = sum(1 for c in alpha_chars if ord(c) > 0x7F)
    return (non_ascii_count / len(alpha_chars)) > threshold


class TextFlusher:
    """Accumulates LLM tokens and flushes complete text segments for TTS.

    First flush: fires at the first natural clause/sentence boundary (comma,
    period, semicolon, colon, exclamation mark, or question mark at the end of
    the buffer), OR when ``first_flush_words`` words have accumulated —
    whichever comes first.  ``first_flush_words`` acts as a latency safety cap:
    it bounds worst-case delay when the LLM starts with a long unpunctuated
    phrase.  Industry precedent: Pipecat SimpleTextAggregator, Deepgram TTS
    chunking docs.

    Subsequent flushes happen on sentence boundaries (period, exclamation mark,
    or question mark optionally followed by whitespace at the end of the buffer).

    ``<no_interrupt>`` / ``</no_interrupt>`` tags are always stripped from
    flushed text before it is returned.
    """

    _TAG_RE = re.compile(r"</?no_interrupt>")
    _SENTENCE_BOUNDARY_RE = re.compile(r"[.!?]\s*$")
    _FIRST_FLUSH_BOUNDARY_RE = re.compile(r"[,.;:!?]\s*$")

    def __init__(self, first_flush_words: int = 2) -> None:
        self.first_flush_words = first_flush_words
        self._buffer: str = ""
        self._first_flushed: bool = False
        # Observability counters (best-effort; read by the orchestrator at
        # turn end). flush_count = number of segments actually returned to the
        # caller (mid-stream feed() flushes + the final flush_remaining()).
        # first_flush_trigger = what caused the FIRST flush of the turn:
        # "boundary" (punctuation clause boundary) or "word_cap" (first_flush_words).
        self.flush_count: int = 0
        self.first_flush_trigger: str | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def feed(self, token: str) -> str | None:
        """Append *token* to the internal buffer and return flushed text
        when a flush condition is met, or ``None`` otherwise."""
        self._buffer += token

        if not self._first_flushed:
            at_boundary = bool(self._FIRST_FLUSH_BOUNDARY_RE.search(self._buffer))
            word_count = len(self._buffer.split())
            if at_boundary or word_count >= self.first_flush_words:
                # A clause boundary guarantees the last word is complete, so the
                # whole buffer is safe to flush. The word-cap fallback, however,
                # may fire while the trailing word is still mid-stream: the LLM
                # emits sub-word tokens, so a buffer like "...something f" (the
                # ' f' token of "for") would otherwise be flushed and spoken by
                # TTS as a stray letter. In that case flush only the complete-word
                # prefix and carry the in-progress word into the next segment.
                if at_boundary:
                    result = self._flush()
                else:
                    result = self._flush_complete_word_prefix()
                # If nothing flushed (punctuation-only fragment stashed back, or
                # no complete-word prefix yet), keep accumulating — don't treat
                # it as a completed first flush.
                if result is None:
                    return None
                # First real flush of the turn — record what triggered it.
                # Boundary wins when both conditions are true (punctuation is
                # the more specific signal).
                if self.first_flush_trigger is None:
                    self.first_flush_trigger = "boundary" if at_boundary else "word_cap"
                self.flush_count += 1
                return result
            return None

        # After first flush: flush on sentence boundary.
        if self._SENTENCE_BOUNDARY_RE.search(self._buffer):
            result = self._flush()
            if result is not None:
                self.flush_count += 1
            return result

        return None

    def flush_remaining(self) -> str | None:
        """Return any remaining buffered text and reset internal state.

        Returns ``None`` when the buffer is empty (after stripping tags)."""
        result = self._flush()
        # _flush() stashes punctuation-only fragments back into _buffer
        # (to prepend to the next chunk).  But there *is* no next chunk,
        # so drain any leftover unconditionally.
        if self._buffer:
            leftover = self._TAG_RE.sub("", self._buffer).strip()
            self._buffer = ""
            if leftover:
                result = f"{result}{leftover}" if result else leftover
        # Only the buffer/first-flush state resets here so a reused flusher
        # behaves correctly; the public observability counters (flush_count /
        # first_flush_trigger) intentionally persist so the orchestrator can
        # read them AFTER the final flush. Call reset() to clear them for reuse.
        self._first_flushed = False
        if result is not None:
            self.flush_count += 1
        return result

    def reset(self) -> None:
        """Reset all state, including the observability counters.

        ``flush_remaining`` already resets the buffer/first-flush state for a
        reused flusher but keeps the public counters so they can be read at
        turn end. Callers that reuse a single flusher across turns should call
        this to clear ``flush_count`` / ``first_flush_trigger`` for the new turn.
        """
        self._buffer = ""
        self._first_flushed = False
        self.flush_count = 0
        self.first_flush_trigger = None

    @staticmethod
    def detect_no_interrupt(text: str) -> tuple[bool, bool]:
        """Detect ``<no_interrupt>`` and ``</no_interrupt>`` tags in *text*.

        Returns a ``(entered, exited)`` tuple of booleans indicating whether
        the opening or closing tag was found.
        """
        entered = "<no_interrupt>" in text
        exited = "</no_interrupt>" in text
        return entered, exited

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _flush(self) -> str | None:
        """Strip tags, drain the buffer, and return the cleaned text.

        Returns ``None`` when nothing remains after stripping.
        Punctuation-only fragments (e.g. ``"."``) are prepended to the
        next buffer instead of being returned — sending them to TTS
        causes hallucinated audio on some voices."""
        text = self._TAG_RE.sub("", self._buffer).strip()
        self._buffer = ""
        if not text:
            return None
        # Keep punctuation-only text in the buffer so it gets prepended
        # to the next real chunk rather than sent to TTS alone.
        if not re.search(r"\w", text):
            self._buffer = text + " "
            return None
        self._first_flushed = True
        return text

    def _flush_complete_word_prefix(self) -> str | None:
        """Flush only the complete words, retaining any in-progress trailing word.

        Used by the word-cap first flush. The trailing run of non-whitespace
        characters may be a partial word (the LLM streams sub-word tokens), so
        it is split off and carried into the next chunk rather than flushed —
        preventing TTS from speaking a partial word as a stray letter.

        Returns the flushed prefix, or ``None`` when there is no complete-word
        prefix yet (e.g. the buffer is a single unbroken token)."""
        buf = self._buffer
        # If the buffer already ends at a word boundary, every word is complete.
        if not buf or buf[-1].isspace():
            return self._flush()
        # Find the start of the trailing in-progress word (last whitespace run).
        idx = len(buf)
        while idx > 0 and not buf[idx - 1].isspace():
            idx -= 1
        prefix, partial = buf[:idx], buf[idx:]
        # No actual word in the prefix (only whitespace/punctuation) — the sole
        # word is the in-progress trailing one, so there is nothing complete to
        # flush yet. Leave the buffer untouched and keep accumulating.
        if not re.search(r"\w", prefix):
            return None
        self._buffer = prefix
        result = self._flush()  # strips tags, sets _first_flushed, drains _buffer
        # Carry the deferred in-progress word into the next segment.
        self._buffer = partial + self._buffer
        return result


def crossfade(a: np.ndarray, b: np.ndarray, overlap: int = 120) -> np.ndarray:
    """Crossfade *overlap* samples between the end of *a* and start of *b*.

    The returned array has length ``len(a) + len(b) - overlap``.  If
    *overlap* is zero or either input is shorter than *overlap* samples,
    the arrays are simply concatenated.
    """
    if overlap <= 0 or len(a) < overlap or len(b) < overlap:
        return np.concatenate([a, b])

    fade_out = np.linspace(1.0, 0.0, overlap)
    fade_in = np.linspace(0.0, 1.0, overlap)

    blended = a[-overlap:] * fade_out + b[:overlap] * fade_in

    return np.concatenate([a[:-overlap], blended, b[overlap:]])
