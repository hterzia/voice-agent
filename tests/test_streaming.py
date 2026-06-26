"""Tests for the text streaming flusher and crossfade utilities."""

from __future__ import annotations

import numpy as np

from src.pipeline.streaming import TextFlusher, crossfade, is_predominantly_non_latin


class TestIspredominantlyNonLatin:
    """Tests for the is_predominantly_non_latin script-detection helper."""

    def test_chinese_cjk_returns_true(self) -> None:
        """Chinese characters are non-ASCII alphabetic — should be dropped."""
        assert is_predominantly_non_latin("就是。") is True

    def test_english_sentence_returns_false(self) -> None:
        """Ordinary English is all ASCII — must NOT be dropped."""
        assert is_predominantly_non_latin("What are you talking about?") is False

    def test_cafe_with_accent_returns_false(self) -> None:
        """café: 1 of 4 alpha chars is non-ASCII (0.25 < 0.5) — keep."""
        assert is_predominantly_non_latin("café") is False

    def test_empty_string_returns_false(self) -> None:
        """Empty string has zero alphabetic chars — return False, not an error."""
        assert is_predominantly_non_latin("") is False

    def test_arabic_returns_true(self) -> None:
        """Arabic is non-Latin script — should be dropped."""
        assert is_predominantly_non_latin("مرحبا") is True

    def test_punctuation_only_returns_false(self) -> None:
        """No alphabetic chars at all — return False (no evidence of non-Latin)."""
        assert is_predominantly_non_latin("...!?") is False

    def test_mixed_mostly_latin_returns_false(self) -> None:
        """Mostly English with one non-ASCII letter — below threshold, keep."""
        assert is_predominantly_non_latin("Hello wörld") is False

    def test_mixed_mostly_non_latin_returns_true(self) -> None:
        """Majority CJK with a single Latin char — above 0.5 threshold, drop."""
        # 你好吗 = 3 non-ASCII alpha, a = 1 ASCII alpha → 3/4 = 0.75 > 0.5
        assert is_predominantly_non_latin("你好吗 a") is True

    def test_custom_threshold(self) -> None:
        """threshold=0.0 means any non-ASCII alpha triggers True."""
        assert is_predominantly_non_latin("café", threshold=0.0) is True

    def test_numbers_and_spaces_no_alpha(self) -> None:
        """Digits and spaces are not alphabetic — return False."""
        assert is_predominantly_non_latin("1234 5678") is False


class TestTextFlusher:
    """Suite covering flush conditions, tag stripping, and state reset."""

    def test_flush_after_first_words(self) -> None:
        """At the word cap the complete-word prefix flushes; the trailing
        in-progress word ("world", no trailing space yet) defers so TTS never
        receives a partial word. "world" then completes via flush_remaining."""
        flusher = TextFlusher(first_flush_words=2)

        result = flusher.feed("Hello")
        assert result is None

        result = flusher.feed(" world")
        assert result == "Hello"
        assert flusher.flush_remaining() == "world"

    def test_flush_on_sentence_boundary(self) -> None:
        """After the first flush, subsequent flushes fire on sentence end."""
        flusher = TextFlusher(first_flush_words=2)

        # Trigger first flush ("Hello"; "world" defers as the in-progress word).
        flusher.feed("Hello")
        flusher.feed(" world")

        # Accumulate tokens that do not end a sentence.
        result = flusher.feed(" This is")
        assert result is None

        result = flusher.feed(" great")
        assert result is None

        # Sentence-ending punctuation triggers the flush; the deferred "world"
        # leads the segment (correct words, in order).
        result = flusher.feed(".")
        assert result == "world This is great."

    def test_flush_remaining(self) -> None:
        """flush_remaining returns leftover text that hasn't been flushed."""
        flusher = TextFlusher(first_flush_words=2)

        flusher.feed("Hello")
        flusher.feed(" world")  # first flush "Hello"; "world" defers

        flusher.feed(" leftover text")

        result = flusher.flush_remaining()
        assert result == "world leftover text"

    def test_flush_remaining_empty(self) -> None:
        """flush_remaining returns None when the buffer is empty."""
        flusher = TextFlusher(first_flush_words=2)

        result = flusher.flush_remaining()
        assert result is None

    def test_no_interrupt_tag_stripping(self) -> None:
        """<no_interrupt> and </no_interrupt> tags are stripped from output."""
        flusher = TextFlusher(first_flush_words=2)

        flusher.feed("<no_interrupt>Hello")
        # Word cap fires; "Hello" flushes (tags stripped), "world</no_interrupt>"
        # defers as the in-progress word and is drained by flush_remaining.
        seg1 = flusher.feed(" world</no_interrupt>")
        seg2 = flusher.flush_remaining()

        for seg in (seg1, seg2):
            assert seg is not None
            assert "<no_interrupt>" not in seg
            assert "</no_interrupt>" not in seg
        assert f"{seg1} {seg2}" == "Hello world"

    def test_flush_remaining_trailing_punctuation(self) -> None:
        """flush_remaining must not drop trailing punctuation-only fragments."""
        flusher = TextFlusher(first_flush_words=2)

        # Trigger first flush.
        flusher.feed("Hello")
        flusher.feed(" world")

        # Accumulate text ending with a standalone period. ("world" was the
        # deferred in-progress word from the first flush, so it leads here.)
        flusher.feed(" Goodbye")
        # The period triggers a sentence-boundary flush inside feed().
        result = flusher.feed(".")
        assert result == "world Goodbye."

        # Now simulate LLM ending with a standalone period after non-boundary text.
        flusher.feed(" Final words")
        flusher.feed(" here")
        # No sentence boundary yet — nothing flushed.

        # Feed a standalone period that does NOT form a sentence boundary
        # with preceding text (it does here, but test the remaining path).
        result = flusher.feed(".")
        assert result == "Final words here."

        # The real edge case: text followed by period as separate final token
        # where flush_remaining must capture it.
        flusher.feed(" Last")
        assert flusher.feed(" part") is None
        # Simulate LLM stream ending — period arrives then stream ends
        assert flusher.feed(".") == "Last part."

        # Verify flush_remaining returns None when nothing is left
        assert flusher.flush_remaining() is None

    def test_flush_remaining_standalone_trailing_period(self) -> None:
        """Edge case: LLM output ends with a lone '.' after a sentence flush."""
        flusher = TextFlusher(first_flush_words=2)

        flusher.feed("Hello")
        flusher.feed(" world")  # first flush

        flusher.feed(" Sentence one")
        flusher.feed(".")  # flushes "Sentence one."

        # LLM emits a bare period as the very last token (e.g., abbreviation remnant)
        flusher.feed(".")
        # The period is punctuation-only — _flush stashes it.
        # flush_remaining must still return it.
        result = flusher.flush_remaining()
        assert result == "."

    def test_detect_no_interrupt(self) -> None:
        """Both enter and exit tags are detected correctly."""
        entered, exited = TextFlusher.detect_no_interrupt("<no_interrupt>some text</no_interrupt>")
        assert entered is True
        assert exited is True

        entered, exited = TextFlusher.detect_no_interrupt("plain text")
        assert entered is False
        assert exited is False

        entered, exited = TextFlusher.detect_no_interrupt("<no_interrupt>start")
        assert entered is True
        assert exited is False

        entered, exited = TextFlusher.detect_no_interrupt("end</no_interrupt>")
        assert entered is False
        assert exited is True

    def test_first_flush_on_clause_boundary(self) -> None:
        """First flush fires at a clause-boundary comma BEFORE the word cap."""
        flusher = TextFlusher(first_flush_words=8)

        result = flusher.feed("I'm")
        assert result is None

        result = flusher.feed(" doing")
        assert result is None

        # Comma at end of buffer triggers first flush before the 8-word cap.
        result = flusher.feed(" well,")
        assert result == "I'm doing well,"

    def test_first_flush_word_cap(self) -> None:
        """When no clause boundary appears, first flush fires at the word cap —
        but the in-progress trailing word is deferred (only complete words flush)."""
        flusher = TextFlusher(first_flush_words=3)

        assert flusher.feed("one") is None
        assert flusher.feed(" two") is None
        # Third token reaches the cap; "three" is still in progress (no trailing
        # whitespace), so the complete-word prefix flushes and "three" carries on.
        result = flusher.feed(" three")
        assert result == "one two"
        # "three" completes the turn via flush_remaining.
        assert flusher.flush_remaining() == "three"

    def test_word_cap_first_flush_never_splits_midword(self) -> None:
        """REGRESSION: the word-cap first flush must NOT emit a partial word when
        the LLM streams sub-word tokens (e.g. 'for' as ' f' + 'or'). This caused
        the audible 'something f- for you' artifact on calls. 'for' must stay whole."""
        flusher = TextFlusher(first_flush_words=8)
        tokens = [
            "You",
            " would",
            " like",
            " me",
            " to",
            " repeat",
            " something",
            " f",
            "or",
            " you",
            "?",
        ]
        segs = []
        for t in tokens:
            out = flusher.feed(t)
            if out:
                segs.append(out)
        tail = flusher.flush_remaining()
        if tail:
            segs.append(tail)

        # No segment may end mid-word: 'for' must appear whole in a single segment,
        # never split as a trailing 'f' in one segment + 'or' starting the next.
        assert any("for" in s for s in segs), f"'for' was split across segments: {segs}"
        assert not any(s.rstrip().endswith(" f") or s.rstrip() == "f" for s in segs), (
            f"a segment ended on the partial word 'f': {segs}"
        )
        # Round-trips to the original text (no characters lost, words intact).
        assert " ".join(s.strip() for s in segs) == "You would like me to repeat something for you?"

    # --- Observability counters: flush_count / first_flush_trigger ---

    def test_first_flush_trigger_word_cap(self) -> None:
        """first_flush_trigger == 'word_cap' when the cap fires before a boundary."""
        flusher = TextFlusher(first_flush_words=3)
        assert flusher.first_flush_trigger is None
        assert flusher.flush_count == 0

        flusher.feed("one")
        flusher.feed(" two")
        flusher.feed(" three")  # word cap reached, no punctuation

        assert flusher.first_flush_trigger == "word_cap"
        assert flusher.flush_count == 1

    def test_first_flush_trigger_boundary(self) -> None:
        """first_flush_trigger == 'boundary' when a clause comma fires first."""
        flusher = TextFlusher(first_flush_words=8)

        flusher.feed("I'm")
        flusher.feed(" doing")
        flusher.feed(" well,")  # comma boundary before the 8-word cap

        assert flusher.first_flush_trigger == "boundary"
        assert flusher.flush_count == 1

    def test_flush_count_counts_subsequent_flushes(self) -> None:
        """flush_count tallies every returned segment, including flush_remaining."""
        flusher = TextFlusher(first_flush_words=2)

        flusher.feed("Hello")
        flusher.feed(" world")  # first flush (1)
        flusher.feed(" Second sentence")
        flusher.feed(".")  # sentence-boundary flush (2)
        flusher.feed(" trailing words")
        assert flusher.flush_remaining() == "trailing words"  # final flush (3)

        assert flusher.flush_count == 3
        assert flusher.first_flush_trigger == "word_cap"

    def test_punctuation_only_fragment_does_not_count_as_first_flush(self) -> None:
        """A stashed punctuation-only fragment is not a completed first flush."""
        flusher = TextFlusher(first_flush_words=1)
        # First token is punctuation-only — _flush stashes it, returns None.
        assert flusher.feed(".") is None
        assert flusher.flush_count == 0
        assert flusher.first_flush_trigger is None
        # A real word arrives. The word-cap flush never splits mid-word, so the
        # flush completes once the word is terminated (here by its own period).
        result = flusher.feed("Hi.")
        assert result is not None and "Hi" in result
        assert flusher.flush_count == 1

    def test_reset_clears_counters(self) -> None:
        """reset() clears the observability counters for a reused flusher."""
        flusher = TextFlusher(first_flush_words=2)
        flusher.feed("Hello")
        flusher.feed(" world")
        assert flusher.flush_count == 1
        assert flusher.first_flush_trigger == "word_cap"

        flusher.reset()
        assert flusher.flush_count == 0
        assert flusher.first_flush_trigger is None


class TestCrossfade:
    """Suite covering the audio crossfade utility."""

    def test_crossfade(self) -> None:
        """Result length is correct and middle overlap region is interpolated."""
        a = np.ones(200, dtype=np.float32)
        b = np.zeros(200, dtype=np.float32)
        overlap = 120

        result = crossfade(a, b, overlap=overlap)

        # Length: len(a) + len(b) - overlap = 200 + 200 - 120 = 280
        assert len(result) == 280

        # The overlap region should contain interpolated values (not all 0 or 1).
        overlap_region = result[80:200]  # a[:-overlap] is 80 samples, so overlap starts at 80
        assert np.any(overlap_region > 0.0)
        assert np.any(overlap_region < 1.0)

        # The midpoint of the overlap should be close to 0.5.
        midpoint_idx = 80 + overlap // 2
        assert abs(result[midpoint_idx] - 0.5) < 0.1

    def test_crossfade_zero_overlap(self) -> None:
        """Zero overlap simply concatenates the arrays."""
        a = np.ones(50, dtype=np.float32)
        b = np.zeros(50, dtype=np.float32)

        result = crossfade(a, b, overlap=0)
        assert len(result) == 100
        np.testing.assert_array_equal(result[:50], a)
        np.testing.assert_array_equal(result[50:], b)

    def test_crossfade_too_short(self) -> None:
        """When an array is shorter than overlap, just concatenate."""
        a = np.ones(10, dtype=np.float32)
        b = np.zeros(200, dtype=np.float32)

        result = crossfade(a, b, overlap=120)
        assert len(result) == 210
