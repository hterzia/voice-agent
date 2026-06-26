import numpy as np

from src.telephony.dtmf import DIGIT_WORDS, DTMF_FREQS, generate_dtmf


def test_generate_dtmf_shape():
    tone = generate_dtmf("1", duration_ms=250, sample_rate=24000)
    assert tone.shape == (6000,)
    assert tone.dtype == np.float32


def test_generate_dtmf_contains_correct_frequencies():
    tone = generate_dtmf("1", duration_ms=500, sample_rate=24000)
    fft = np.abs(np.fft.rfft(tone))
    freqs = np.fft.rfftfreq(len(tone), 1 / 24000)
    idx_697 = np.argmin(np.abs(freqs - 697))
    idx_1209 = np.argmin(np.abs(freqs - 1209))
    assert fft[idx_697] > fft.mean() * 10
    assert fft[idx_1209] > fft.mean() * 10


def test_generate_dtmf_invalid_digit():
    tone = generate_dtmf("X")
    assert len(tone) == 0


def test_all_digits_have_freqs():
    for digit in "1234567890*#":
        assert digit in DTMF_FREQS
        tone = generate_dtmf(digit)
        assert len(tone) > 0


def test_digit_words_mapping():
    assert DIGIT_WORDS["1"] == "one"
    assert DIGIT_WORDS["0"] == "zero"
    assert DIGIT_WORDS["*"] == "star"
    assert DIGIT_WORDS["#"] == "pound"
