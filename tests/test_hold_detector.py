from src.telephony.hold_detector import HoldDetector


def test_normal_speech_not_detected_as_hold():
    hd = HoldDetector(hold_onset_seconds=2.0)
    for i in range(156):  # 5s at 32ms chunks
        prob = 0.8 if (i % 5 < 2) else 0.1  # ~40% speech
        result = hd.feed(prob)
        assert result == "normal", f"Unexpected {result} at chunk {i}"


def test_hold_music_detected():
    hd = HoldDetector(hold_onset_seconds=1.0, speech_ratio_threshold=0.7)
    chunks_for_1s = int(1.0 / 0.032)
    results = []
    for _i in range(chunks_for_1s + 10):
        results.append(hd.feed(0.9))
    assert "hold_start" in results


def test_hold_end_on_silence():
    hd = HoldDetector(hold_onset_seconds=0.5, hold_exit_silence_seconds=0.5)
    for _ in range(50):
        hd.feed(0.9)
    results = []
    for _ in range(50):
        results.append(hd.feed(0.05))
    assert "hold_end" in results


def test_during_hold_returns_hold():
    hd = HoldDetector(hold_onset_seconds=0.5)
    for _ in range(50):
        hd.feed(0.9)
    assert hd.feed(0.9) == "hold"


def test_hold_exit_resets_history():
    hd = HoldDetector(hold_onset_seconds=0.5, hold_exit_silence_seconds=0.3)
    # Enter hold
    for _ in range(50):
        hd.feed(0.9)
    # Exit hold
    for _ in range(30):
        hd.feed(0.05)
    # After exit, should be normal again
    result = hd.feed(0.9)
    assert result == "normal"


def test_intermittent_speech_during_hold_resets_silence():
    """Speech during hold resets the silence counter, delaying hold exit."""
    hd = HoldDetector(hold_onset_seconds=0.5, hold_exit_silence_seconds=0.5)
    # Enter hold
    for _ in range(50):
        hd.feed(0.9)
    # Some silence but then speech interrupts
    for _ in range(10):
        hd.feed(0.05)
    hd.feed(0.9)  # speech resets silence counter
    for _ in range(10):
        hd.feed(0.05)
    # Should still be in hold because silence counter was reset
    assert hd.feed(0.9) == "hold"


def test_hold_reentry_after_exit():
    """After exiting hold, re-entering requires full onset window."""
    hd = HoldDetector(hold_onset_seconds=0.5, hold_exit_silence_seconds=0.3)
    # Enter hold
    for _ in range(50):
        hd.feed(0.9)
    # Exit hold
    for _ in range(30):
        hd.feed(0.05)
    # Now back to "normal"
    assert hd.feed(0.9) == "normal"
    # A few high-VAD chunks shouldn't immediately re-trigger hold
    for _ in range(5):
        assert hd.feed(0.9) == "normal"
