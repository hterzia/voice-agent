import time

from src.telephony.timeout import CallTimeoutManager


def test_no_timeout_initially():
    mgr = CallTimeoutManager(max_duration_s=900)
    assert mgr.check() is None


def test_max_duration_timeout():
    mgr = CallTimeoutManager(max_duration_s=1)
    mgr._start_time = time.monotonic() - 2
    result = mgr.check()
    assert result is not None
    assert "max_duration" in result


def test_idle_timeout():
    mgr = CallTimeoutManager(idle_timeout_s=1)
    mgr._last_meaningful_exchange = time.monotonic() - 2
    result = mgr.check()
    assert result is not None
    assert "idle" in result


def test_transcript_resets_idle():
    mgr = CallTimeoutManager(idle_timeout_s=10)
    mgr.on_transcript("user", "hello")
    assert mgr.check() is None


def test_loop_detection():
    mgr = CallTimeoutManager(loop_detection_window=4, loop_similarity_threshold=0.6)
    mgr.on_transcript("user", "I didn't understand please try again")
    mgr.on_transcript("user", "I didn't understand please try again")
    mgr.on_transcript("user", "I didn't understand please try again")
    mgr.on_transcript("user", "I didn't understand please try again")
    result = mgr.check()
    assert result is not None
    assert "loop" in result


def test_no_loop_with_varied_transcripts():
    mgr = CallTimeoutManager(loop_detection_window=4, loop_similarity_threshold=0.7)
    mgr.on_transcript("user", "Welcome to Cigna")
    mgr.on_transcript("user", "Press 1 for claims")
    mgr.on_transcript("user", "Please hold")
    mgr.on_transcript("user", "How can I help you")
    assert mgr.check() is None


def test_loop_not_triggered_with_few_transcripts():
    mgr = CallTimeoutManager(loop_detection_window=4, loop_similarity_threshold=0.6)
    mgr.on_transcript("user", "same text")
    mgr.on_transcript("user", "same text")
    # Only 2 transcripts, need 4 for loop detection
    assert mgr.check() is None


def test_assistant_transcripts_dont_affect_loop():
    mgr = CallTimeoutManager(loop_detection_window=4, loop_similarity_threshold=0.6)
    mgr.on_transcript("assistant", "same response")
    mgr.on_transcript("assistant", "same response")
    mgr.on_transcript("assistant", "same response")
    mgr.on_transcript("assistant", "same response")
    # assistant messages are not tracked for loop detection
    assert mgr.check() is None


def test_max_duration_has_priority_over_idle():
    """When both max_duration and idle fire, max_duration wins."""
    mgr = CallTimeoutManager(max_duration_s=1, idle_timeout_s=1)
    mgr._start_time = time.monotonic() - 2
    mgr._last_meaningful_exchange = time.monotonic() - 2
    result = mgr.check()
    assert "max_duration" in result


def test_empty_transcript_no_crash():
    """Empty string transcripts should not cause errors."""
    mgr = CallTimeoutManager(loop_detection_window=4, loop_similarity_threshold=0.6)
    mgr.on_transcript("user", "")
    mgr.on_transcript("user", "")
    mgr.on_transcript("user", "")
    mgr.on_transcript("user", "")
    # Empty words = empty set, should not crash (division by zero guard)
    result = mgr.check()
    # May or may not detect as loop, but should not crash
    assert result is None or isinstance(result, str)
