#!/usr/bin/env python3
"""Integration smoke test for the phone gateway.

Validates the full component wiring without a real phone.
Uses mocked ADB responses to simulate call flows.

Usage:
    python scripts/e2e/test_phone_gateway.py
"""

import asyncio
import logging
import os
import sys
from pathlib import Path
from unittest.mock import patch

# Ensure project root is on sys.path so `src` is importable when the script
# is run directly (e.g. `python scripts/e2e/test_phone_gateway.py`).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Also change cwd so relative config paths like "config/settings.yaml" resolve.
os.chdir(_PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("smoke-test")


async def test_adb_call_state_parsing():
    """Test ADB call state parsing with various inputs."""
    from tests.harness.adb import ADBController, CallState

    adb = ADBController()

    test_cases = [
        ("mCallState=0", CallState.IDLE),
        ("mCallState=1", CallState.RINGING),
        ("mCallState=2", CallState.OFFHOOK),
        ("garbage", CallState.UNKNOWN),
        ("some RINGING text", CallState.RINGING),
    ]

    for output, expected in test_cases:
        with patch.object(adb, "shell", return_value=output):
            result = await adb.get_call_state()
            assert result == expected, f"Expected {expected} for '{output}', got {result}"

    log.info("PASS: ADB call state parsing (%d cases)", len(test_cases))


async def test_signal_filter_lifecycle():
    """Test CompletionSignalFilter through a full response lifecycle."""
    from src.telephony.prompts import CompletionSignalFilter

    # Normal response
    f = CompletionSignalFilter()
    assert f.feed("Thank") == "Thank"
    assert f.feed(" you,") == " you,"
    assert f.feed(" goodbye!") == " goodbye!"
    assert f.signal_type is None

    # Reset and test signal detection
    f.reset()
    assert f.feed("DONE") is None  # buffering
    assert f.feed(": Appointment") is None  # signal detected
    assert f.signal_type == "DONE"
    assert "Appointment" in f.signal_reason

    log.info("PASS: Signal filter lifecycle")


async def test_hold_detector_lifecycle():
    """Test HoldDetector state transitions."""
    from src.telephony.hold_detector import HoldDetector

    hd = HoldDetector(hold_onset_seconds=0.5, hold_exit_silence_seconds=0.3)

    # Normal speech
    for _ in range(10):
        assert hd.feed(0.8) == "normal"
        assert hd.feed(0.1) == "normal"

    # Trigger hold (sustained high activity)
    hold_started = False
    for _ in range(50):
        result = hd.feed(0.9)
        if result == "hold_start":
            hold_started = True
            break
    assert hold_started, "Hold never started"

    # During hold
    assert hd.feed(0.9) == "hold"

    # Exit hold (silence)
    hold_ended = False
    for _ in range(30):
        result = hd.feed(0.05)
        if result == "hold_end":
            hold_ended = True
            break
    assert hold_ended, "Hold never ended"

    log.info("PASS: Hold detector lifecycle")


async def test_timeout_manager_lifecycle():
    """Test CallTimeoutManager through various conditions."""

    from src.telephony.timeout import CallTimeoutManager

    # Fresh manager — no timeout
    mgr = CallTimeoutManager(max_duration_s=900, idle_timeout_s=60)
    assert mgr.check() is None

    # Feed some transcripts
    mgr.on_transcript("user", "Press 1 for billing")
    mgr.on_transcript("user", "How can I help you")
    assert mgr.check() is None

    # Loop detection
    loop_mgr = CallTimeoutManager(loop_detection_window=4, loop_similarity_threshold=0.6)
    for _ in range(4):
        loop_mgr.on_transcript("user", "I didn't understand please try again")
    result = loop_mgr.check()
    assert result is not None and "loop" in result

    log.info("PASS: Timeout manager lifecycle")


async def test_call_classifier():
    """Test CallStateClassifier with various inputs."""
    from src.telephony.call_classifier import CallStateClassifier

    c = CallStateClassifier()
    assert c.classify("Leave a message after the tone") == "voicemail"
    assert c.classify("The number is not in service") == "error"
    assert c.classify("Press 1 for appointments") == "ivr"
    assert c.classify("Hello, how can I help you") == "human"

    log.info("PASS: Call classifier")


async def test_dtmf_generation():
    """Test DTMF tone generation."""
    import numpy as np

    from src.telephony.dtmf import DIGIT_WORDS, generate_dtmf

    for digit in "1234567890*#":
        tone = generate_dtmf(digit)
        assert isinstance(tone, np.ndarray)
        assert tone.dtype == np.float32
        assert len(tone) > 0

    invalid = generate_dtmf("X")
    assert len(invalid) == 0

    assert DIGIT_WORDS["1"] == "one"

    log.info("PASS: DTMF generation")


async def test_phone_conversation_manager():
    """Test PhoneCallConversationManager preserves goal through pruning."""
    from src.telephony.conversation import PhoneCallConversationManager

    cm = PhoneCallConversationManager("GOAL: Check claim ABC123", max_tokens=200)
    for i in range(30):
        cm.add_user(f"User message {i} with padding text here")
        cm.add_assistant(f"Response {i} with more padding")

    msgs = cm.get_messages()
    assert msgs[0]["role"] == "system"
    assert "GOAL" in msgs[0]["content"]
    assert "ABC123" in msgs[0]["content"]

    log.info("PASS: Phone conversation manager (goal preserved after %d turns)", 30)


async def test_composite_hooks():
    """Test CompositeHooks fan-out."""
    from src.pipeline.hooks import CompositeHooks, PipelineHooks

    calls = []

    class Listener(PipelineHooks):
        def __init__(self, name):
            self.name = name

        async def on_transcript(self, role, text):
            calls.append((self.name, role, text))

    composite = CompositeHooks([Listener("a"), Listener("b")])
    await composite.on_transcript("user", "hello")
    assert len(calls) == 2
    assert calls[0] == ("a", "user", "hello")
    assert calls[1] == ("b", "user", "hello")

    log.info("PASS: Composite hooks")


async def main():
    log.info("=" * 60)
    log.info("Phone Gateway Integration Smoke Test")
    log.info("=" * 60)

    tests = [
        test_adb_call_state_parsing,
        test_signal_filter_lifecycle,
        test_hold_detector_lifecycle,
        test_timeout_manager_lifecycle,
        test_call_classifier,
        test_dtmf_generation,
        test_phone_conversation_manager,
        test_composite_hooks,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            await test()
            passed += 1
        except Exception as e:
            log.error("FAIL: %s — %s", test.__name__, e)
            failed += 1

    log.info("=" * 60)
    log.info("Results: %d passed, %d failed", passed, failed)
    log.info("=" * 60)

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
