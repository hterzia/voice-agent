from unittest.mock import AsyncMock, MagicMock, PropertyMock

import pytest

from src.telephony.prompts import (
    INBOUND_PROMPT,
    CompletionSignalFilter,
    GoalWatcher,
    build_outbound_prompt,
)


def test_normal_text_passes_through():
    f = CompletionSignalFilter()
    assert f.feed("Hello") == "Hello"
    assert f.feed(" world") == " world"
    assert f.signal_type is None


def test_done_signal_suppressed():
    f = CompletionSignalFilter()
    assert f.feed("DONE") is None
    assert f.feed(":") is None
    assert f.feed(" Appointment confirmed") is None
    assert f.signal_type == "DONE"
    assert "Appointment confirmed" in f.signal_reason


def test_failed_signal_suppressed():
    f = CompletionSignalFilter()
    assert f.feed("FAILED: Office closed") is None
    assert f.signal_type == "FAILED"
    assert "Office closed" in f.signal_reason


def test_done_case_insensitive():
    f = CompletionSignalFilter()
    assert f.feed("done: it worked") is None
    assert f.signal_type == "DONE"


def test_normal_text_starting_with_d():
    f = CompletionSignalFilter()
    assert f.feed("D") is None
    result = f.feed("ear")
    assert result is not None  # "Dear" flushed
    assert f.signal_type is None


def test_reset():
    f = CompletionSignalFilter()
    f.feed("DONE: first")
    assert f.signal_type == "DONE"
    f.reset()
    assert f.signal_type is None
    assert f.feed("Hello") == "Hello"


def test_build_outbound_prompt():
    prompt = build_outbound_prompt(number="+1800", goal="Check claim", context="Policy: XYZ")
    assert "Check claim" in prompt
    assert "Policy: XYZ" in prompt


def test_inbound_prompt_exists():
    assert "phone call" in INBOUND_PROMPT.lower()


@pytest.mark.asyncio
async def test_goal_watcher_calls_hangup_on_done():
    hangup = AsyncMock()
    state = MagicMock()
    state.state.value = "listening"
    watcher = GoalWatcher(hangup, state)
    await watcher.on_goal_signal("DONE", "Appointment confirmed")
    hangup.assert_called_once()
    assert watcher.result_type == "DONE"
    assert watcher.result_reason == "Appointment confirmed"


@pytest.mark.asyncio
async def test_goal_watcher_waits_for_speaking():
    from src.state import AgentState

    hangup = AsyncMock()
    state = MagicMock()
    type(state).state = PropertyMock(side_effect=[AgentState.SPEAKING, AgentState.LISTENING])
    watcher = GoalWatcher(hangup, state)
    await watcher.on_goal_signal("FAILED", "Office closed")
    hangup.assert_called_once()


@pytest.mark.asyncio
async def test_signal_filter_callback_fires():
    """on_signal callback should be invoked when signal detected."""
    import asyncio

    callback_data = {}

    async def on_signal(signal_type, reason):
        callback_data["type"] = signal_type
        callback_data["reason"] = reason

    f = CompletionSignalFilter(on_signal=on_signal)
    f.feed("DONE: Task completed")
    # Give event loop a chance to process the created task
    await asyncio.sleep(0.05)
    assert callback_data.get("type") == "DONE"
    assert "Task completed" in callback_data.get("reason", "")


@pytest.mark.asyncio
async def test_goal_watcher_timeout_still_hangs_up():
    """Even if TTS never finishes, GoalWatcher should hang up after timeout.

    Simulates timeout by raising TimeoutError from asyncio.timeout context
    manager so the test completes instantly.
    """
    from contextlib import asynccontextmanager
    from unittest.mock import patch

    hangup = AsyncMock()
    state = MagicMock()
    # Always SPEAKING — will never become LISTENING on its own
    state.state.value = "speaking"

    @asynccontextmanager
    async def timeout_that_raises(_delay):
        # Simulate a timeout firing on context-manager entry. The trailing yield is
        # what makes this an async generator (required by @asynccontextmanager); the
        # loop wrapper keeps it from being flagged as unreachable dead code.
        for _ in (0,):
            raise TimeoutError("simulated timeout")
        yield

    with patch("src.telephony.prompts.asyncio.timeout", timeout_that_raises):
        watcher = GoalWatcher(hangup, state)
        await watcher.on_goal_signal("FAILED", "Stuck on hold")

    hangup.assert_called_once()
