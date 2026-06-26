"""Behavior tests for PhoneOrchestrator — phone-specific wiring via hooks.

Replaces the characterization tests that pinned the old Orchestrator
phone_mode/phone_llm_*/hold_detector/signal_filter/timeout_manager/conversation
kwargs. Those kwargs were stripped in Part B of Task 6.6 — Orchestrator is now
product-agnostic, and the same observable effects are delivered through
PhonePipelineHooks.

Each test here re-asserts the same semantic guarantee as its predecessor in
test_phone_orchestrator_char.py, but against the new composition:

  Orchestrator  <-- composes --  PhoneOrchestrator
  _llm_temperature (always)      _phone_hooks._temp (phone override)
  _llm_max_tokens (always)       _phone_hooks._max_toks (phone override)
  _conversation (passthrough)    _phone_hooks._conv (phone source of truth)
  hold_detector   --------->     _phone_hooks._hold
  signal_filter   --------->     _phone_hooks._signal
  timeout_manager --------->     _phone_hooks._timeout
"""

from __future__ import annotations

from unittest.mock import MagicMock

import janus

from src.config import load_settings
from src.state import AgentStateManager
from src.telephony.phone_orchestrator import PhoneOrchestrator


def _providers():
    return MagicMock(), MagicMock(), MagicMock(), MagicMock()


# ------------------------------------------------------------------
# LLM sampling: phone overrides flow through the hook, not the inner orch
# ------------------------------------------------------------------


async def test_phone_llm_temperature_and_max_tokens_land_on_phone_hooks():
    """phone.llm_temperature / phone.llm_max_tokens propagate into PhonePipelineHooks._temp/_max_toks."""
    cfg = load_settings(include_phone=True)
    state = AgentStateManager()
    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)

    orch = PhoneOrchestrator(cfg, state, _providers(), cap_q, play_q)

    assert orch._phone_hooks._temp == cfg.phone.llm_temperature
    assert orch._phone_hooks._max_toks == cfg.phone.llm_max_tokens


async def test_inner_orchestrator_reads_llm_sampling_from_config_unconditionally():
    """After Part B of Task 6.6, Orchestrator._llm_* is always config.llm.*
    regardless of phone overrides — those overrides ride on hooks only."""
    cfg = load_settings(include_phone=True)
    state = AgentStateManager()
    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)

    orch = PhoneOrchestrator(cfg, state, _providers(), cap_q, play_q)

    # Inner orch reads config.llm.* verbatim now.
    assert orch._inner._llm_temperature == cfg.llm.temperature
    assert orch._inner._llm_max_tokens == cfg.llm.max_tokens


# ------------------------------------------------------------------
# Collaborator wiring: phone-only collaborators live on PhonePipelineHooks
# ------------------------------------------------------------------


async def test_hold_detector_wired_through_hooks():
    cfg = load_settings(include_phone=True)
    state = AgentStateManager()
    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)
    hold = MagicMock()

    orch = PhoneOrchestrator(
        cfg,
        state,
        _providers(),
        cap_q,
        play_q,
        hold_detector=hold,
    )
    assert orch._phone_hooks._hold is hold


async def test_signal_filter_wired_through_hooks():
    cfg = load_settings(include_phone=True)
    state = AgentStateManager()
    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)
    sig = MagicMock()

    orch = PhoneOrchestrator(
        cfg,
        state,
        _providers(),
        cap_q,
        play_q,
        signal_filter=sig,
    )
    assert orch._phone_hooks._signal is sig


async def test_timeout_manager_wired_through_hooks():
    cfg = load_settings(include_phone=True)
    state = AgentStateManager()
    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)
    tm = MagicMock()

    orch = PhoneOrchestrator(
        cfg,
        state,
        _providers(),
        cap_q,
        play_q,
        timeout_manager=tm,
    )
    assert orch._phone_hooks._timeout is tm


async def test_conversation_wired_through_hooks_and_inner():
    """conversation is both the phone source of truth (for hook access) and
    passed through to the inner Orchestrator (where it feeds _pipeline_loop)."""
    cfg = load_settings(include_phone=True)
    state = AgentStateManager()
    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)
    conv = MagicMock()

    orch = PhoneOrchestrator(
        cfg,
        state,
        _providers(),
        cap_q,
        play_q,
        conversation=conv,
    )
    # On the hook (phone-specific code consumes it from here):
    assert orch._phone_hooks._conv is conv
    # On the inner Orchestrator (pipeline loop consumes it from here):
    assert orch._inner._conversation is conv
