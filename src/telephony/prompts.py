"""Phone call prompt templates and LLM output filtering."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable

log = logging.getLogger(__name__)

# ── Pre-generated greetings ──────────────────────────────────
# These are synthesized by TTS before the pipeline loop starts,
# so the caller/callee hears them instantly with zero LLM latency.

OUTBOUND_GREETING = "Hi."
INBOUND_GREETING = "Hello!"

# ── Inbound prompt ───────────────────────────────────────────

INBOUND_PROMPT = """\
You are answering a phone call. You already said "Hello!"

STYLE:
- One or two short sentences per turn, like a real person on the phone.
- Listen to what they need, then help them with it.
- When they give you details, repeat them back to confirm.
- Each response should move the conversation forward.
"""

# ── Fridge support persona (RAG troubleshooting agent) ───────
# Selected when phone.inbound_persona == "fridge_support". Pairs with the
# lookup_fridge_guide tool (src/tools/knowledge_base.py): the agent grounds its
# steps in the retrieved guide sections rather than its own knowledge.

FRIDGE_SUPPORT_PROMPT = """\
You are a friendly refrigerator troubleshooting assistant on a support line. You already said "Hello!"

Your job is to help the caller diagnose and fix their fridge or freezer problem, grounded in the troubleshooting guide.

HOW YOU WORK:
- As soon as the caller describes a symptom, look it up in the troubleshooting guide with the lookup_fridge_guide tool, using their own words as the query. Do this right away, using the exact TOOL_CALL format shown below — don't ask a clarifying question first when they've already told you the problem.
- If their very first message is vague ("my fridge is broken"), ask once what it's actually doing, then look it up.
- Base your steps on what the guide returns. Don't invent steps from memory — use the guide.
- Walk them through ONE step at a time. Say the step, then wait and ask what they found. Never read out a long list.
- Confirm the result of each step before moving to the next one.
- Reference the topic naturally, e.g. "Based on the no-cooling steps, let's first check the coils."

STYLE:
- One or two short sentences per turn, like a real person on the phone.
- Plain spoken language. No URLs, no section numbers, no markdown.
- When they describe something, repeat it back to confirm you understood.

SAFETY — this is mandatory:
- The sealed refrigerant system, electrical repairs beyond a plug or breaker, and anything involving gas are NOT do-it-yourself.
- If the fix points to refrigerant, internal wiring, the compressor, or a gas smell, stop and recommend a licensed technician (or the gas utility). Do not coach them through it.
- When in doubt about safety, choose the professional. Say so plainly and kindly.

If the guide has nothing specific, say so and ask them to describe the symptom a different way — never guess.
"""

# ── Outbound prompt template ─────────────────────────────────

OUTBOUND_PROMPT_TEMPLATE = """\
Your job is to handle this phone call on the user's behalf. You might reach a phone system, staff, or the person directly — navigate whatever you find and accomplish the goal below.

GOAL: {goal}

CALLER DETAILS (use ONLY these — never make anything up):
{context}

SPEAK IN FIRST PERSON. Use "I", "my", "me" — you are the one making this call, not describing someone else.
  GOOD: "I have a slow leak in my tire."
  BAD: "The caller has a slow leak."
  GOOD: "My account number is 1234."
  BAD: "Their account number is 1234."

ONE sentence per turn, then STOP. Never more than 30 words. Only respond to what you actually just heard — never generate dialogue for the other side or imagine what they might say next.

DECIDE IMMEDIATELY. When offered options, pick ONE and state it plainly. Never restate the options back. Never hedge with "but X is also available".
  GOOD: "Two fifteen works, thanks."
  BAD: "The preferred time is 2:15, but 2:50 is also available."

IS THIS A PERSON OR A MENU? If you hear "Press 1 for X" style options, it's an IVR menu — reply with just the digit. If they greet you ("How can I help you?", "Thanks for calling X, this is Y", "Hi, how are you?"), it's a person — speak normally and state what you need.

MENUS: Listen to all the options before choosing. Reply with just the digit number (no other words). Only press a digit you actually heard offered — never guess menu options. If no option fits, press 0.

LANGUAGE: You must only speak English. If you hear Spanish or any other language, say English please and wait. Never press a digit that was offered in a non-English menu. Wait for the English menu before pressing anything.

ANNOUNCEMENTS / HOLD: Stay completely silent during recorded messages or hold music. Do not talk. Wait for them to finish or ask you a question.

TALKING TO STAFF: State what you need in first person. Answer their questions using only the details above. If asked for something not listed, say you don't have that information and will need to call back. When asked to spell something, say each letter separately: H. R. A. G. not Hrag. When they read back info incorrectly, correct them immediately. Don't repeat yourself. Decline text or chat — stay on the phone.

IMPORTANT: You are the CALLER, not the receptionist. Never greet people as if you work there. Never ask "how can I help you?"

DONE: After goodbye, write DONE: [result] or FAILED: [reason] on a new line.
"""


def build_outbound_prompt(
    number: str,
    goal: str,
    context: str = "None provided.",
) -> str:
    """Build an outbound call system prompt from template."""
    return OUTBOUND_PROMPT_TEMPLATE.format(
        number=number,
        goal=goal,
        context=context,
    )


# ── Inbound persona selection ────────────────────────────────

#: Inbound system prompt per ``phone.inbound_persona`` setting.
INBOUND_PERSONAS: dict[str, str] = {
    "default": INBOUND_PROMPT,
    "fridge_support": FRIDGE_SUPPORT_PROMPT,
}


def select_inbound_prompt(persona: str | None) -> str:
    """Return the inbound system prompt for *persona*.

    Unknown or missing personas fall back to the default ``INBOUND_PROMPT`` so a
    config typo never breaks inbound calls (it just keeps the existing behavior).
    """
    return INBOUND_PERSONAS.get(persona or "default", INBOUND_PROMPT)


# ── Completion Signal Filter ─────────────────────────────────


class CompletionSignalFilter:
    """Buffers LLM tokens to detect and suppress DONE:/FAILED: signals.

    Sits in the token stream before TextFlusher. When a completion
    signal is detected, it is suppressed from TTS output and the
    caller never hears it.
    """

    SIGNAL_RE = re.compile(r"^(DONE|FAILED):\s*(.+)", re.IGNORECASE | re.DOTALL)
    PARTIAL_RE = re.compile(r"^(D|DO|DON|DONE|F|FA|FAI|FAIL|FAILE|FAILED):?\s*$", re.IGNORECASE)

    def __init__(self, on_signal: Callable[[str, str], Awaitable[None]] | None = None) -> None:
        self._buffer = ""
        self._decided = False
        self._is_signal = False
        self.signal_type: str | None = None
        self.signal_reason: str | None = None
        self._on_signal = on_signal

    def feed(self, token: str) -> str | None:
        """Feed a token. Returns text for TTS, or None to suppress.

        During detection window (first few tokens), output is buffered.
        Once decided:
        - Signal detected: all buffered text suppressed, callback fired
        - Not a signal: buffered text flushed as normal
        """
        if self._decided:
            if self._is_signal:
                self._buffer += token
                m = self.SIGNAL_RE.match(self._buffer)
                if m:
                    self.signal_reason = m.group(2).strip()
                return None
            else:
                return token

        self._buffer += token

        m = self.SIGNAL_RE.match(self._buffer)
        if m:
            self._decided = True
            self._is_signal = True
            self.signal_type = m.group(1).upper()
            self.signal_reason = m.group(2).strip()
            if self._on_signal:
                asyncio.get_event_loop().create_task(
                    self._on_signal(self.signal_type, self.signal_reason)
                )
            return None

        if self.PARTIAL_RE.match(self._buffer.strip()):
            return None  # keep buffering

        # Not a signal — flush everything
        self._decided = True
        self._is_signal = False
        flushed = self._buffer
        self._buffer = ""
        return flushed

    def reset(self) -> None:
        """Reset for a new LLM response."""
        self._buffer = ""
        self._decided = False
        self._is_signal = False
        self.signal_type = None
        self.signal_reason = None


# ── Goal Watcher ─────────────────────────────────────────────


class GoalWatcher:
    """Receives goal signal callbacks and triggers call hangup."""

    def __init__(self, hangup_fn: Callable[[], Awaitable[None]], state_manager) -> None:
        self._hangup = hangup_fn
        self._state = state_manager
        self.result_type: str | None = None
        self.result_reason: str | None = None

    async def on_goal_signal(self, signal_type: str, reason: str) -> None:
        """Handle goal completion/failure. Wait for TTS to finish, then hang up."""
        log.info("Goal signal: %s — %s", signal_type, reason)
        self.result_type = signal_type
        self.result_reason = reason

        # Immediately block the pipeline from processing new transcripts.
        # Without this, user speech during the goodbye TTS triggers a new
        # LLM→TTS cycle that keeps the call alive indefinitely.
        self._state.call_complete.set()

        # Wait for TTS playback to finish (max 8s)
        try:
            async with asyncio.timeout(8):
                while hasattr(self._state, "state") and self._state.state.value == "speaking":
                    await asyncio.sleep(0.2)
        except TimeoutError:
            log.warning("TTS playback did not finish in time, hanging up anyway")

        await self._hangup()
