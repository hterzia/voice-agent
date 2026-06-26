"""Tests for ConversationManager."""

from src.llm.conversation import ConversationManager
from src.telephony.conversation import PhoneCallConversationManager

SYSTEM = "You are a test assistant."


def test_add_and_format():
    """add_user produces [system, user] in get_messages()."""
    cm = ConversationManager(SYSTEM)
    cm.add_user("Hello")
    msgs = cm.get_messages()

    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": SYSTEM}
    assert msgs[1] == {"role": "user", "content": "Hello"}


def test_add_assistant():
    """Adding both user and assistant gives three messages."""
    cm = ConversationManager(SYSTEM)
    cm.add_user("Hi")
    cm.add_assistant("Hey there!")
    msgs = cm.get_messages()

    assert len(msgs) == 3
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert msgs[2]["role"] == "assistant"


def test_pruning_keeps_recent():
    """50 turns of long text should trigger pruning; system + recent kept."""
    cm = ConversationManager(SYSTEM, max_tokens=512)
    for i in range(50):
        cm.add_user(f"User message {i} " + "x" * 200)
        cm.add_assistant(f"Assistant message {i} " + "y" * 200)

    msgs = cm.get_messages()

    # System prompt is always first.
    assert msgs[0]["role"] == "system"

    # Must have pruned: fewer than 100 non-system messages (50 pairs).
    non_system = msgs[1:]
    assert len(non_system) < 100

    # The most recent exchange must survive.
    assert "User message 49" in non_system[-2]["content"]
    assert "Assistant message 49" in non_system[-1]["content"]


def test_pruning_drops_pairs():
    """After pruning the remaining messages still alternate user/assistant."""
    cm = ConversationManager(SYSTEM, max_tokens=256)
    for i in range(30):
        cm.add_user(f"u{i} " + "a" * 150)
        cm.add_assistant(f"a{i} " + "b" * 150)

    msgs = cm.get_messages()
    non_system = msgs[1:]

    # Length must be even (complete pairs).
    assert len(non_system) % 2 == 0

    # Roles alternate correctly starting with user.
    for idx, msg in enumerate(non_system):
        expected_role = "user" if idx % 2 == 0 else "assistant"
        assert msg["role"] == expected_role, (
            f"Message at index {idx} has role '{msg['role']}', expected '{expected_role}'"
        )


def test_clear():
    """clear() resets to just the system prompt on next get_messages()."""
    cm = ConversationManager(SYSTEM)
    cm.add_user("Hello")
    cm.add_assistant("Hi!")
    cm.clear()

    msgs = cm.get_messages()
    assert len(msgs) == 1
    assert msgs[0] == {"role": "system", "content": SYSTEM}


# ------------------------------------------------------------------
# Steer & whisper tests — ConversationManager
# ------------------------------------------------------------------


def test_steer_appears_in_messages():
    """A single steer shows up as a system message after the system prompt."""
    cm = ConversationManager(SYSTEM)
    cm.add_steer("be more firm")
    msgs = cm.get_messages()
    assert msgs[1] == {
        "role": "system",
        "content": "IMPORTANT — You must follow these operator directives for the rest of this conversation: be more firm",
    }


def test_multiple_steers_joined():
    """Multiple steers are joined with semicolons in a single system message."""
    cm = ConversationManager(SYSTEM)
    cm.add_steer("be more firm")
    cm.add_steer("speak slowly")
    msgs = cm.get_messages()
    assert (
        msgs[1]["content"]
        == "IMPORTANT — You must follow these operator directives for the rest of this conversation: be more firm; speak slowly"
    )


def test_remove_steer_by_index():
    """remove_steer drops the steer at the given index."""
    cm = ConversationManager(SYSTEM)
    cm.add_steer("first")
    cm.add_steer("second")
    cm.remove_steer(0)
    msgs = cm.get_messages()
    assert "second" in msgs[1]["content"]
    assert "first" not in msgs[1]["content"]


def test_clear_steers():
    """clear_steers removes all steers from the output."""
    cm = ConversationManager(SYSTEM)
    cm.add_steer("something")
    cm.clear_steers()
    msgs = cm.get_messages()
    assert len(msgs) == 1  # only system prompt


def test_replace_steers():
    """replace_steers replaces all steers with a single new one."""
    cm = ConversationManager(SYSTEM)
    cm.add_steer("old1")
    cm.add_steer("old2")
    cm.replace_steers("new one")
    msgs = cm.get_messages()
    assert (
        msgs[1]["content"]
        == "IMPORTANT — You must follow these operator directives for the rest of this conversation: new one"
    )


def test_no_steers_no_extra_messages():
    """With no steers, get_messages has no extra system messages."""
    cm = ConversationManager(SYSTEM)
    cm.add_user("hi")
    msgs = cm.get_messages()
    system_msgs = [m for m in msgs if m["role"] == "system"]
    assert len(system_msgs) == 1


def test_whisper_appears_in_messages():
    """A pending whisper is the last message in get_messages."""
    cm = ConversationManager(SYSTEM)
    cm.add_user("hi")
    cm.set_pending_whisper("offer 10% discount")
    msgs = cm.get_messages()
    assert msgs[-1]["role"] == "system"
    assert "offer 10% discount" in msgs[-1]["content"]


def test_whisper_consumed_after_one_read():
    """Whisper disappears after one get_messages call."""
    cm = ConversationManager(SYSTEM)
    cm.set_pending_whisper("one-shot")
    msgs1 = cm.get_messages()
    msgs2 = cm.get_messages()
    assert any("one-shot" in m["content"] for m in msgs1)
    assert not any("one-shot" in m.get("content", "") for m in msgs2)


def test_whisper_not_in_message_history():
    """Whisper stays out of _messages (won't be pruned)."""
    cm = ConversationManager(SYSTEM)
    cm.set_pending_whisper("secret")
    cm.get_messages()
    assert not any("secret" in m["content"] for m in cm._messages)


def test_steer_and_whisper_together():
    """Steer appears after system prompt; whisper appears at the end."""
    cm = ConversationManager(SYSTEM)
    cm.add_steer("be concise")
    cm.add_user("what's the weather?")
    cm.set_pending_whisper("mention rain")
    msgs = cm.get_messages()
    assert msgs[0]["role"] == "system"  # system prompt
    assert "operator directives" in msgs[1]["content"]  # steer
    assert msgs[2]["role"] == "user"  # conversation
    assert "Operator guidance" in msgs[-1]["content"]  # whisper at end


# ------------------------------------------------------------------
# Steer & whisper tests — PhoneCallConversationManager
# ------------------------------------------------------------------


def test_phone_conversation_steer():
    """PhoneCallConversationManager supports steers identically."""
    cm = PhoneCallConversationManager(SYSTEM)
    cm.add_steer("be more firm")
    msgs = cm.get_messages()
    assert msgs[1] == {
        "role": "system",
        "content": "IMPORTANT — You must follow these operator directives for the rest of this conversation: be more firm",
    }


def test_phone_conversation_whisper():
    """PhoneCallConversationManager supports whispers identically."""
    cm = PhoneCallConversationManager(SYSTEM)
    cm.add_user("hello")
    cm.set_pending_whisper("offer discount")
    msgs = cm.get_messages()
    assert msgs[-1]["role"] == "system"
    assert "offer discount" in msgs[-1]["content"]


def test_phone_steer_survives_compression():
    """Steers survive the phone manager's 10-turn compression."""
    cm = PhoneCallConversationManager(SYSTEM, max_tokens=8192)
    cm.add_steer("always be polite")
    # 12 turns triggers compression at turn 10
    for i in range(12):
        cm.add_user(f"user msg {i}")
        cm.add_assistant(f"assistant msg {i}")
    msgs = cm.get_messages()
    steer_msgs = [m for m in msgs if "operator directives" in m.get("content", "")]
    assert len(steer_msgs) == 1
    assert "always be polite" in steer_msgs[0]["content"]


# ------------------------------------------------------------------
# Characterization tests — PhoneCallConversationManager._prune()
#
# These pin the EXACT current pop-index behavior of _prune() so a
# clarity refactor cannot drift. Each test drives _prune() directly on
# a hand-built _messages list (bypassing add_user/add_assistant so the
# 10-turn compression and turn-count logic never interfere). The system
# prompt lives outside _messages (it is prepended only in get_messages),
# so _prune() operates purely on the user/assistant history.
#
# Observed invariants of the current algorithm:
#   * It never touches the system prompt (system lives outside _messages).
#   * It only runs while estimate > max_tokens AND len(_messages) >= 4
#     (the >=4 guard means histories of 0-3 messages are never pruned).
#   * For len > 4 it removes the pair at indices [2, 3] (the messages
#     right AFTER the first user/assistant pair). This preserves the
#     FIRST pair (the goal/opening turns) and shifts later turns down.
#   * When len reaches exactly 4 it switches to the else branch and
#     removes indices [0, 1] (the first pair), leaving the LAST pair.
#   * The net effect keeps the first pair + recent tail, eating the
#     middle; if budget forces it all the way to len 4 it collapses to
#     just the most recent pair.
# ------------------------------------------------------------------


def _mk_phone(contents, max_tokens, system="SYS"):
    """Build a PhoneCallConversationManager with an explicit _messages list.

    contents: list of message-body strings; roles alternate user, assistant,
    user, ... starting with user (matching real conversation order).
    """
    cm = PhoneCallConversationManager(system, max_tokens=max_tokens)
    cm._messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": c}
        for i, c in enumerate(contents)
    ]
    return cm


def test_prune_system_only_no_messages():
    """System-only history (no user/assistant turns) is left untouched."""
    cm = PhoneCallConversationManager(SYSTEM, max_tokens=10)
    cm._prune()
    assert cm._messages == []
    # get_messages still returns just the system prompt.
    msgs = cm.get_messages()
    assert len(msgs) == 1
    assert msgs[0] == {"role": "system", "content": SYSTEM}


def test_prune_under_three_messages_guard():
    """With < 4 messages the >=4 guard prevents any pruning, even over budget."""
    cm = _mk_phone(["a" * 5000, "b" * 5000, "c" * 5000], max_tokens=10)
    cm._prune()
    assert len(cm._messages) == 3
    assert [m["content"][0] for m in cm._messages] == ["a", "b", "c"]


def test_prune_under_cap_keeps_everything():
    """Below the token cap, _prune() removes nothing — full history survives."""
    cm = _mk_phone(["M0", "M1", "M2", "M3"], max_tokens=10000)
    cm._prune()
    assert [m["content"] for m in cm._messages] == ["M0", "M1", "M2", "M3"]


def test_prune_exactly_four_messages_drops_first_pair():
    """len == 4 over budget hits the else branch: drops indices [0,1], keeps last pair."""
    big = "z" * 2000
    cm = _mk_phone([big + "_M0", big + "_M1", big + "_M2", big + "_M3"], max_tokens=300)
    cm._prune()
    assert [m["content"][-3:] for m in cm._messages] == ["_M2", "_M3"]
    assert [m["role"] for m in cm._messages] == ["user", "assistant"]


def test_prune_five_messages_drops_middle_pair_once():
    """len == 5: removes indices [2,3] once (len drops to 3 < 4, loop exits).

    Keeps the first pair (M0,M1) and the trailing message (M4).
    """
    big = "z" * 2000
    cm = _mk_phone([big + f"_M{i}" for i in range(5)], max_tokens=300)
    cm._prune()
    assert [m["content"][-3:] for m in cm._messages] == ["_M0", "_M1", "_M4"]


def test_prune_six_messages_collapses_to_last_pair():
    """len == 6: iter1 removes [2,3] -> len 4; iter2 (else) removes [0,1] -> last pair."""
    big = "z" * 2000
    cm = _mk_phone([big + f"_M{i}" for i in range(6)], max_tokens=300)
    cm._prune()
    assert [m["content"][-3:] for m in cm._messages] == ["_M4", "_M5"]


def test_prune_seven_messages_keeps_first_pair_and_tail():
    """len == 7: iter1 removes [2,3] -> len 5; iter2 removes [2,3] -> len 3 (exit).

    Net: first pair (M0,M1) + final message (M6) survive.
    """
    big = "z" * 2000
    cm = _mk_phone([big + f"_M{i}" for i in range(7)], max_tokens=300)
    cm._prune()
    assert [m["content"][-3:] for m in cm._messages] == ["_M0", "_M1", "_M6"]


def test_prune_eight_messages_collapses_to_last_pair_when_tight():
    """A very tight cap drives len-8 history all the way down to the last pair."""
    big = "z" * 400
    cm = _mk_phone([big + f"_M{i}" for i in range(8)], max_tokens=300)
    cm._prune()
    assert [m["content"][-3:] for m in cm._messages] == ["_M6", "_M7"]


def test_prune_stops_early_keeps_first_and_last_pairs():
    """A looser cap lets _prune() stop after eating only the middle.

    With 8 messages and a cap that one round of removal satisfies, the
    first pair (M0,M1) and the last pair (M6,M7) both survive while the
    middle two pairs are dropped.
    """
    big = "z" * 600
    cm = _mk_phone([big + f"_M{i}" for i in range(8)], max_tokens=700)
    assert cm._estimate_tokens() > 700  # precondition: pruning will trigger
    cm._prune()
    assert [m["content"][-3:] for m in cm._messages] == ["_M0", "_M1", "_M6", "_M7"]
    assert cm._estimate_tokens() <= 700  # postcondition: now within budget
