from src.telephony.conversation import PhoneCallConversationManager


def test_system_prompt_always_first():
    cm = PhoneCallConversationManager("You are calling Cigna", max_tokens=500)
    cm.add_user("hello")
    cm.add_assistant("hi")
    msgs = cm.get_messages()
    assert msgs[0]["role"] == "system"
    assert "Cigna" in msgs[0]["content"]


def test_goal_never_pruned():
    cm = PhoneCallConversationManager("GOAL: Check claim ABC", max_tokens=200)
    for i in range(50):
        cm.add_user(f"User message {i} with some padding text here")
        cm.add_assistant(f"Assistant response {i} with more padding text")
    msgs = cm.get_messages()
    assert msgs[0]["role"] == "system"
    assert "GOAL" in msgs[0]["content"]


def test_recent_turns_preserved():
    cm = PhoneCallConversationManager("goal", max_tokens=500)
    for i in range(20):
        cm.add_user(f"msg {i}")
        cm.add_assistant(f"resp {i}")
    msgs = cm.get_messages()
    user_msgs = [m for m in msgs if m["role"] == "user"]
    assert "msg 19" in user_msgs[-1]["content"]


def test_middle_turns_compressed():
    cm = PhoneCallConversationManager("goal", max_tokens=500)
    for i in range(15):
        cm.add_user(f"user turn {i}")
        cm.add_assistant(f"assistant turn {i}")
    msgs = cm.get_messages()
    assert len(msgs) < 32  # 30 messages + system = 31


def test_duck_type_compatible():
    cm = PhoneCallConversationManager("prompt")
    assert callable(cm.add_user)
    assert callable(cm.add_assistant)
    assert callable(cm.get_messages)


def test_clear():
    cm = PhoneCallConversationManager("prompt")
    cm.add_user("hello")
    cm.add_assistant("hi")
    cm.clear()
    msgs = cm.get_messages()
    assert len(msgs) == 1  # just system prompt


def test_compression_includes_earlier_context():
    cm = PhoneCallConversationManager("goal", max_tokens=2000)
    for i in range(12):
        cm.add_user(f"user turn {i}")
        cm.add_assistant(f"assistant turn {i}")
    msgs = cm.get_messages()
    # Should have a compressed summary somewhere
    all_content = " ".join(m["content"] for m in msgs)
    assert "Earlier in this call" in all_content
