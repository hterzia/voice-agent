from src.telephony.call_classifier import CallStateClassifier


def test_voicemail_detection():
    c = CallStateClassifier()
    assert (
        c.classify("Hi you've reached John. Please leave a message after the tone") == "voicemail"
    )


def test_voicemail_mailbox():
    c = CallStateClassifier()
    assert c.classify("You have reached the voicemail box of 555-1234") == "voicemail"


def test_error_detection():
    c = CallStateClassifier()
    assert c.classify("The number you have dialed is not in service") == "error"


def test_disconnected_detection():
    c = CallStateClassifier()
    assert c.classify("This number has been disconnected") == "error"


def test_ivr_detection():
    c = CallStateClassifier()
    assert c.classify("Press 1 for billing, press 2 for support") == "ivr"


def test_ivr_menu_detection():
    c = CallStateClassifier()
    assert c.classify("Main menu. For sales, press 1") == "ivr"


def test_human_detection():
    c = CallStateClassifier()
    assert c.classify("Good morning, Dr Smith's office") == "human"


def test_human_generic():
    c = CallStateClassifier()
    assert c.classify("Hello") == "human"


def test_error_takes_priority_over_voicemail():
    c = CallStateClassifier()
    # "not in service" is error, even if "leave a message" also present
    assert c.classify("The number is not in service. Please leave a message") == "error"


def test_uppercase_transcript():
    c = CallStateClassifier()
    assert c.classify("PRESS 1 FOR BILLING") == "ivr"


def test_voicemail_priority_over_ivr():
    c = CallStateClassifier()
    assert c.classify("Leave a message. Press 1 to re-record.") == "voicemail"
