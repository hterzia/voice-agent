import pytest

from src.config import InterruptionConfig
from src.pipeline.interruption import InterruptionClassifier


@pytest.fixture
def classifier() -> InterruptionClassifier:
    config = InterruptionConfig(
        backchannel_patterns=[
            r"uh[ -]?huh",
            r"yeah|yep|yea",
            r"okay|ok",
            r"right",
            r"mm[ -]?hmm|hmm",
            r"got it",
            r"sure",
            r"I see",
            r"go on",
        ],
        interrupt_patterns=[
            r"stop",
            r"wait",
            r"hold on",
            r"actually",
            r"no,? no",
            r"let me",
            r"hang on",
        ],
    )
    return InterruptionClassifier(config)


class TestClassifyText:
    def test_backchannel_detected(self, classifier: InterruptionClassifier) -> None:
        assert classifier.classify_text("yeah") == "backchannel"
        assert classifier.classify_text("uh huh") == "backchannel"
        assert classifier.classify_text("okay") == "backchannel"

    def test_interrupt_detected(self, classifier: InterruptionClassifier) -> None:
        assert classifier.classify_text("stop") == "interrupt"
        assert classifier.classify_text("wait") == "interrupt"
        assert classifier.classify_text("hold on let me say something") == "interrupt"

    def test_unknown_text(self, classifier: InterruptionClassifier) -> None:
        assert classifier.classify_text("the weather is nice today") == "unknown"


class TestDurationChecks:
    def test_too_short_duration(self, classifier: InterruptionClassifier) -> None:
        assert classifier.should_ignore_duration(100) is True
        assert classifier.should_ignore_duration(300) is False

    def test_force_interrupt_long_duration(self, classifier: InterruptionClassifier) -> None:
        assert classifier.should_force_interrupt_duration(2000) is True
        assert classifier.should_force_interrupt_duration(1000) is False
