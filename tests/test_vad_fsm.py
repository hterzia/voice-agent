from src.pipeline.vad_fsm import VADEvent, VADStateMachine


def test_speech_start_after_onset_chunks():
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=5)
    assert fsm.feed(0.8) == VADEvent.NONE
    assert fsm.feed(0.8) == VADEvent.NONE
    assert fsm.feed(0.8) == VADEvent.SPEECH_START


def test_no_speech_start_if_interrupted():
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=5)
    fsm.feed(0.8)
    fsm.feed(0.8)
    assert fsm.feed(0.2) == VADEvent.NONE
    assert fsm.feed(0.8) == VADEvent.NONE  # Only 1 now


def test_speech_end_after_silence():
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=3)
    fsm.feed(0.8)
    fsm.feed(0.8)
    fsm.feed(0.8)  # SPEECH_START
    assert fsm.feed(0.1) == VADEvent.NONE
    assert fsm.feed(0.1) == VADEvent.NONE
    assert fsm.feed(0.1) == VADEvent.SPEECH_END


def test_silence_count_resets_on_speech():
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=3)
    fsm.feed(0.8)
    fsm.feed(0.8)
    fsm.feed(0.8)  # SPEECH_START
    fsm.feed(0.1)
    fsm.feed(0.1)
    assert fsm.feed(0.8) == VADEvent.NONE  # Silence reset
    assert fsm.feed(0.1) == VADEvent.NONE  # Count starts over


def test_mid_range_prob_does_not_end_speech():
    """Prob between silence_threshold and threshold should NOT trigger SPEECH_END."""
    fsm = VADStateMachine(
        threshold=0.5, min_onset_chunks=3, silence_chunks_needed=3, silence_threshold=0.3
    )
    fsm.feed(0.8)
    fsm.feed(0.8)
    fsm.feed(0.8)  # SPEECH_START
    assert fsm.feed(0.4) == VADEvent.NONE
    assert fsm.feed(0.4) == VADEvent.NONE
    assert fsm.feed(0.4) == VADEvent.NONE
    assert fsm.speech_active  # Still in speech


def test_reset():
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=3)
    fsm.feed(0.8)
    fsm.feed(0.8)
    fsm.feed(0.8)  # SPEECH_START
    fsm.reset()
    assert fsm.feed(0.8) == VADEvent.NONE  # Need 3 more onset chunks
