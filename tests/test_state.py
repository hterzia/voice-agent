import threading

from src.state import AgentState, AgentStateManager, InterruptMode


def test_initial_state():
    mgr = AgentStateManager()
    assert mgr.state == AgentState.LISTENING


def test_state_transitions():
    mgr = AgentStateManager()
    mgr.transition(AgentState.PROCESSING)
    assert mgr.state == AgentState.PROCESSING
    mgr.transition(AgentState.THINKING)
    assert mgr.state == AgentState.THINKING
    mgr.transition(AgentState.SPEAKING)
    assert mgr.state == AgentState.SPEAKING
    mgr.transition(AgentState.LISTENING)
    assert mgr.state == AgentState.LISTENING


def test_is_interrupted():
    mgr = AgentStateManager()
    mgr.transition(AgentState.SPEAKING)
    assert not mgr.is_interrupted()
    mgr.transition(AgentState.INTERRUPTED)
    assert mgr.is_interrupted()


def test_interrupt_mode_default():
    mgr = AgentStateManager()
    assert mgr.interrupt_mode == InterruptMode.SMART


def test_thread_safety():
    mgr = AgentStateManager()
    results = []

    def toggle(n):
        for _ in range(n):
            mgr.transition(AgentState.SPEAKING)
            mgr.transition(AgentState.LISTENING)
        results.append(True)

    threads = [threading.Thread(target=toggle, args=(100,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 4
    assert mgr.state in (AgentState.LISTENING, AgentState.SPEAKING)


def test_stop_playback_event():
    mgr = AgentStateManager()
    assert not mgr.stop_playback.is_set()
    mgr.request_stop_playback()
    assert mgr.stop_playback.is_set()
    mgr.clear_stop_playback()
    assert not mgr.stop_playback.is_set()
