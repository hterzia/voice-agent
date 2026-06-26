import threading
from enum import Enum


class AgentState(Enum):
    LISTENING = "listening"
    PROCESSING = "processing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    OPERATOR = "operator"


class InterruptMode(Enum):
    ALWAYS = "always"
    SMART = "smart"
    RESISTANT = "resistant"
    NEVER = "never"


class AgentStateManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = AgentState.LISTENING
        self._interrupt_mode = InterruptMode.SMART
        self.stop_playback = threading.Event()
        self.call_complete = threading.Event()  # set when DONE/FAILED signal fires

    @property
    def state(self) -> AgentState:
        with self._lock:
            return self._state

    @property
    def interrupt_mode(self) -> InterruptMode:
        with self._lock:
            return self._interrupt_mode

    @interrupt_mode.setter
    def interrupt_mode(self, mode: InterruptMode) -> None:
        with self._lock:
            self._interrupt_mode = mode

    def transition(self, new_state: AgentState) -> None:
        with self._lock:
            self._state = new_state

    def is_interrupted(self) -> bool:
        with self._lock:
            return self._state == AgentState.INTERRUPTED

    def request_stop_playback(self) -> None:
        self.stop_playback.set()

    def clear_stop_playback(self) -> None:
        self.stop_playback.clear()
