import threading

import numpy as np

from src.audio.ring_buffer import RingBuffer


def test_push_and_len():
    buf = RingBuffer(max_chunks=5)
    chunk = np.zeros(512, dtype=np.float32)
    buf.push(chunk)
    assert len(buf) == 1


def test_max_capacity():
    buf = RingBuffer(max_chunks=3)
    for i in range(5):
        buf.push(np.full(512, i, dtype=np.float32))
    assert len(buf) == 3


def test_get_all():
    buf = RingBuffer(max_chunks=10)
    for i in range(3):
        buf.push(np.full(512, i, dtype=np.float32))
    chunks = buf.get_all()
    assert len(chunks) == 3
    assert chunks[0][0] == 0
    assert chunks[2][0] == 2


def test_clear():
    buf = RingBuffer(max_chunks=10)
    buf.push(np.zeros(512, dtype=np.float32))
    buf.clear()
    assert len(buf) == 0


def test_thread_safe():
    buf = RingBuffer(max_chunks=100)

    def pusher():
        for _ in range(50):
            buf.push(np.zeros(512, dtype=np.float32))

    threads = [threading.Thread(target=pusher) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(buf) == 100  # capped at max_chunks
