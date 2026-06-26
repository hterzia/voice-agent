import numpy as np
import pytest

from src.telephony.hold import SilenceHoldAudio, WavFileHoldAudio


@pytest.mark.asyncio
async def test_silence_hold_audio():
    hold = SilenceHoldAudio()
    chunks = []
    async for chunk in hold.stream():
        chunks.append(chunk)
        if len(chunks) >= 3:
            break
    assert all(isinstance(c, np.ndarray) for c in chunks)
    assert all(c.dtype == np.float32 for c in chunks)
    assert all(np.allclose(c, 0.0) for c in chunks)


@pytest.mark.asyncio
async def test_silence_chunk_size():
    hold = SilenceHoldAudio()
    async for chunk in hold.stream():
        assert chunk.shape == (2400,)  # 100ms at 24kHz
        break


@pytest.mark.asyncio
async def test_wav_file_hold_audio():
    hold = WavFileHoldAudio("assets/hold.wav")
    chunks = []
    async for chunk in hold.stream():
        chunks.append(chunk)
        if len(chunks) >= 3:
            break
    assert all(isinstance(c, np.ndarray) for c in chunks)
    assert all(c.dtype == np.float32 for c in chunks)
    # Should have actual audio content (not silence)
    assert any(np.abs(c).max() > 0.01 for c in chunks)


@pytest.mark.asyncio
async def test_wav_file_chunk_size():
    hold = WavFileHoldAudio("assets/hold.wav", chunk_ms=100)
    async for chunk in hold.stream():
        assert chunk.shape == (2400,)  # 100ms at 24kHz
        break


@pytest.mark.asyncio
async def test_wav_file_missing_raises():
    hold = WavFileHoldAudio("/nonexistent/file.wav")
    with pytest.raises(FileNotFoundError):
        async for _ in hold.stream():
            break


@pytest.mark.asyncio
async def test_wav_file_loops():
    """WAV file should loop — yielding more chunks than the file contains."""
    hold = WavFileHoldAudio("assets/hold.wav", chunk_ms=100)
    # hold.wav is 3 seconds = 30 chunks at 100ms
    # Collecting 35 chunks proves it looped
    chunks = []
    async for chunk in hold.stream():
        chunks.append(chunk)
        if len(chunks) >= 35:
            break
    assert len(chunks) == 35
