"""Manual loopback test: mic -> queue -> speakers.

Usage:
    python scripts/e2e/test_audio.py

Speak into the microphone and listen through the speakers.
Press Ctrl+C to stop.
"""

import asyncio
import logging
import sys

# Allow running from anywhere without installing the package.
from pathlib import Path

import janus

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from audio.capture import AudioCapture
from audio.playback import AudioPlayback

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-28s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Use the same sample rate for both capture and playback so the
# loopback sounds correct (no resampling needed).
LOOPBACK_RATE = 16_000
CHUNK_SAMPLES = 512


async def main() -> None:
    q: janus.Queue = janus.Queue(maxsize=50)

    capture = AudioCapture(
        sample_rate=LOOPBACK_RATE,
        channels=1,
        chunk_samples=CHUNK_SAMPLES,
        queue=q,
    )
    playback = AudioPlayback(
        sample_rate=LOOPBACK_RATE,
        channels=1,
        queue=q,
    )

    capture.start()
    playback.start()

    print()
    print("Loopback active \u2014 speak into mic, hear through speakers. Ctrl+C to stop.")
    print()

    try:
        # Keep the event loop alive until interrupted.
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        pass
    finally:
        playback.stop()
        capture.stop()
        q.close()
        await q.wait_closed()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log.info("Loopback stopped by user")
