"""WebRTC audio handler — bridges browser mic/speaker to janus queues."""

from __future__ import annotations

import asyncio
import logging
import os

import janus
import numpy as np
import torch
import torchaudio
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import AudioStreamTrack
from av import AudioFrame

from src.audio.codec import float32_to_int16, int16_to_float32
from src.preprocessing.agc import AutomaticGainControl
from src.preprocessing.rnnoise import NoiseSuppressor

log = logging.getLogger(__name__)

# RNNoise processes fixed 480-sample frames (10ms at 48kHz).
_RNNOISE_FRAME_SIZE = 480


class WebRTCAudioHandler:
    """Bridges browser WebRTC audio to/from janus queues."""

    def __init__(self, capture_queue: janus.Queue, playback_queue: janus.Queue):
        self._capture_q = capture_queue
        self._playback_q = playback_queue
        self._pcs: set[RTCPeerConnection] = set()
        self._resampler: torchaudio.transforms.Resample | None = None
        self._agc = AutomaticGainControl(target_rms=0.1, smoothing=0.95)
        self._denoiser = NoiseSuppressor()
        # Count of capture chunks dropped because the capture queue was full
        # (janus.SyncQueueFull). Non-zero points at a stalled consumer.
        self._capture_drops = 0
        log.info(
            "WebRTC preprocessing: AGC=enabled, RNNoise=%s",
            "enabled" if self._denoiser.available else "disabled (not installed)",
        )

    async def handle_offer(self, sdp: str, offer_type: str) -> dict:
        """Process WebRTC offer from browser, return answer SDP."""
        # Drain stale TTS audio from previous sessions so the new client
        # doesn't hear leftover responses from before they connected.
        drained = 0
        try:
            while True:
                self._playback_q.sync_q.get_nowait()
                drained += 1
        except Exception:
            pass
        if drained:
            log.info("Drained %d stale audio chunks from playback queue", drained)

        pc = RTCPeerConnection()
        self._pcs.add(pc)

        @pc.on("connectionstatechange")
        async def on_state():
            log.info("WebRTC state: %s", pc.connectionState)
            if pc.connectionState in ("failed", "closed"):
                self._pcs.discard(pc)

        @pc.on("track")
        def on_track(track: MediaStreamTrack):
            log.info("Received %s track from browser", track.kind)
            if track.kind == "audio":
                asyncio.ensure_future(self._consume_track(track))

        offer = RTCSessionDescription(sdp=sdp, type=offer_type)
        await pc.setRemoteDescription(offer)

        playback_track = PlaybackAudioTrack(self._playback_q)
        pc.addTrack(playback_track)

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
        }

    async def _consume_track(self, track: MediaStreamTrack):
        """Read audio frames from browser mic, push to capture queue.

        WebRTC sends 960 samples at 48kHz (20ms) per frame.
        After resampling to 16kHz, that's only 320 samples — less than
        the 512-sample chunks the VAD expects. So we accumulate resampled
        samples in a carryover buffer and emit 512-sample chunks as they fill.
        """
        frame_count = 0
        chunk_count = 0
        carryover = np.array([], dtype=np.float32)

        while True:
            try:
                frame = await track.recv()
            except Exception:
                log.info(
                    "Browser audio track ended after %d frames, %d chunks", frame_count, chunk_count
                )
                break

            frame_count += 1
            if frame_count == 1:
                log.info(
                    "First audio frame: rate=%d samples=%d format=%s layout=%s",
                    frame.sample_rate,
                    frame.samples,
                    frame.format.name,
                    frame.layout.name,
                )
                if frame.sample_rate != 16000:
                    self._resampler = torchaudio.transforms.Resample(frame.sample_rate, 16000)
                    log.info("Created resampler: %d → 16000 Hz", frame.sample_rate)
            if frame_count % 500 == 0:
                log.info("Audio: %d frames, %d chunks pushed", frame_count, chunk_count)

            # Convert to numpy float32
            audio = frame.to_ndarray()
            if audio.dtype != np.float32:
                audio = int16_to_float32(audio)

            # Handle stereo: av's to_ndarray() for packed stereo s16 returns
            # shape (1, N*channels) with interleaved L,R samples.
            # For planar formats it returns (channels, N).
            n_channels = frame.layout.channels
            if n_channels and len(n_channels) > 1:
                # Stereo: de-interleave and take the channel with more energy
                flat = audio.flatten()
                ch0 = flat[0 :: len(n_channels)]
                ch1 = flat[1 :: len(n_channels)]
                ch0_energy = np.mean(ch0**2)
                ch1_energy = np.mean(ch1**2)
                audio = ch0 if ch0_energy >= ch1_energy else ch1
            else:
                audio = audio.flatten()

            # Remove DC offset (high-pass at ~20Hz)
            audio = audio - np.mean(audio)

            # Normalize volume (AGC) then suppress background noise (RNNoise).
            # Both run at 48kHz before resampling for best results.
            audio = self._agc.process(audio)
            if self._denoiser.available:
                # RNNoise requires fixed 480-sample frames; process in chunks.
                denoised_frames: list[np.ndarray] = []
                for i in range(0, len(audio) - _RNNOISE_FRAME_SIZE + 1, _RNNOISE_FRAME_SIZE):
                    denoised_frames.append(
                        self._denoiser.process(audio[i : i + _RNNOISE_FRAME_SIZE])
                    )
                remainder = len(audio) % _RNNOISE_FRAME_SIZE
                if remainder:
                    denoised_frames.append(audio[-remainder:])
                if denoised_frames:
                    audio = np.concatenate(denoised_frames)

            # Resample to 16kHz using torchaudio (proper anti-aliasing filter)
            if self._resampler is not None:
                tensor = torch.from_numpy(audio).unsqueeze(0)
                resampled = self._resampler(tensor)
                audio = resampled.squeeze(0).numpy()

            # Accumulate resampled samples and emit 512-sample chunks
            carryover = np.concatenate([carryover, audio])
            while len(carryover) >= 512:
                chunk = carryover[:512].astype(np.float32)
                carryover = carryover[512:]
                try:
                    self._capture_q.sync_q.put_nowait(chunk)
                    chunk_count += 1
                except janus.SyncQueueFull:
                    self._capture_drops += 1

    def stats(self) -> dict:
        """Read-only snapshot of capture-side observability counters."""
        return {"capture_drops": self._capture_drops}

    async def close(self):
        for pc in list(self._pcs):
            await pc.close()
        self._pcs.clear()


class PlaybackAudioTrack(AudioStreamTrack):
    """Reads TTS PCM from playback queue and serves as a WebRTC audio track.

    TTS outputs variable-length chunks at 24kHz. This track resamples them
    to 48kHz (2x upsample), buffers into fixed 960-sample frames (20ms),
    and paces output to real-time so the browser receives a steady stream
    instead of bursts.
    """

    kind = "audio"

    def __init__(self, playback_queue: janus.Queue):
        super().__init__()
        self._queue = playback_queue
        self._samples_per_frame = 960  # 20ms at 48kHz
        self._pts = 0
        self._buffer = np.array([], dtype=np.float32)
        self._start_time: float | None = None
        # Count of frames we had to pad with silence because the playback queue
        # was empty (buffer underrun). A non-zero total at teardown points at
        # playback starvation rather than a TTS/synthesis problem. See
        # docs/audio-debugging.md §3.
        self._underruns = 0

        # Sampled pacing-drift accumulator (observation only — never feeds back
        # into the sleep below). drift = elapsed - expected_time at each recv():
        # positive means we are running behind the ideal real-time schedule.
        self._drift_max = 0.0
        self._drift_sum = 0.0
        self._drift_samples = 0

        # Optional debug capture (off by default). Set VA_DEBUG_AUDIO_DUMP to a
        # directory to dump the raw TTS feed (24k) and what is actually emitted
        # to the browser (48k, incl. underrun silence frames) as float32 .f32
        # files, for offline stutter analysis. Zero overhead when unset.
        self._dump_tts = None
        self._dump_out = None
        dump_dir = os.environ.get("VA_DEBUG_AUDIO_DUMP")
        if not dump_dir and os.path.isdir("/tmp/orb-audio-debug"):
            dump_dir = "/tmp/orb-audio-debug"  # marker-dir enable (no env/unit edit needed)
        if dump_dir:
            try:
                os.makedirs(dump_dir, exist_ok=True)
                self._dump_tts = open(os.path.join(dump_dir, "orb_tts_24k.f32"), "ab")
                self._dump_out = open(os.path.join(dump_dir, "orb_emitted_48k.f32"), "ab")
                log.info("PlaybackAudioTrack: dumping debug audio to %s", dump_dir)
            except Exception as e:  # pragma: no cover - debug aid only
                log.warning("Audio dump open failed: %s", e)
                self._dump_tts = self._dump_out = None

    async def recv(self) -> AudioFrame:
        # Pace output to real-time — without this, aiortc calls recv() in a
        # tight loop and the browser gets audio bursts (slow start, fast end).
        if self._start_time is None:
            self._start_time = asyncio.get_event_loop().time()
        expected_time = self._pts / 48000
        elapsed = asyncio.get_event_loop().time() - self._start_time
        # Observe pacing drift (read-only; does not affect the sleep below).
        drift = elapsed - expected_time
        if drift > self._drift_max:
            self._drift_max = drift
        self._drift_sum += drift
        self._drift_samples += 1
        if expected_time > elapsed:
            await asyncio.sleep(expected_time - elapsed)

        # Fill buffer from queue until we have enough for one frame
        while len(self._buffer) < self._samples_per_frame:
            try:
                pcm_24k = self._queue.async_q.get_nowait()
            except Exception:
                break

            # Resample 24kHz → 48kHz: 2x upsample via linear interp
            if len(pcm_24k) > 0:
                if self._dump_tts is not None:
                    self._dump_tts.write(np.asarray(pcm_24k, dtype=np.float32).tobytes())
                n_out = len(pcm_24k) * 2
                indices = np.linspace(0, len(pcm_24k) - 1, n_out)
                pcm_48k = np.interp(indices, np.arange(len(pcm_24k)), pcm_24k).astype(np.float32)
                self._buffer = np.concatenate([self._buffer, pcm_48k])

        # Emit one frame (pad with silence if buffer is short)
        if len(self._buffer) >= self._samples_per_frame:
            frame_data = self._buffer[: self._samples_per_frame]
            self._buffer = self._buffer[self._samples_per_frame :]
        else:
            frame_data = np.zeros(self._samples_per_frame, dtype=np.float32)
            self._underruns += 1

        if self._dump_out is not None:
            self._dump_out.write(np.asarray(frame_data, dtype=np.float32).tobytes())

        pcm_int16 = float32_to_int16(frame_data)

        frame = AudioFrame(format="s16", layout="mono", samples=self._samples_per_frame)
        frame.sample_rate = 48000
        frame.pts = self._pts
        self._pts += self._samples_per_frame
        frame.planes[0].update(pcm_int16.tobytes())

        return frame

    def stats(self) -> dict:
        """Read-only snapshot of playback observability counters."""
        mean = self._drift_sum / self._drift_samples if self._drift_samples else None
        return {
            "underruns": self._underruns,
            "drift_max_s": self._drift_max,
            "drift_mean_s": mean,
        }

    def stop(self) -> None:
        if self._underruns:
            log.info("AUDIO_UNDERRUN web playback padded %d silence frame(s)", self._underruns)
        s = self.stats()
        log.info(
            "PLAYBACK_STATS web underruns=%d drift_max_s=%.4f drift_mean_s=%s",
            s["underruns"],
            s["drift_max_s"],
            "n/a" if s["drift_mean_s"] is None else f"{s['drift_mean_s']:.4f}",
        )
        for f in (self._dump_tts, self._dump_out):
            if f is not None:
                try:
                    f.flush()
                    f.close()
                except Exception:  # pragma: no cover - debug aid only
                    pass
        self._dump_tts = None
        self._dump_out = None
        super().stop()
