"""Pipeline harness that runs benchmark test cases through real providers with per-stage timing."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from src.benchmark.corpus import TestCase
from src.benchmark.metrics import compute_wer, normalize_text
from src.pipeline.hooks import PipelineHooks

log = logging.getLogger(__name__)


@dataclass
class VADResult:
    onset_time: float
    speech_duration: float
    speech_audio: np.ndarray
    status: str = "ok"  # "ok" | "no_speech"


@dataclass
class LLMResult:
    full_text: str
    token_count: int
    first_token_time: float
    first_flush_time: float
    end_time: float
    flush_segments: list[str] = field(default_factory=list)
    flush_count: int = 0


@dataclass
class TTSResult:
    first_audio_time: float
    end_time: float
    total_samples: int = 0
    audio_duration: float = 0.0


@dataclass
class CaseResult:
    case_id: str
    timings: dict = field(default_factory=dict)
    transcript_raw: str = ""
    transcript_norm: str = ""
    wer: float = 0.0
    wer_details: dict = field(default_factory=dict)
    response: str = ""
    audio_samples: int = 0
    audio_duration: float = 0.0
    status: str = "completed"
    error_stage: str | None = None  # None | "vad" | "asr" | "llm" | "tts"


class BenchmarkHarness:
    """Runs individual test cases through the full VAD -> ASR -> LLM -> TTS pipeline."""

    def __init__(self, config, vad, asr, llm, tts, case_timeout: float = 60.0):
        self.config = config
        self.vad = vad
        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.case_timeout = case_timeout

    async def run_case(self, case: TestCase) -> CaseResult:
        """Run a single test case through all pipeline stages and return results."""
        try:
            return await asyncio.wait_for(self._run_case_inner(case), timeout=self.case_timeout)
        except TimeoutError:
            log.warning("[%s] Case timed out after %.0fs", case.id, self.case_timeout)
            n = len(case.ground_truth.split())
            return CaseResult(
                case_id=case.id,
                status="error",
                error_stage="timeout",
                wer=1.0,
                wer_details={"S": 0, "I": 0, "D": n, "N": n},
            )
        except Exception:
            log.exception("[%s] Unexpected error", case.id)
            n = len(case.ground_truth.split())
            return CaseResult(
                case_id=case.id,
                status="error",
                error_stage="unknown",
                wer=1.0,
                wer_details={"S": 0, "I": 0, "D": n, "N": n},
            )

    async def _run_case_inner(self, case: TestCase) -> CaseResult:
        timings: dict = {}
        t0 = perf_counter()

        # ---- Stage 1: VAD ----
        vad_result = self._run_vad(case.audio)
        timings["vad_onset"] = vad_result.onset_time
        timings["vad_duration"] = vad_result.speech_duration

        if vad_result.status == "no_speech":
            n = len(case.ground_truth.split())
            return CaseResult(
                case_id=case.id,
                timings=timings,
                status="no_speech",
                error_stage="vad",
                wer=1.0,
                wer_details={"S": 0, "I": 0, "D": n, "N": n},
            )

        # ---- Stage 2: ASR ----
        try:
            asr_start = perf_counter()
            transcript = await self._run_asr(vad_result.speech_audio)
            timings["asr_latency"] = perf_counter() - asr_start
        except Exception:
            log.exception("[%s] ASR failed", case.id)
            n = len(case.ground_truth.split())
            return CaseResult(
                case_id=case.id,
                timings=timings,
                status="error",
                error_stage="asr",
                wer=1.0,
                wer_details={"S": 0, "I": 0, "D": n, "N": n},
            )

        # ---- Compute WER immediately after ASR (before LLM/TTS) ----
        # This ensures WER reflects ASR accuracy only, not downstream failures
        wer_val, wer_det = compute_wer(case.ground_truth, transcript)

        # ---- Stage 3: LLM + TextFlusher ----
        try:
            t1 = perf_counter()
            llm_result = await self._run_llm(transcript)
            timings["llm_first_token"] = llm_result.first_token_time - t1
            timings["llm_total"] = llm_result.end_time - t1
            timings["llm_tokens_generated"] = llm_result.token_count
            timings["llm_tokens_per_second"] = (
                llm_result.token_count / timings["llm_total"] if timings["llm_total"] > 0 else 0
            )
            timings["flusher_first_flush"] = llm_result.first_flush_time - t1
            timings["flusher_wait"] = llm_result.first_flush_time - llm_result.first_token_time
            timings["flusher_flush_count"] = llm_result.flush_count
        except Exception:
            log.exception("[%s] LLM failed", case.id)
            return CaseResult(
                case_id=case.id,
                timings=timings,
                status="error",
                error_stage="llm",
                transcript_raw=transcript,
                transcript_norm=normalize_text(transcript),
                wer=wer_val,
                wer_details=wer_det,  # Real WER preserved
            )

        if not llm_result.flush_segments:
            return CaseResult(
                case_id=case.id,
                timings=timings,
                status="empty_response",
                error_stage="llm",
                transcript_raw=transcript,
                transcript_norm=normalize_text(transcript),
                response=llm_result.full_text,
                wer=wer_val,
                wer_details=wer_det,
            )

        # ---- Stage 4: TTS ----
        try:
            t2 = perf_counter()
            tts_result = await self._run_tts(llm_result.flush_segments)
            timings["tts_first_audio"] = tts_result.first_audio_time - t2
            timings["tts_total"] = tts_result.end_time - t2
            timings["tts_rtf"] = (
                tts_result.audio_duration / timings["tts_total"] if timings["tts_total"] > 0 else 0
            )
        except Exception:
            log.exception("[%s] TTS failed", case.id)
            return CaseResult(
                case_id=case.id,
                timings=timings,
                status="error",
                error_stage="tts",
                transcript_raw=transcript,
                transcript_norm=normalize_text(transcript),
                response=llm_result.full_text,
                wer=wer_val,
                wer_details=wer_det,  # Real WER preserved
            )

        # ---- Derived timings ----
        timings["time_to_first_audio"] = (
            timings["asr_latency"]
            + timings["llm_first_token"]
            + timings["flusher_wait"]
            + timings["tts_first_audio"]
        )
        timings["total_latency"] = perf_counter() - t0

        return CaseResult(
            case_id=case.id,
            timings=timings,
            status="completed",
            transcript_raw=transcript,
            transcript_norm=normalize_text(transcript),
            wer=wer_val,
            wer_details=wer_det,
            response=llm_result.full_text,
            audio_samples=tts_result.total_samples,
            audio_duration=tts_result.audio_duration,
        )

    def _run_vad(self, audio: np.ndarray) -> VADResult:
        """Run VAD on the audio to detect speech region."""
        from src.pipeline.vad_fsm import VADEvent, VADStateMachine

        chunk_size = self.config.audio.chunk_samples
        sample_rate = self.config.audio.capture_sample_rate
        silence_chunks = self.config.vad.min_silence_duration_ms // 32
        min_onset = max(3, self.config.vad.min_speech_duration_ms // 32)

        fsm = VADStateMachine(
            threshold=self.config.vad.threshold,
            min_onset_chunks=min_onset,
            silence_chunks_needed=silence_chunks,
        )
        pending: list[np.ndarray] = []
        speech_chunks: list[np.ndarray] = []
        onset_chunk_index = 0

        for i in range(0, len(audio), chunk_size):
            chunk = audio[i : i + chunk_size]
            if len(chunk) < chunk_size:
                chunk = np.pad(chunk, (0, chunk_size - len(chunk)))

            prob = self.vad.process_chunk(chunk)
            event = fsm.feed(prob)

            if event == VADEvent.SPEECH_START:
                onset_chunk_index = i // chunk_size
                speech_chunks.extend(pending)
                pending.clear()
            elif event == VADEvent.SPEECH_END:
                break
            elif not fsm.speech_active:
                pending.append(chunk)
                if len(pending) > min_onset:
                    pending.pop(0)
            else:
                speech_chunks.append(chunk)

        self.vad.reset()

        if not speech_chunks:
            return VADResult(0, 0, np.array([], dtype=np.float32), "no_speech")

        speech_audio = np.concatenate(speech_chunks)
        onset_time = (onset_chunk_index * chunk_size) / sample_rate
        return VADResult(onset_time, len(speech_audio) / sample_rate, speech_audio, "ok")

    async def _run_asr(self, speech_audio: np.ndarray) -> str:
        """Run ASR on the detected speech audio."""
        chunk_size = self.config.audio.chunk_samples
        await self.asr.start_stream()
        for i in range(0, len(speech_audio), chunk_size):
            await self.asr.feed_audio(speech_audio[i : i + chunk_size])
        return await self.asr.finalize()

    async def _run_llm(self, transcript: str) -> LLMResult:
        """Run LLM with TextFlusher to generate response segments."""
        from src.llm.prompts import SYSTEM_PROMPT
        from src.pipeline.streaming import TextFlusher

        flusher = TextFlusher(first_flush_words=self.config.streaming.first_flush_words)
        tokens: list[str] = []
        flush_segments: list[str] = []
        first_token_time = None
        first_flush_time = None
        t0 = perf_counter()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ]

        async for token in self.llm.chat_stream(
            messages=messages,
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
        ):
            now = perf_counter()
            if first_token_time is None:
                first_token_time = now
            tokens.append(token)
            flush_text = flusher.feed(token)
            if flush_text:
                if first_flush_time is None:
                    first_flush_time = now
                flush_segments.append(flush_text)

        remaining = flusher.flush_remaining()
        if remaining:
            if first_flush_time is None:
                first_flush_time = perf_counter()
            flush_segments.append(remaining)

        return LLMResult(
            full_text="".join(tokens),
            token_count=len(tokens),
            first_token_time=first_token_time or t0,
            first_flush_time=first_flush_time or t0,
            end_time=perf_counter(),
            flush_segments=flush_segments,
            flush_count=len(flush_segments),
        )

    async def _run_tts(self, flush_segments: list[str]) -> TTSResult:
        """Run TTS on all flush segments and collect audio."""
        all_chunks: list[np.ndarray] = []
        first_audio_time = None
        t0 = perf_counter()

        for text in flush_segments:
            async for pcm_chunk in self.tts.synthesize_stream(text):
                if first_audio_time is None:
                    first_audio_time = perf_counter()
                all_chunks.append(pcm_chunk)

        total_samples = sum(len(c) for c in all_chunks)
        return TTSResult(
            first_audio_time=first_audio_time or t0,
            end_time=perf_counter(),
            total_samples=total_samples,
            audio_duration=total_samples / 24000.0,
        )


class BenchmarkHooks(PipelineHooks):
    """Records pipeline events during live benchmark sessions.

    Wraps the orchestrator's hook interface to capture per-turn timing
    data and store it in the benchmark SQLite database.
    """

    def __init__(self, store, run_id: str):
        self.store = store
        self.run_id = run_id
        self._turn_count = 0
        self._turn_start = None
        self._marks: dict[str, float] = {}

    async def on_state_change(self, state: str) -> None:
        now = perf_counter()
        if state == "processing":
            self._turn_start = now
        elif state == "speaking":
            self._marks["speaking_start"] = now

    async def on_transcript(self, role: str, text: str) -> None:
        if role == "user" and self._turn_start is None:
            self._turn_start = perf_counter()

    async def on_latency(self, report: dict) -> None:
        """Store the orchestrator's latency report as a live measurement."""
        if not report:
            return
        self._turn_count += 1
        try:
            self.store.insert_measurement(
                run_id=self.run_id,
                case_id=f"live-{self._turn_count:03d}",
                repeat_num=1,
                timings=report,
                wer=0.0,  # No ground truth in live mode
            )
        except Exception as e:
            logging.getLogger(__name__).warning("Failed to store live measurement: %s", e)
        self._marks.clear()
        self._turn_start = None

    async def on_vad_level(self, probability: float) -> None:
        pass  # Not stored in benchmark mode
