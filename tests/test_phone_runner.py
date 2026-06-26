"""Tests for src.benchmark.phone_runner — scenario loading, preflight, audio helpers."""

import time
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import yaml

pytest.importorskip("torch", reason="requires the 'phone' extra")
from src.audio.codec import write_wav
from src.benchmark.phone_runner import (
    PhoneScenario,
    PhoneTestRunner,
    SessionResult,
    TurnResult,
)
from src.benchmark.twilio_config import TwilioConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_twilio_config() -> TwilioConfig:
    return TwilioConfig(
        account_sid="AC" + "x" * 30,
        auth_token="a" * 32,
        phone_number="+15551234567",
        target_phone="+15559876543",
    )


def _make_runner(twilio_config=None) -> PhoneTestRunner:
    """Build a PhoneTestRunner with optional twilio config."""
    return PhoneTestRunner(twilio_config=twilio_config)


def _write_wav(path: Path, pcm: np.ndarray, rate: int = 16000) -> None:
    """Write a mono 16-bit WAV to *path*."""
    pcm_int = pcm.clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm_int.tobytes())


# ---------------------------------------------------------------------------
# load_scenario
# ---------------------------------------------------------------------------


def test_load_scenario(tmp_path):
    """Valid YAML loads into a PhoneScenario with correct fields."""
    scenario_data = {
        "name": "greeting_test",
        "turns": [
            {"audio": "hello.wav", "text": "hello", "max_latency_ms": 5000},
            {"audio": "goodbye.wav", "text": "goodbye", "max_latency_ms": 3000},
        ],
    }
    yaml_file = tmp_path / "scenario.yaml"
    yaml_file.write_text(yaml.dump(scenario_data))

    scenario = PhoneTestRunner.load_scenario(str(yaml_file))

    assert isinstance(scenario, PhoneScenario)
    assert scenario.name == "greeting_test"
    assert len(scenario.turns) == 2
    assert scenario.turns[0]["audio"] == "hello.wav"
    assert scenario.turns[1]["text"] == "goodbye"


def test_load_scenario_missing_file():
    """Non-existent YAML raises an exception."""
    with pytest.raises(Exception):  # FileNotFoundError or OSError
        PhoneTestRunner.load_scenario("/nonexistent/path/scenario.yaml")


# ---------------------------------------------------------------------------
# preflight_phone
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_preflight_phone_connected():
    """Fully healthy phone returns no issues."""
    runner = _make_runner()

    mock_adb = AsyncMock()
    mock_adb.is_connected.return_value = True
    mock_adb.is_rooted.return_value = True
    mock_adb.get_call_state.return_value = MagicMock(value="idle")
    mock_adb.shell = AsyncMock(
        side_effect=[
            "mSignalStrength: SignalStrength{...}",  # signal check
            "/data/local/tmp/volte.dex",  # dex check
        ]
    )

    # CallState.IDLE comparison — the code does `state != CallState.IDLE`
    # We need the mock call_state to equal CallState.IDLE
    from enum import Enum

    class _CS(Enum):
        IDLE = "idle"

    mock_adb.get_call_state.return_value = _CS.IDLE

    with patch("src.benchmark.phone_runner.PhoneTestRunner.preflight_phone") as _patched:
        # Instead of deep-mocking the import chain, mock the whole ADBController
        pass

    # Do the real thing via patching imports inside the method
    with patch.dict(
        "sys.modules",
        {
            "tests.harness.adb": MagicMock(
                ADBController=MagicMock(return_value=mock_adb),
                CallState=_CS,
            ),
        },
    ):
        issues = await runner.preflight_phone()

    assert issues == []


@pytest.mark.asyncio
async def test_preflight_phone_not_connected():
    """Disconnected phone reports 'not connected'."""
    runner = _make_runner()

    mock_adb = AsyncMock()
    mock_adb.is_connected.return_value = False

    with patch.dict(
        "sys.modules",
        {
            "tests.harness.adb": MagicMock(
                ADBController=MagicMock(return_value=mock_adb),
            ),
        },
    ):
        issues = await runner.preflight_phone()

    assert any("not connected" in i.lower() for i in issues)


@pytest.mark.asyncio
async def test_preflight_phone_not_rooted():
    """Connected but unrooted phone reports rooting issue."""
    runner = _make_runner()

    from enum import Enum

    class _CS(Enum):
        IDLE = "idle"

    mock_adb = AsyncMock()
    mock_adb.is_connected.return_value = True
    mock_adb.is_rooted.return_value = False
    mock_adb.get_call_state.return_value = _CS.IDLE
    mock_adb.shell = AsyncMock(
        side_effect=[
            "mSignalStrength: SignalStrength{...}",
        ]
    )

    with patch.dict(
        "sys.modules",
        {
            "tests.harness.adb": MagicMock(
                ADBController=MagicMock(return_value=mock_adb),
                CallState=_CS,
            ),
        },
    ):
        issues = await runner.preflight_phone()

    assert any("not rooted" in i.lower() for i in issues)


@pytest.mark.asyncio
async def test_preflight_phone_in_call():
    """Phone in OFFHOOK state reports 'already in a call'."""
    runner = _make_runner()

    from enum import Enum

    class _CS(Enum):
        IDLE = "idle"
        OFFHOOK = "offhook"

    mock_adb = AsyncMock()
    mock_adb.is_connected.return_value = True
    mock_adb.is_rooted.return_value = True
    mock_adb.get_call_state.return_value = _CS.OFFHOOK
    mock_adb.shell = AsyncMock(
        side_effect=[
            "mSignalStrength: SignalStrength{...}",
        ]
    )

    with patch.dict(
        "sys.modules",
        {
            "tests.harness.adb": MagicMock(
                ADBController=MagicMock(return_value=mock_adb),
                CallState=_CS,
            ),
        },
    ):
        issues = await runner.preflight_phone()

    assert any("already in a call" in i.lower() for i in issues)


# ---------------------------------------------------------------------------
# preflight_twilio
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_preflight_twilio_no_config():
    """No Twilio config → reports that config is missing."""
    runner = _make_runner(twilio_config=None)
    issues = await runner.preflight_twilio()
    assert any("no twilio config" in i.lower() for i in issues)


@pytest.mark.asyncio
async def test_preflight_twilio_missing_ngrok():
    """Missing ngrok binary reports the issue."""
    runner = _make_runner(twilio_config=_valid_twilio_config())

    async def _raise_fnf(*args, **kwargs):
        raise FileNotFoundError("ngrok not found")

    with patch("asyncio.create_subprocess_exec", side_effect=_raise_fnf):
        issues = await runner.preflight_twilio()

    assert any("ngrok" in i.lower() for i in issues)


@pytest.mark.asyncio
async def test_preflight_twilio_valid():
    """Valid config + ngrok present → no issues."""
    runner = _make_runner(twilio_config=_valid_twilio_config())

    mock_proc = AsyncMock()
    mock_proc.returncode = 0
    mock_proc.communicate.return_value = (b"ngrok version 3.0.0", b"")

    with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
        issues = await runner.preflight_twilio()

    assert issues == []


# ---------------------------------------------------------------------------
# _load_and_preprocess
# ---------------------------------------------------------------------------


def test_load_and_preprocess_wav(tmp_path):
    """Loading a valid WAV returns a float32 array of expected length."""
    rate = 16000
    duration_s = 0.5
    n_samples = int(rate * duration_s)
    pcm = (np.sin(np.linspace(0, 2 * np.pi * 440, n_samples)) * 16000).astype(np.int16)
    wav_path = tmp_path / "test.wav"
    _write_wav(wav_path, pcm, rate)

    runner = _make_runner()
    result = runner._load_and_preprocess(str(wav_path))

    assert result is not None
    assert result.dtype == np.float32
    # Length should be the same (already 16kHz)
    assert len(result) == n_samples


def test_load_and_preprocess_resamples(tmp_path):
    """WAV at 8kHz is resampled to 16kHz (doubles sample count)."""
    rate = 8000
    n_samples = 4000  # 0.5s
    pcm = (np.sin(np.linspace(0, 2 * np.pi * 440, n_samples)) * 8000).astype(np.int16)
    wav_path = tmp_path / "test_8k.wav"
    _write_wav(wav_path, pcm, rate)

    runner = _make_runner()
    result = runner._load_and_preprocess(str(wav_path))

    assert result is not None
    assert result.dtype == np.float32
    # Resampled from 8kHz → 16kHz should roughly double the length
    assert len(result) == pytest.approx(n_samples * 2, abs=10)


def test_load_and_preprocess_missing():
    """Non-existent file returns None."""
    runner = _make_runner()
    result = runner._load_and_preprocess("/nonexistent/audio.wav")
    assert result is None


# ---------------------------------------------------------------------------
# write_wav (replaces removed PhoneTestRunner._save_wav)
# ---------------------------------------------------------------------------


def test_save_wav(tmp_path):
    """write_wav writes a readable WAV; int16 data round-trips correctly."""
    pcm = np.array([0, 1000, -1000, 32000, -32000], dtype=np.int16)
    out_path = tmp_path / "output.wav"
    write_wav(str(out_path), pcm, 16000)

    assert out_path.exists()

    with wave.open(str(out_path), "r") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 16000
        read_pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)

    np.testing.assert_array_equal(read_pcm, pcm)


def test_save_wav_creates_dirs(tmp_path):
    """write_wav creates intermediate directories."""
    pcm = np.zeros(100, dtype=np.int16)
    out_path = tmp_path / "a" / "b" / "c" / "out.wav"
    write_wav(str(out_path), pcm, 16000)
    assert out_path.exists()


def test_save_wav_float_clips(tmp_path):
    """Float32 input in [-1, 1] is converted to int16 via float32_to_int16."""
    # write_wav treats float32 as normalised [-1, 1]; values above 1.0 clip to
    # 32767, negative values mirror symmetrically.
    pcm_float = np.array([0.0, 1.0, -1.0], dtype=np.float32)
    out_path = tmp_path / "clipped.wav"
    write_wav(str(out_path), pcm_float, 16000)

    with wave.open(str(out_path), "r") as w:
        read_pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)

    assert read_pcm[1] == 32767  # 1.0 * 32767 = 32767
    assert read_pcm[2] == -32767  # -1.0 * 32767 = -32767


# ---------------------------------------------------------------------------
# Dataclass fields
# ---------------------------------------------------------------------------


def test_turn_result_fields():
    """TurnResult exposes all expected fields with defaults."""
    tr = TurnResult(turn_num=0, sent_text="hello")
    assert tr.turn_num == 0
    assert tr.sent_text == "hello"
    assert tr.asr_transcript == ""
    assert tr.ai_response == ""
    assert tr.latency_ms == 0.0
    assert tr.tts_round_trip_wer is None
    assert tr.sent_audio_path is None
    assert tr.received_audio_path is None
    assert tr.error is None


def test_turn_result_with_values():
    """TurnResult stores all fields when provided."""
    tr = TurnResult(
        turn_num=3,
        sent_text="how are you",
        asr_transcript="how are you",
        ai_response="I'm fine",
        latency_ms=1234.5,
        tts_round_trip_wer=0.0,
        sent_audio_path="/tmp/sent.wav",
        received_audio_path="/tmp/recv.wav",
        error=None,
    )
    assert tr.turn_num == 3
    assert tr.latency_ms == 1234.5
    assert tr.tts_round_trip_wer == 0.0


def test_session_result_fields():
    """SessionResult exposes all expected fields with defaults."""
    sr = SessionResult(mode="loopback", run_id="test-abc123")
    assert sr.mode == "loopback"
    assert sr.run_id == "test-abc123"
    assert sr.turns == []
    assert sr.bridge_startup_ms == 0.0
    assert sr.cellular_rtt_ms is None
    assert sr.carrier_signal_dbm is None
    assert sr.total_duration_s == 0.0
    assert sr.infra_failures == 0
    assert sr.test_failures == 0


def test_session_result_accumulates_turns():
    """Turns can be appended and counted."""
    sr = SessionResult(mode="twilio-inbound", run_id="test-xyz")
    sr.turns.append(TurnResult(turn_num=0, sent_text="a"))
    sr.turns.append(TurnResult(turn_num=1, sent_text="b"))
    assert len(sr.turns) == 2
    assert sr.turns[1].sent_text == "b"


# ---------------------------------------------------------------------------
# _enrich_turns_from_gateway
# ---------------------------------------------------------------------------


def _mock_gateway_response(transcript: list[dict], status_code: int = 200):
    """Build a mock httpx response for the gateway /call/result endpoint."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = {"transcript": transcript}
    return resp


@pytest.mark.asyncio
async def test_enrich_turns_happy_path():
    """3-turn transcript enriches turn objects with ASR + AI response text."""
    turns = [
        TurnResult(turn_num=0, sent_text="hello"),
        TurnResult(turn_num=1, sent_text="how are you"),
        TurnResult(turn_num=2, sent_text="goodbye"),
    ]
    transcript = [
        {"role": "user", "text": "hello there"},
        {"role": "assistant", "text": "Hi! How can I help?"},
        {"role": "user", "text": "how are you doing"},
        {"role": "assistant", "text": "I'm great, thanks!"},
        {"role": "user", "text": "goodbye now"},
        {"role": "assistant", "text": "Bye!"},
    ]

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=_mock_gateway_response(transcript))

    with patch("src.benchmark.phone_runner._gateway_client") as mock_ctx:
        mock_ctx.return_value = mock_client
        await PhoneTestRunner._enrich_turns_from_gateway(turns)

    assert turns[0].asr_transcript == "hello there"
    assert turns[0].ai_response == "Hi! How can I help?"
    assert turns[1].asr_transcript == "how are you doing"
    assert turns[1].ai_response == "I'm great, thanks!"
    assert turns[2].asr_transcript == "goodbye now"
    assert turns[2].ai_response == "Bye!"


@pytest.mark.asyncio
async def test_enrich_turns_empty_transcript():
    """Empty transcript leaves turns unchanged."""
    turns = [TurnResult(turn_num=0, sent_text="hello")]

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=_mock_gateway_response([]))

    with patch("src.benchmark.phone_runner._gateway_client") as mock_ctx:
        mock_ctx.return_value = mock_client
        await PhoneTestRunner._enrich_turns_from_gateway(turns)

    assert turns[0].asr_transcript == ""
    assert turns[0].ai_response == ""


@pytest.mark.asyncio
async def test_enrich_turns_slice_only():
    """Only the passed slice gets enriched (repeat > 1 safety)."""
    all_turns = [TurnResult(turn_num=i, sent_text=f"t{i}") for i in range(6)]
    # Pass only the last 3 turns as the current repeat's slice
    current_slice = all_turns[3:]

    transcript = [
        {"role": "user", "text": "u3"},
        {"role": "assistant", "text": "a3"},
        {"role": "user", "text": "u4"},
        {"role": "assistant", "text": "a4"},
        {"role": "user", "text": "u5"},
        {"role": "assistant", "text": "a5"},
    ]

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=_mock_gateway_response(transcript))

    with patch("src.benchmark.phone_runner._gateway_client") as mock_ctx:
        mock_ctx.return_value = mock_client
        await PhoneTestRunner._enrich_turns_from_gateway(current_slice)

    # Slice turns got enriched
    assert current_slice[0].asr_transcript == "u3"
    assert current_slice[2].ai_response == "a5"
    # Earlier turns untouched
    assert all_turns[0].asr_transcript == ""
    assert all_turns[2].ai_response == ""


@pytest.mark.asyncio
async def test_enrich_turns_retry_on_500():
    """First attempt returns 500, second succeeds."""
    turns = [TurnResult(turn_num=0, sent_text="hi")]
    transcript = [
        {"role": "user", "text": "hi"},
        {"role": "assistant", "text": "hello"},
    ]

    call_count = 0

    async def _mock_get(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _mock_gateway_response([], status_code=500)
        return _mock_gateway_response(transcript)

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(side_effect=_mock_get)

    with (
        patch("src.benchmark.phone_runner._gateway_client") as mock_ctx,
        patch("src.benchmark.phone_runner.asyncio.sleep", new_callable=AsyncMock),
    ):
        mock_ctx.return_value = mock_client
        await PhoneTestRunner._enrich_turns_from_gateway(turns)

    assert call_count >= 2
    assert turns[0].asr_transcript == "hi"
    assert turns[0].ai_response == "hello"


# ---------------------------------------------------------------------------
# _build_transcript_pairs / _match_turns_to_pairs (extracted pairing helpers)
# Characterization tests: lock the exact pairing behavior of the previously
# inline logic in _enrich_turns_from_gateway.
# ---------------------------------------------------------------------------


def test_build_transcript_pairs_basic():
    """User followed by assistant forms a pair; both roles preserved."""
    transcript = [
        {"role": "user", "text": "hello there"},
        {"role": "assistant", "text": "Hi!"},
        {"role": "user", "text": "bye now"},
        {"role": "assistant", "text": "Bye!"},
    ]
    pairs = PhoneTestRunner._build_transcript_pairs(transcript)
    assert pairs == [("hello there", "Hi!"), ("bye now", "Bye!")]


def test_build_transcript_pairs_agent_role_counts_as_assistant():
    """An 'agent' role pairs with a pending user just like 'assistant'."""
    transcript = [
        {"role": "user", "text": "u1"},
        {"role": "agent", "text": "a1"},
    ]
    assert PhoneTestRunner._build_transcript_pairs(transcript) == [("u1", "a1")]


def test_build_transcript_pairs_skips_unpaired_leading_assistant():
    """A leading assistant greeting (no pending user) is skipped."""
    transcript = [
        {"role": "assistant", "text": "Welcome! (greeting)"},
        {"role": "user", "text": "u1"},
        {"role": "assistant", "text": "a1"},
    ]
    assert PhoneTestRunner._build_transcript_pairs(transcript) == [("u1", "a1")]


def test_build_transcript_pairs_consecutive_users_keep_last():
    """Two users in a row: only the most recent pending user is paired."""
    transcript = [
        {"role": "user", "text": "first"},
        {"role": "user", "text": "second"},
        {"role": "assistant", "text": "reply"},
    ]
    assert PhoneTestRunner._build_transcript_pairs(transcript) == [("second", "reply")]


def test_build_transcript_pairs_duplicate_assistant_dropped():
    """A second assistant with no new pending user is dropped."""
    transcript = [
        {"role": "user", "text": "u1"},
        {"role": "assistant", "text": "a1"},
        {"role": "assistant", "text": "a1-dup"},
    ]
    assert PhoneTestRunner._build_transcript_pairs(transcript) == [("u1", "a1")]


def test_match_turns_to_pairs_content_overlap():
    """Turns match by word overlap and consume pairs forward."""
    turns = [
        TurnResult(turn_num=0, sent_text="how are you"),
        TurnResult(turn_num=1, sent_text="goodbye"),
    ]
    pairs = [("how are you doing", "fine"), ("goodbye now", "bye")]
    PhoneTestRunner._match_turns_to_pairs(turns, pairs)
    assert turns[0].asr_transcript == "how are you doing"
    assert turns[0].ai_response == "fine"
    assert turns[1].asr_transcript == "goodbye now"
    assert turns[1].ai_response == "bye"


def test_match_turns_to_pairs_index_fallback_when_no_overlap():
    """No word overlap → fall back to the next available pair by index."""
    turns = [TurnResult(turn_num=0, sent_text="zzz nomatch")]
    pairs = [("totally different", "resp")]
    PhoneTestRunner._match_turns_to_pairs(turns, pairs)
    assert turns[0].asr_transcript == "totally different"
    assert turns[0].ai_response == "resp"


def test_match_turns_to_pairs_more_turns_than_pairs():
    """Extra turns with no remaining pairs are left unenriched."""
    turns = [
        TurnResult(turn_num=0, sent_text="hi"),
        TurnResult(turn_num=1, sent_text="extra"),
    ]
    pairs = [("hi there", "hello")]
    PhoneTestRunner._match_turns_to_pairs(turns, pairs)
    assert turns[0].asr_transcript == "hi there"
    assert turns[1].asr_transcript == ""
    assert turns[1].ai_response == ""


def test_match_turns_to_pairs_skips_consumed_earlier_pair():
    """A later turn that overlaps an already-consumed pair scans forward only."""
    turns = [
        TurnResult(turn_num=0, sent_text="hello"),
        TurnResult(turn_num=1, sent_text="hello"),  # same word, must not re-match pair 0
    ]
    pairs = [("hello world", "r0"), ("hello again", "r1")]
    PhoneTestRunner._match_turns_to_pairs(turns, pairs)
    assert turns[0].ai_response == "r0"
    assert turns[1].ai_response == "r1"


# ---------------------------------------------------------------------------
# _parse_ngrok_log_line (extracted ngrok URL parsing)
# ---------------------------------------------------------------------------


def test_parse_ngrok_log_line_json_url_field():
    from src.benchmark.twilio_bridge import TwilioBridge

    line = '{"url": "https://abc.ngrok-free.app"}'
    assert TwilioBridge._parse_ngrok_log_line(line) == "https://abc.ngrok-free.app"


def test_parse_ngrok_log_line_started_tunnel_msg():
    from src.benchmark.twilio_bridge import TwilioBridge

    line = '{"msg": "started tunnel", "url": "https://xy.ngrok-free.app"}'
    assert TwilioBridge._parse_ngrok_log_line(line) == "https://xy.ngrok-free.app"


def test_parse_ngrok_log_line_non_ngrok_url_ignored():
    from src.benchmark.twilio_bridge import TwilioBridge

    line = '{"url": "https://example.com"}'
    assert TwilioBridge._parse_ngrok_log_line(line) is None


def test_parse_ngrok_log_line_plaintext_fallback():
    from src.benchmark.twilio_bridge import TwilioBridge

    # Non-JSON line with a bare https ngrok word — trailing slash stripped.
    line = "started tunnel at https://plain.ngrok-free.app/"
    assert TwilioBridge._parse_ngrok_log_line(line) == "https://plain.ngrok-free.app"


def test_parse_ngrok_log_line_no_url():
    from src.benchmark.twilio_bridge import TwilioBridge

    assert TwilioBridge._parse_ngrok_log_line('{"msg": "starting"}') is None
    assert TwilioBridge._parse_ngrok_log_line("not json, no url") is None


# ---------------------------------------------------------------------------
# calibrate_rtt (TwilioBridge)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_calibrate_rtt_happy_path():
    """Mark echoed back within timeout returns RTT in ms."""
    from src.benchmark.twilio_bridge import CallSession, TwilioBridge

    config = _valid_twilio_config()
    bridge = TwilioBridge.__new__(TwilioBridge)
    bridge._config = config

    mock_ws = AsyncMock()
    session = CallSession(stream_sid="SM123", connected=True, _ws=mock_ws)
    bridge._session = session

    # Patch send_audio to be a no-op
    bridge.send_audio = AsyncMock()

    # Simulate the mark echo arriving 50ms after send
    async def _fake_wait_for(coro, timeout):
        """Simulate mark arriving by setting the event + timestamp."""
        bridge._mark_time = time.monotonic()
        bridge._mark_received.set()
        return await coro

    with patch("src.benchmark.twilio_bridge.asyncio.wait_for", side_effect=_fake_wait_for):
        rtt = await bridge.calibrate_rtt()

    assert rtt is not None
    assert rtt >= 0
    assert session.rtt_ms == rtt


@pytest.mark.asyncio
async def test_calibrate_rtt_timeout():
    """Mark not echoed within 5s returns None."""
    from src.benchmark.twilio_bridge import CallSession, TwilioBridge

    bridge = TwilioBridge.__new__(TwilioBridge)
    bridge._config = _valid_twilio_config()

    mock_ws = AsyncMock()
    session = CallSession(stream_sid="SM123", connected=True, _ws=mock_ws)
    bridge._session = session

    bridge.send_audio = AsyncMock()

    async def _fake_wait_for(coro, timeout):
        raise TimeoutError()

    with patch("src.benchmark.twilio_bridge.asyncio.wait_for", side_effect=_fake_wait_for):
        rtt = await bridge.calibrate_rtt()

    assert rtt is None


@pytest.mark.asyncio
async def test_calibrate_rtt_no_session():
    """No active session returns None immediately."""
    from src.benchmark.twilio_bridge import TwilioBridge

    bridge = TwilioBridge.__new__(TwilioBridge)
    bridge._config = _valid_twilio_config()
    bridge._session = None

    rtt = await bridge.calibrate_rtt()
    assert rtt is None


# ---------------------------------------------------------------------------
# send_audio_file (TwilioBridge)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_send_audio_file_loads_and_sends(tmp_path):
    """Loads a WAV file, resamples if needed, and calls send_audio."""
    from src.benchmark.twilio_bridge import TwilioBridge

    # Write a 48kHz mono WAV (should get resampled to 16kHz)
    rate = 48000
    n_samples = rate  # 1 second
    pcm = (np.sin(np.linspace(0, 2 * np.pi * 440, n_samples)) * 8000).astype(np.int16)
    wav_path = tmp_path / "test_48k.wav"
    _write_wav(wav_path, pcm, rate)

    bridge = TwilioBridge.__new__(TwilioBridge)
    bridge._config = _valid_twilio_config()
    bridge.send_audio = AsyncMock()

    await bridge.send_audio_file(str(wav_path))

    bridge.send_audio.assert_called_once()
    sent_pcm = bridge.send_audio.call_args[0][0]
    # Resampled from 48kHz to 16kHz: ~1/3 the original length
    expected_len = int(n_samples * (16000 / 48000))
    assert abs(len(sent_pcm) - expected_len) < 10


@pytest.mark.asyncio
async def test_send_audio_file_stereo_to_mono(tmp_path):
    """Stereo WAV is correctly converted to mono before sending."""
    from src.benchmark.twilio_bridge import TwilioBridge

    rate = 16000
    n_samples = 8000  # 0.5s per channel
    left = (np.ones(n_samples) * 1000).astype(np.int16)
    right = (np.ones(n_samples) * 3000).astype(np.int16)
    stereo = np.column_stack([left, right]).flatten()

    wav_path = tmp_path / "stereo.wav"
    with wave.open(str(wav_path), "w") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(stereo.tobytes())

    bridge = TwilioBridge.__new__(TwilioBridge)
    bridge._config = _valid_twilio_config()
    bridge.send_audio = AsyncMock()

    await bridge.send_audio_file(str(wav_path))

    bridge.send_audio.assert_called_once()
    sent_pcm = bridge.send_audio.call_args[0][0]
    # Mono: should be n_samples long (not 2*n_samples)
    assert len(sent_pcm) == n_samples


# ---------------------------------------------------------------------------
# analyze_turn_audio
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_analyze_turn_audio_silence(tmp_path):
    """Silence (RMS < 50) returns pass=False with 'AI did not respond'."""
    wav_path = tmp_path / "silence.wav"
    _write_wav(wav_path, np.zeros(16000, dtype=np.int16), 16000)

    turn = TurnResult(turn_num=0, sent_text="hello", received_audio_path=str(wav_path))
    scenario_turn = {"expect_response": ["hi"]}

    result = await PhoneTestRunner.analyze_turn_audio(turn, scenario_turn)

    assert result["pass"] is False
    assert "AI did not respond" in result["error"]


@pytest.mark.asyncio
async def test_analyze_turn_audio_keywords_matched(tmp_path):
    """Keywords matched from both Twilio ASR and gateway AI response."""
    # Write a loud WAV so RMS check passes
    loud_pcm = (np.ones(16000) * 5000).astype(np.int16)
    wav_path = tmp_path / "response.wav"
    _write_wav(wav_path, loud_pcm, 16000)

    turn = TurnResult(
        turn_num=0,
        sent_text="hello",
        received_audio_path=str(wav_path),
        ai_response="I'm doing great, thanks for asking!",
    )
    scenario_turn = {"expect_response": ["great", "thanks"]}

    # Mock httpx ASR call
    mock_asr_resp = MagicMock()
    mock_asr_resp.status_code = 200
    mock_asr_resp.json.return_value = {"transcript": "i'm doing great thanks for asking"}

    mock_http = AsyncMock()
    mock_http.__aenter__ = AsyncMock(return_value=mock_http)
    mock_http.__aexit__ = AsyncMock(return_value=False)
    mock_http.post = AsyncMock(return_value=mock_asr_resp)

    with patch("httpx.AsyncClient", return_value=mock_http):
        result = await PhoneTestRunner.analyze_turn_audio(turn, scenario_turn)

    assert result["pass"] is True
    assert "great" in result["keyword_matches"]
    assert "thanks" in result["keyword_matches"]
    assert result["keyword_misses"] == []


@pytest.mark.asyncio
async def test_analyze_turn_audio_partial_keyword_match(tmp_path):
    """At least one keyword match = pass, even if others miss."""
    loud_pcm = (np.ones(16000) * 5000).astype(np.int16)
    wav_path = tmp_path / "response.wav"
    _write_wav(wav_path, loud_pcm, 16000)

    turn = TurnResult(
        turn_num=0,
        sent_text="hello",
        received_audio_path=str(wav_path),
        ai_response="Hello there!",
    )
    scenario_turn = {"expect_response": ["hello", "nonexistent_keyword"]}

    mock_asr_resp = MagicMock()
    mock_asr_resp.status_code = 200
    mock_asr_resp.json.return_value = {"transcript": "hello there"}

    mock_http = AsyncMock()
    mock_http.__aenter__ = AsyncMock(return_value=mock_http)
    mock_http.__aexit__ = AsyncMock(return_value=False)
    mock_http.post = AsyncMock(return_value=mock_asr_resp)

    with patch("httpx.AsyncClient", return_value=mock_http):
        result = await PhoneTestRunner.analyze_turn_audio(turn, scenario_turn)

    assert result["pass"] is True
    assert "hello" in result["keyword_matches"]
    assert "nonexistent_keyword" in result["keyword_misses"]


@pytest.mark.asyncio
async def test_analyze_turn_audio_no_audio_file():
    """No received_audio_path returns error."""
    turn = TurnResult(turn_num=0, sent_text="hello", received_audio_path=None)
    scenario_turn = {"expect_response": ["hi"]}

    result = await PhoneTestRunner.analyze_turn_audio(turn, scenario_turn)

    assert result["pass"] is False
    assert result["error"] == "No captured audio"


# ---------------------------------------------------------------------------
# _run_turns
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_turns_returns_next_turn_number():
    """_run_turns returns the next turn number after all turns."""
    runner = _make_runner(twilio_config=_valid_twilio_config())
    result = SessionResult(mode="twilio-outbound", run_id="test-run")

    turns = [
        {"audio": "a.wav", "text": "a", "max_latency_ms": 5000},
        {"audio": "b.wav", "text": "b", "max_latency_ms": 5000},
        {"audio": "c.wav", "text": "c", "max_latency_ms": 5000},
    ]

    mock_turn_result = TurnResult(turn_num=0, sent_text="mock")
    runner._run_twilio_turn = AsyncMock(return_value=mock_turn_result)

    with patch("src.benchmark.phone_runner.asyncio.sleep", new_callable=AsyncMock):
        next_num = await runner._run_turns(
            bridge=MagicMock(),
            turns=turns,
            rtt=100.0,
            result=result,
        )

    assert next_num == 3


@pytest.mark.asyncio
async def test_run_turns_appends_correct_count():
    """_run_turns appends one TurnResult per turn definition."""
    runner = _make_runner(twilio_config=_valid_twilio_config())
    result = SessionResult(mode="twilio-outbound", run_id="test-run")

    turns = [
        {"audio": "a.wav", "text": "a"},
        {"audio": "b.wav", "text": "b"},
    ]

    runner._run_twilio_turn = AsyncMock(
        side_effect=[
            TurnResult(turn_num=0, sent_text="a"),
            TurnResult(turn_num=1, sent_text="b"),
        ]
    )

    with patch("src.benchmark.phone_runner.asyncio.sleep", new_callable=AsyncMock):
        await runner._run_turns(
            bridge=MagicMock(),
            turns=turns,
            rtt=None,
            result=result,
        )

    assert len(result.turns) == 2
    assert result.turns[0].sent_text == "a"
    assert result.turns[1].sent_text == "b"


@pytest.mark.asyncio
async def test_run_turns_starts_from_offset():
    """_run_turns passes correct turn_num when start_turn_num > 0."""
    runner = _make_runner(twilio_config=_valid_twilio_config())
    result = SessionResult(mode="twilio-operator", run_id="test-op")

    turns = [{"audio": "x.wav", "text": "x"}]
    runner._run_twilio_turn = AsyncMock(return_value=TurnResult(turn_num=5, sent_text="x"))

    with patch("src.benchmark.phone_runner.asyncio.sleep", new_callable=AsyncMock):
        next_num = await runner._run_turns(
            bridge=MagicMock(),
            turns=turns,
            rtt=None,
            result=result,
            start_turn_num=5,
        )

    assert next_num == 6
    # Verify _run_twilio_turn was called with turn_num=5
    call_args = runner._run_twilio_turn.call_args
    assert call_args[0][1] == 5  # second positional arg is turn_num
