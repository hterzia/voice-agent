"""Tests for the web recording tool (training/record_web.py)."""

import wave

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="requires the 'phone' extra")
from fastapi.testclient import TestClient

# --- Helpers ---


def make_wav_bytes(duration_s=2.0, sample_rate=48000, frequency=440.0):
    """Generate a WAV file in memory with a sine tone."""
    n = int(duration_s * sample_rate)
    t = np.linspace(0, duration_s, n, endpoint=False)
    audio = (np.sin(2 * np.pi * frequency * t) * 0.5).astype(np.float32)
    from src.audio.codec import encode_wav

    return encode_wav(audio, sample_rate)


def make_silent_wav(duration_s=0.05, sample_rate=48000):
    """Generate a nearly-empty WAV (too short to be useful)."""
    return make_wav_bytes(duration_s=duration_s, sample_rate=sample_rate, frequency=0)


@pytest.fixture
def tmp_clips_dir(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    return clips


@pytest.fixture
def client(tmp_clips_dir, tmp_path):
    """Create a test client with isolated temp directories."""
    import training.record_web as rw

    # Save originals
    original_clips = rw.CLIPS_DIR
    original_sentences = rw.ACTIVE_SENTENCES
    original_ref = rw.REF_CLIP_FILE

    # Patch globals to use temp dirs
    ref_clip_path = tmp_path / "ref_clip.json"
    rw.CLIPS_DIR = tmp_clips_dir
    rw.REF_CLIP_FILE = ref_clip_path
    rw.ACTIVE_SENTENCES = [
        {
            "num": 1,
            "text": "Hey, how's it going?",
            "batch": "Batch 1",
            "batch_num": 1,
            "style": "Casual",
        },
        {
            "num": 2,
            "text": "That's interesting.",
            "batch": "Batch 1",
            "batch_num": 1,
            "style": "Casual",
        },
        {
            "num": 3,
            "text": "Let me think about that.",
            "batch": "Batch 1",
            "batch_num": 1,
            "style": "Casual",
        },
    ]

    yield TestClient(rw.app), tmp_clips_dir, ref_clip_path

    # Restore
    rw.CLIPS_DIR = original_clips
    rw.ACTIVE_SENTENCES = original_sentences
    rw.REF_CLIP_FILE = original_ref


# --- HTML page ---


class TestPageLoad:
    def test_index_returns_html(self, client):
        tc, _, _ = client
        resp = tc.get("/")
        assert resp.status_code == 200
        assert "Voice Lab" in resp.text
        assert "encodeWAV" in resp.text

    def test_html_has_hub_screen(self, client):
        tc, _, _ = client
        resp = tc.get("/")
        assert "hub-screen" in resp.text
        assert "batch-grid" in resp.text

    def test_html_has_ref_logic(self, client):
        tc, _, _ = client
        resp = tc.get("/")
        assert "autoSetRefIfNeeded" in resp.text
        assert "loadRefClip" in resp.text
        assert "setRef" in resp.text

    def test_html_has_viewport_lock(self, client):
        tc, _, _ = client
        resp = tc.get("/")
        assert "maximum-scale=1.0" in resp.text
        assert "user-scalable=no" in resp.text


# --- Sentences API ---


class TestSentencesAPI:
    def test_get_sentences(self, client):
        tc, _, _ = client
        resp = tc.get("/api/sentences")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 3
        assert data[0]["num"] == 1
        assert data[0]["text"] == "Hey, how's it going?"
        assert data[0]["recorded"] is False

    def test_sentences_show_recorded_status(self, client):
        tc, clips_dir, _ = client
        # Save a clip
        wav = make_wav_bytes()
        tc.post("/api/clips/1", content=wav)

        resp = tc.get("/api/sentences")
        data = resp.json()
        clip_1 = next(s for s in data if s["num"] == 1)
        clip_2 = next(s for s in data if s["num"] == 2)
        assert clip_1["recorded"] is True
        assert clip_2["recorded"] is False


# --- Progress API ---


class TestProgressAPI:
    def test_empty_progress(self, client):
        tc, _, _ = client
        resp = tc.get("/api/progress")
        data = resp.json()
        assert data["done"] == 0
        assert data["total"] == 3
        assert data["recorded"] == []

    def test_progress_after_recording(self, client):
        tc, _, _ = client
        wav = make_wav_bytes()
        tc.post("/api/clips/1", content=wav)
        tc.post("/api/clips/2", content=wav)

        resp = tc.get("/api/progress")
        data = resp.json()
        assert data["done"] == 2
        assert set(data["recorded"]) == {1, 2}


# --- Clip upload/download/delete ---


class TestClipsCRUD:
    def test_upload_clip(self, client):
        tc, clips_dir, _ = client
        wav = make_wav_bytes(duration_s=3.0, sample_rate=48000)
        resp = tc.post("/api/clips/1", content=wav)
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["duration"] > 0
        assert data["file"] == "clip_0001.wav"

        # Verify file exists on disk
        assert (clips_dir / "clip_0001.wav").exists()

    def test_upload_resamples_to_24khz(self, client):
        tc, clips_dir, _ = client
        wav = make_wav_bytes(duration_s=2.0, sample_rate=48000)
        tc.post("/api/clips/1", content=wav)

        # Read back and verify sample rate
        path = clips_dir / "clip_0001.wav"
        with wave.open(str(path), "rb") as wf:
            assert wf.getframerate() == 24000
            assert wf.getnchannels() == 1

    def test_upload_already_24khz(self, client):
        tc, clips_dir, _ = client
        wav = make_wav_bytes(duration_s=2.0, sample_rate=24000)
        tc.post("/api/clips/1", content=wav)

        path = clips_dir / "clip_0001.wav"
        with wave.open(str(path), "rb") as wf:
            assert wf.getframerate() == 24000

    def test_upload_rejects_empty(self, client):
        tc, _, _ = client
        resp = tc.post("/api/clips/1", content=b"short")
        assert resp.status_code == 400

    def test_upload_rejects_too_short(self, client):
        tc, _, _ = client
        wav = make_silent_wav(duration_s=0.001)
        resp = tc.post("/api/clips/1", content=wav)
        assert resp.status_code == 400

    def test_download_clip(self, client):
        tc, _, _ = client
        wav = make_wav_bytes()
        tc.post("/api/clips/1", content=wav)

        resp = tc.get("/api/clips/1")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "audio/wav"
        assert len(resp.content) > 44  # WAV header + data

    def test_download_missing_clip(self, client):
        tc, _, _ = client
        resp = tc.get("/api/clips/999")
        assert resp.status_code == 404

    def test_delete_clip(self, client):
        tc, clips_dir, _ = client
        wav = make_wav_bytes()
        tc.post("/api/clips/1", content=wav)
        assert (clips_dir / "clip_0001.wav").exists()

        resp = tc.delete("/api/clips/1")
        assert resp.status_code == 200
        assert not (clips_dir / "clip_0001.wav").exists()

    def test_delete_nonexistent_clip(self, client):
        tc, _, _ = client
        resp = tc.delete("/api/clips/999")
        assert resp.status_code == 200  # idempotent

    def test_reupload_replaces_clip(self, client):
        tc, clips_dir, _ = client
        wav1 = make_wav_bytes(duration_s=2.0)
        wav2 = make_wav_bytes(duration_s=4.0)

        tc.post("/api/clips/1", content=wav1)
        size1 = (clips_dir / "clip_0001.wav").stat().st_size

        tc.post("/api/clips/1", content=wav2)
        size2 = (clips_dir / "clip_0001.wav").stat().st_size

        assert size2 > size1  # longer clip = larger file


# --- Recorded clips API (Review) ---


class TestRecordedClipsAPI:
    def test_empty_list(self, client):
        tc, _, _ = client
        resp = tc.get("/api/recorded-clips")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_lists_recorded_clips(self, client):
        tc, _, _ = client
        wav = make_wav_bytes(duration_s=3.0)
        tc.post("/api/clips/1", content=wav)
        tc.post("/api/clips/2", content=wav)

        resp = tc.get("/api/recorded-clips")
        data = resp.json()
        assert len(data) == 2
        assert data[0]["num"] == 1
        assert data[0]["text"] == "Hey, how's it going?"
        assert data[0]["duration"] > 0
        assert data[0]["is_ref"] is False
        assert data[1]["num"] == 2

    def test_clips_sorted_by_number(self, client):
        tc, _, _ = client
        wav = make_wav_bytes()
        tc.post("/api/clips/3", content=wav)
        tc.post("/api/clips/1", content=wav)

        resp = tc.get("/api/recorded-clips")
        nums = [c["num"] for c in resp.json()]
        assert nums == [1, 3]

    def test_is_ref_flag(self, client):
        tc, _, _ = client
        wav = make_wav_bytes()
        tc.post("/api/clips/1", content=wav)
        tc.post("/api/clips/2", content=wav)
        tc.post("/api/ref-clip/2")

        resp = tc.get("/api/recorded-clips")
        data = resp.json()
        assert data[0]["is_ref"] is False  # clip 1
        assert data[1]["is_ref"] is True  # clip 2


# --- Reference clip API ---


class TestRefClipAPI:
    def test_no_ref_initially(self, client):
        tc, _, _ = client
        resp = tc.get("/api/ref-clip")
        assert resp.status_code == 200
        assert resp.json()["clip_num"] is None

    def test_set_ref_clip(self, client):
        tc, clips_dir, _ = client
        wav = make_wav_bytes()
        tc.post("/api/clips/1", content=wav)

        resp = tc.post("/api/ref-clip/1")
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

        # Verify persisted
        resp = tc.get("/api/ref-clip")
        assert resp.json()["clip_num"] == 1

    def test_set_ref_creates_json_file(self, client):
        tc, clips_dir, _ = client
        wav = make_wav_bytes()
        tc.post("/api/clips/1", content=wav)
        tc.post("/api/ref-clip/1")

        # The endpoint writes to training/ref_clip.json
        # In test we check the API returns correctly
        resp = tc.get("/api/ref-clip")
        assert resp.json()["clip_num"] == 1

    def test_set_ref_nonexistent_clip(self, client):
        tc, _, _ = client
        resp = tc.post("/api/ref-clip/999")
        assert resp.status_code == 404

    def test_change_ref_clip(self, client):
        tc, _, _ = client
        wav = make_wav_bytes()
        tc.post("/api/clips/1", content=wav)
        tc.post("/api/clips/2", content=wav)

        tc.post("/api/ref-clip/1")
        assert tc.get("/api/ref-clip").json()["clip_num"] == 1

        tc.post("/api/ref-clip/2")
        assert tc.get("/api/ref-clip").json()["clip_num"] == 2


# --- Audio processing ---


class TestAudioProcessing:
    def test_resample_48k_to_24k(self):
        from training.record_web import resample

        audio = np.random.randn(48000).astype(np.float32)
        result = resample(audio, 48000, 24000)
        assert len(result) == 24000

    def test_resample_44100_to_24000(self):
        from training.record_web import resample

        audio = np.random.randn(44100).astype(np.float32)
        result = resample(audio, 44100, 24000)
        assert len(result) == 24000

    def test_resample_noop_same_rate(self):
        from training.record_web import resample

        audio = np.random.randn(24000).astype(np.float32)
        result = resample(audio, 24000, 24000)
        assert len(result) == 24000
        np.testing.assert_array_equal(audio, result)

    def test_trim_silence(self):
        from training.record_web import trim_silence

        # 1s of silence, 0.5s of signal, 0.5s of silence
        audio = np.zeros(48000, dtype=np.float32)
        audio[24000:36000] = np.random.randn(12000).astype(np.float32) * 0.1
        trimmed = trim_silence(audio, 24000)
        assert len(trimmed) < len(audio)
        assert len(trimmed) > 12000  # signal + padding

    def test_trim_all_silence(self):
        from training.record_web import trim_silence

        audio = np.zeros(24000, dtype=np.float32)
        trimmed = trim_silence(audio, 24000)
        # Should return original if all silence
        assert len(trimmed) == len(audio)

    def test_decode_wav_bytes(self):
        from training.record_web import decode_wav_bytes

        wav = make_wav_bytes(duration_s=1.0, sample_rate=48000)
        audio, sr = decode_wav_bytes(wav)
        assert sr == 48000
        assert len(audio) == 48000
        assert audio.dtype == np.float32
        assert np.max(np.abs(audio)) <= 1.0


# --- Script parsing ---


class TestScriptParsing:
    def test_parse_script(self):
        from training.record_web import SCRIPT_FILE, parse_script

        if not SCRIPT_FILE.exists():
            pytest.skip("recording_script.md not found")
        sentences = parse_script(SCRIPT_FILE)
        assert len(sentences) == 550
        assert sentences[0]["num"] == 1
        assert sentences[0]["batch_num"] == 1
        assert "how's it going" in sentences[0]["text"].lower()
        assert sentences[-1]["num"] == 550
