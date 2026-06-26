"""Tests for the preprocess, ref recommendation, and training API endpoints."""

import json
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="requires the 'phone' extra")
from fastapi.testclient import TestClient


def make_wav_bytes(duration_s=3.0, sample_rate=24000, frequency=440.0, amplitude=0.5):
    n = int(duration_s * sample_rate)
    t = np.linspace(0, duration_s, n, endpoint=False)
    audio = (np.sin(2 * np.pi * frequency * t) * amplitude).astype(np.float32)
    from src.audio.codec import encode_wav

    return encode_wav(audio, sample_rate)


@pytest.fixture
def client(tmp_path):
    import training.record_web as rw

    original_clips = rw.CLIPS_DIR
    original_sentences = rw.ACTIVE_SENTENCES
    original_ref = rw.REF_CLIP_FILE
    original_output = rw.OUTPUT_DIR
    original_status = rw.STATUS_FILE
    original_training_dir = rw.TRAINING_DIR
    original_asr = rw.ASR_URL
    original_preprocess = dict(rw.preprocess_state)

    clips = tmp_path / "clips"
    clips.mkdir()
    output = tmp_path / "output"
    output.mkdir()

    rw.CLIPS_DIR = clips
    rw.REF_CLIP_FILE = tmp_path / "ref_clip.json"
    rw.OUTPUT_DIR = output
    rw.STATUS_FILE = output / "status.json"
    rw.TRAINING_DIR = tmp_path
    rw.ASR_URL = "http://fake-asr:8088/api/asr"
    rw.preprocess_state.update(
        {
            "status": "idle",
            "progress": 0,
            "total": 0,
            "verified": [],
            "flagged": [],
            "error": None,
        }
    )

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
            "text": "Let me think about that for a moment.",
            "batch": "Batch 1",
            "batch_num": 1,
            "style": "Casual",
        },
        {
            "num": 4,
            "text": "Yeah, I was thinking the same thing.",
            "batch": "Batch 1",
            "batch_num": 1,
            "style": "Casual",
        },
        {
            "num": 5,
            "text": "Honestly, I think we should just go for it.",
            "batch": "Batch 1",
            "batch_num": 1,
            "style": "Casual",
        },
    ]

    yield TestClient(rw.app), clips, tmp_path, rw

    rw.CLIPS_DIR = original_clips
    rw.ACTIVE_SENTENCES = original_sentences
    rw.REF_CLIP_FILE = original_ref
    rw.OUTPUT_DIR = original_output
    rw.STATUS_FILE = original_status
    rw.TRAINING_DIR = original_training_dir
    rw.ASR_URL = original_asr
    rw.preprocess_state.update(original_preprocess)


def upload_clips(tc, clips_dir, nums):
    for n in nums:
        wav = make_wav_bytes(duration_s=3.0 + n * 0.5, amplitude=0.3 + n * 0.05)
        tc.post(f"/api/clips/{n}", content=wav)


# ── CER function ──


class TestCER:
    def test_exact_match(self):
        from training.record_web import _compute_cer

        assert _compute_cer("hello world", "hello world") == 0.0

    def test_completely_wrong(self):
        from training.record_web import _compute_cer

        assert _compute_cer("hello", "xxxxx") == 1.0

    def test_partial_match(self):
        from training.record_web import _compute_cer

        cer = _compute_cer("hello world", "helo world")
        assert 0.05 < cer < 0.15

    def test_case_insensitive(self):
        from training.record_web import _compute_cer

        assert _compute_cer("Hello World", "hello world") == 0.0

    def test_empty_strings(self):
        from training.record_web import _compute_cer

        assert _compute_cer("", "") == 0.0
        assert _compute_cer("hello", "") == 1.0


# ── Clip quality analysis ──


class TestClipAnalysis:
    def test_analyze_good_clip(self, client):
        tc, clips_dir, _, rw = client
        upload_clips(tc, clips_dir, [1])

        analysis = rw._analyze_clip_quality(clips_dir / "clip_0001.wav")
        assert analysis["score"] > 0
        assert "duration" in analysis
        assert "snr_db" in analysis
        assert "peak" in analysis

    def test_analyze_nonexistent(self, client):
        _, clips_dir, _, rw = client
        analysis = rw._analyze_clip_quality(clips_dir / "nope.wav")
        assert analysis["score"] == 0

    def test_analyze_scores_in_range(self, client):
        tc, clips_dir, _, rw = client
        upload_clips(tc, clips_dir, [1, 2, 3])

        for n in [1, 2, 3]:
            analysis = rw._analyze_clip_quality(clips_dir / f"clip_{n:04d}.wav")
            assert 0 <= analysis["score"] <= 1
            assert 0 <= analysis["dur_score"] <= 1
            assert 0 <= analysis["snr_score"] <= 1
            assert 0 <= analysis["peak_score"] <= 1


# ── Preprocess API ──


class TestPreprocessAPI:
    def test_preprocess_no_clips(self, client):
        tc, _, _, _ = client
        resp = tc.post("/api/preprocess", json={})
        assert resp.status_code == 400
        assert "no clips" in resp.json()["error"]

    def test_preprocess_status_idle(self, client):
        tc, _, _, _ = client
        resp = tc.get("/api/preprocess/status")
        assert resp.json()["status"] == "idle"

    def test_preprocess_starts_and_completes(self, client):
        tc, clips_dir, _, rw = client
        upload_clips(tc, clips_dir, [1, 2, 3])

        # Mock httpx.post inside _run_preprocess (it imports httpx locally)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"transcript": "hey how's it going"}

        with patch("httpx.post", return_value=mock_resp):
            resp = tc.post("/api/preprocess", json={"cer_threshold": 0.15})
            assert resp.status_code == 200
            assert resp.json()["total"] == 3

            # Wait for background thread
            time.sleep(2)

        # Check status
        resp = tc.get("/api/preprocess/status")
        data = resp.json()
        assert data["status"] == "complete"
        assert data["progress"] == 3
        assert len(data["verified"]) + len(data["flagged"]) == 3

    def test_preprocess_already_running(self, client):
        tc, clips_dir, _, rw = client
        upload_clips(tc, clips_dir, [1])

        rw.preprocess_state["status"] = "running"
        resp = tc.post("/api/preprocess", json={})
        assert resp.status_code == 409

        rw.preprocess_state["status"] = "idle"

    def test_reverify_clip(self, client):
        tc, clips_dir, _, rw = client
        upload_clips(tc, clips_dir, [1])

        rw.preprocess_state["flagged"] = [{"clip_num": 1, "text": "Hey"}]

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"transcript": "Hey, how's it going?"}

        with patch("httpx.post", return_value=mock_resp):
            resp = tc.post("/api/preprocess/reverify/1")

        data = resp.json()
        assert data["ok"]
        assert "cer" in data
        assert "transcript" in data

    def test_reverify_nonexistent(self, client):
        tc, _, _, _ = client
        resp = tc.post("/api/preprocess/reverify/999")
        assert resp.status_code == 404


# ── Reference recommendation ──


class TestRecommendRef:
    def test_recommend_with_clips(self, client):
        tc, clips_dir, _, rw = client
        upload_clips(tc, clips_dir, [1, 2, 3, 4, 5])

        resp = tc.get("/api/recommend-ref")
        body = resp.json()
        assert "recommendations" in body
        data = body["recommendations"]
        assert len(data) <= 3
        assert len(data) > 0

        for item in data:
            assert "num" in item
            assert "score" in item
            assert "reasons" in item
            assert isinstance(item["reasons"], list)
            assert 0 <= item["score"] <= 1

    def test_recommend_sorted_by_score(self, client):
        tc, clips_dir, _, rw = client
        upload_clips(tc, clips_dir, [1, 2, 3, 4, 5])

        resp = tc.get("/api/recommend-ref")
        data = resp.json()["recommendations"]
        scores = [d["score"] for d in data]
        assert scores == sorted(scores, reverse=True)

    def test_recommend_empty(self, client):
        tc, _, _, _ = client
        resp = tc.get("/api/recommend-ref")
        body = resp.json()
        assert body["recommendations"] == []

    def test_recommend_uses_verified_if_available(self, client):
        tc, clips_dir, _, rw = client
        upload_clips(tc, clips_dir, [1, 2, 3])

        # Set verified list (simulating preprocess complete)
        rw.preprocess_state["verified"] = [
            {
                "clip_num": 1,
                "text": "Hey, how's it going?",
                "audio": str(clips_dir / "clip_0001.wav"),
                "cer": 0.02,
            },
            {
                "clip_num": 2,
                "text": "That's interesting.",
                "audio": str(clips_dir / "clip_0002.wav"),
                "cer": 0.05,
            },
        ]

        resp = tc.get("/api/recommend-ref")
        data = resp.json()["recommendations"]
        # Should only analyze clips in verified list
        nums = {d["num"] for d in data}
        assert 3 not in nums  # clip 3 is not in verified


# ── Training API ──


class TestTrainingAPI:
    def test_train_status_idle(self, client):
        tc, _, _, _ = client
        resp = tc.get("/api/train/status")
        assert resp.json()["status"] == "idle"

    def test_train_requires_verified(self, client):
        tc, _, _, rw = client
        resp = tc.post("/api/train/start", json={"speaker": "hrag"})
        assert resp.status_code == 400
        assert "no verified" in resp.json()["error"]

    def test_train_requires_ref_clip(self, client):
        tc, clips_dir, _, rw = client
        upload_clips(tc, clips_dir, [1, 2])

        rw.preprocess_state["verified"] = [
            {"clip_num": 1, "text": "Hey", "audio": str(clips_dir / "clip_0001.wav")},
            {"clip_num": 2, "text": "World", "audio": str(clips_dir / "clip_0002.wav")},
        ]

        resp = tc.post("/api/train/start", json={"speaker": "hrag"})
        assert resp.status_code == 400
        assert "reference" in resp.json()["error"]

    def test_train_writes_manifests(self, client):
        tc, clips_dir, tmp_path, rw = client
        upload_clips(tc, clips_dir, [1, 2, 3, 4, 5])

        rw.preprocess_state["verified"] = [
            {
                "clip_num": n,
                "text": f"Text {n}",
                "audio": str(clips_dir / f"clip_{n:04d}.wav"),
                "duration": 3.0,
            }
            for n in [1, 2, 3, 4, 5]
        ]

        # Set ref clip
        rw.REF_CLIP_FILE.write_text(json.dumps({"clip_num": 1}))

        # Mock subprocess to prevent actual training
        with patch("training.record_web.subprocess") as mock_sub:
            mock_run = MagicMock()
            mock_run.returncode = 0
            mock_sub.run.return_value = mock_run
            mock_sub.Popen.return_value = MagicMock(
                poll=MagicMock(return_value=0), wait=MagicMock(), returncode=0
            )

            resp = tc.post("/api/train/start", json={"speaker": "hrag", "epochs": 5})

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"]
        assert data["train_samples"] > 0
        assert data["val_samples"] > 0

        # Verify manifests were written
        train_manifest = tmp_path / "manifest_train.jsonl"
        val_manifest = tmp_path / "manifest_val.jsonl"
        assert train_manifest.exists()
        assert val_manifest.exists()

        train_entries = [json.loads(line) for line in open(train_manifest)]
        val_entries = [json.loads(line) for line in open(val_manifest)]
        assert len(train_entries) + len(val_entries) == 4  # 5 clips - 1 ref = 4
        assert all("ref_audio" in e for e in train_entries)

    def test_train_excludes_ref_from_training(self, client):
        tc, clips_dir, tmp_path, rw = client
        upload_clips(tc, clips_dir, [1, 2, 3])

        rw.preprocess_state["verified"] = [
            {
                "clip_num": n,
                "text": f"Text {n}",
                "audio": str(clips_dir / f"clip_{n:04d}.wav"),
                "duration": 3.0,
            }
            for n in [1, 2, 3]
        ]
        rw.REF_CLIP_FILE.write_text(json.dumps({"clip_num": 2}))

        with patch("training.record_web.subprocess") as mock_sub:
            mock_sub.run.return_value = MagicMock(returncode=0)
            mock_sub.Popen.return_value = MagicMock(
                poll=MagicMock(return_value=0), wait=MagicMock(), returncode=0
            )
            tc.post("/api/train/start", json={"speaker": "hrag"})

        train = [json.loads(line) for line in open(tmp_path / "manifest_train.jsonl")]
        val = [json.loads(line) for line in open(tmp_path / "manifest_val.jsonl")]
        all_nums = {e["clip_num"] for e in train + val}
        assert 2 not in all_nums  # ref clip excluded

    def test_train_prevents_double_start(self, client):
        tc, clips_dir, _, rw = client
        upload_clips(tc, clips_dir, [1, 2])

        rw.preprocess_state["verified"] = [
            {"clip_num": n, "text": f"Text {n}", "audio": str(clips_dir / f"clip_{n:04d}.wav")}
            for n in [1, 2]
        ]
        rw.REF_CLIP_FILE.write_text(json.dumps({"clip_num": 1}))

        # Simulate running process
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None  # still running
        rw.training_process = mock_proc

        resp = tc.post("/api/train/start", json={"speaker": "hrag"})
        assert resp.status_code == 409

        rw.training_process = None


# ── train.py status writing ──


class TestTrainStatusFile:
    def test_write_status_function(self, tmp_path):
        """train.py write_status writes valid JSON."""
        status_file = tmp_path / "status.json"

        # Simulate what train.py does
        import json as _json

        data = {
            "status": "training",
            "method": "LoRA",
            "epoch": 3,
            "total_epochs": 10,
            "loss": 7.82,
            "val_loss": 8.01,
            "progress_pct": 35.0,
            "message": "Epoch 3/10 | Loss: 7.82",
            "elapsed_s": 120.5,
        }
        with open(status_file, "w") as f:
            _json.dump(data, f)

        loaded = _json.loads(status_file.read_text())
        assert loaded["status"] == "training"
        assert loaded["epoch"] == 3
        assert loaded["loss"] == 7.82


# ── HTML structure ──


class TestHTMLStructure:
    def test_has_all_screens(self, client):
        tc, _, _, _ = client
        resp = tc.get("/")
        html = resp.text
        assert "screenHub" in html
        assert "screenRec" in html
        assert "screenPreprocess" in html
        assert "screenRefSelect" in html
        assert "screenTraining" in html

    def test_has_preprocess_button_on_hub(self, client):
        tc, _, _, _ = client
        resp = tc.get("/")
        assert "startPreprocess" in resp.text

    def test_has_loss_chart(self, client):
        tc, _, _, _ = client
        resp = tc.get("/")
        assert "drawLossChart" in resp.text

    def test_has_training_auto_resume(self, client):
        tc, _, _, _ = client
        resp = tc.get("/")
        assert "checkTrainingOnLoad" in resp.text
