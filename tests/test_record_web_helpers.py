"""Focused unit tests for the pure helpers extracted from record_web.py.

These cover the text/CER and voice-analysis helpers that previously lacked
direct coverage. They are fast and dependency-light (numpy + the `wave` stdlib;
no FastAPI, no GPU, no servers).
"""

import json
import wave

import numpy as np
import pytest

# Import via the public path the rest of the codebase uses. The `training`
# package shim maps `training.record_web` → `training.tts.record_web`, which
# re-exports these from the extracted modules.
from training.record_web import (
    _analyze_clip_quality,
    _compute_cer,
    _compute_waveform,
    _int_to_words,
    _normalize_for_cer,
    build_training_manifests,
    score_reference_text,
    select_training_gpu,
)

# --- _int_to_words ---


class TestIntToWords:
    def test_zero(self):
        assert _int_to_words(0) == "zero"

    def test_single_digit(self):
        assert _int_to_words(7) == "seven"

    def test_teen(self):
        assert _int_to_words(13) == "thirteen"

    def test_tens_with_ones(self):
        assert _int_to_words(42) == "forty two"

    def test_round_tens(self):
        assert _int_to_words(90) == "ninety"

    def test_hundreds(self):
        assert _int_to_words(305) == "three hundred five"

    def test_thousands(self):
        assert _int_to_words(1234) == "one thousand two hundred thirty four"

    def test_negative(self):
        assert _int_to_words(-5) == "minus five"


# --- _normalize_for_cer ---


class TestNormalizeForCer:
    def test_lowercases_and_strips_punctuation(self):
        assert _normalize_for_cer("Hello, World!") == "hello world"

    def test_collapses_whitespace(self):
        assert _normalize_for_cer("a   b\t c") == "a b c"

    def test_digits_become_words(self):
        assert _normalize_for_cer("I have 3 cats") == "i have three cats"

    def test_digit_form_matches_word_form(self):
        # The whole point: "5" and "five" normalize to the same string.
        assert _normalize_for_cer("5 dollars") == _normalize_for_cer("five dollars")

    def test_thousands_comma_stripped(self):
        assert _normalize_for_cer("1,000") == _int_to_words(1000)

    def test_percent_expanded(self):
        assert _normalize_for_cer("50%") == _normalize_for_cer("fifty percent")

    def test_ordinal(self):
        assert _normalize_for_cer("1st place") == "first place"

    def test_decimal(self):
        assert _normalize_for_cer("3.5") == "three point five"


# --- _compute_cer ---


class TestComputeCer:
    def test_identical_strings_zero(self):
        assert _compute_cer("hello world", "hello world") == 0.0

    def test_empty_reference_empty_hyp(self):
        assert _compute_cer("", "") == 0.0

    def test_empty_reference_nonempty_hyp(self):
        assert _compute_cer("", "extra") == 1.0

    def test_known_single_substitution(self):
        # "cat" -> "bat": 1 substitution over 3 chars = 1/3.
        assert _compute_cer("cat", "bat") == pytest.approx(1 / 3)

    def test_known_single_deletion(self):
        # ref "abc" (3 chars) vs hyp "ab": 1 deletion over 3 = 1/3.
        assert _compute_cer("abc", "ab") == pytest.approx(1 / 3)

    def test_digit_word_equivalence_zero_cer(self):
        # Normalization makes digit and word forms compare equal.
        assert _compute_cer("I have 3 cats", "I have three cats") == 0.0


# --- _compute_waveform ---


def _write_wav(path, audio, sr=24000):
    pcm = (np.asarray(audio) * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestComputeWaveform:
    def test_bucket_count_default(self, tmp_path):
        path = tmp_path / "tone.wav"
        sr = 24000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        _write_wav(path, np.sin(2 * np.pi * 220 * t) * 0.5, sr)

        wf = _compute_waveform(path)
        assert len(wf) == 24  # VOICE_WAVEFORM_BUCKETS default
        assert all(0.0 <= v <= 1.0 for v in wf)

    def test_custom_bucket_count(self, tmp_path):
        path = tmp_path / "tone.wav"
        sr = 24000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        _write_wav(path, np.sin(2 * np.pi * 220 * t) * 0.5, sr)

        assert len(_compute_waveform(path, buckets=8)) == 8

    def test_missing_file_returns_empty(self, tmp_path):
        assert _compute_waveform(tmp_path / "nope.wav") == []

    def test_normalized_to_peak(self, tmp_path):
        path = tmp_path / "tone.wav"
        sr = 24000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        _write_wav(path, np.sin(2 * np.pi * 220 * t) * 0.5, sr)
        wf = _compute_waveform(path)
        # Loudest bucket normalizes to 1.0.
        assert max(wf) == pytest.approx(1.0)


# --- _analyze_clip_quality ---


class TestAnalyzeClipQuality:
    def test_shape_on_good_clip(self, tmp_path):
        path = tmp_path / "clip.wav"
        sr = 24000
        # 5s tone in the duration sweet spot, peak ~0.5 (good level).
        t = np.linspace(0, 5.0, 5 * sr, endpoint=False)
        _write_wav(path, np.sin(2 * np.pi * 200 * t) * 0.5, sr)

        result = _analyze_clip_quality(path)
        # On a usable clip all the scoring keys are present.
        for key in (
            "score",
            "duration",
            "snr_db",
            "peak",
            "dur_score",
            "snr_score",
            "peak_score",
        ):
            assert key in result
        assert 0.0 <= result["score"] <= 1.0
        assert result["duration"] == pytest.approx(5.0, abs=0.1)

    def test_too_short_scores_zero(self, tmp_path):
        path = tmp_path / "short.wav"
        sr = 24000
        # 0.5s — below the 1s minimum.
        t = np.linspace(0, 0.5, sr // 2, endpoint=False)
        _write_wav(path, np.sin(2 * np.pi * 200 * t) * 0.5, sr)

        result = _analyze_clip_quality(path)
        assert result["score"] == 0

    def test_missing_file_scores_zero(self, tmp_path):
        result = _analyze_clip_quality(tmp_path / "nope.wav")
        assert result == {"score": 0}


# --- score_reference_text ---


class TestScoreReferenceText:
    def test_neutral_narrative_is_full_score(self):
        # Calm-marker start ("The"), declarative, mid-length → clamps to 1.0.
        text = "The morning light filtered through the window as I sat down quietly."
        assert score_reference_text(text) == 1.0

    def test_in_range(self):
        for text in ["", "Hi!", "What?", "Stop right there now please friend"]:
            assert 0.0 <= score_reference_text(text) <= 1.0

    def test_exclamation_penalized_below_neutral(self):
        # Neutral base (no calm/command first word) scores 1.0; adding "!" loses 0.5.
        base = "Engineers gathered around the table to review the quarterly plan"
        assert score_reference_text(base) == 1.0
        assert score_reference_text(base + "!") == pytest.approx(0.5)

    def test_question_penalized(self):
        # Neutral base = 1.0; the trailing "?" subtracts 0.3.
        base = "Several people quietly studied the old machine in the corner room"
        assert score_reference_text(base) == 1.0
        assert score_reference_text(base + "?") == pytest.approx(0.7)

    def test_command_start_penalized(self):
        # "Stop" is a command start (-0.2); the neutral variant stays at 1.0.
        neutral = "Engineers walked along the river path until the sun finally set"
        command = "Stop walking along the river path until the sun finally set now"
        assert score_reference_text(neutral) == 1.0
        assert score_reference_text(command) == pytest.approx(0.8)


# --- select_training_gpu ---


class TestSelectTrainingGpu:
    def test_fallback_when_nvidia_smi_missing(self, monkeypatch):
        def boom(*args, **kwargs):
            raise FileNotFoundError("nvidia-smi not found")

        monkeypatch.setattr("training.tts.training_job.subprocess.run", boom)
        assert select_training_gpu() == "1"

    def test_fallback_on_nonzero_returncode(self, monkeypatch):
        class FakeProc:
            returncode = 1
            stdout = ""

        monkeypatch.setattr("training.tts.training_job.subprocess.run", lambda *a, **k: FakeProc())
        assert select_training_gpu() == "1"

    def test_picks_gpu_with_most_free_memory(self, monkeypatch):
        class FakeProc:
            returncode = 0
            stdout = "0, 1000\n1, 5000\n2, 9000\n"

        monkeypatch.setattr("training.tts.training_job.subprocess.run", lambda *a, **k: FakeProc())
        # GPU 2 has the most free memory.
        assert select_training_gpu() == "2"


# --- build_training_manifests ---


def _verified(nums, clips_dir):
    return [
        {
            "clip_num": n,
            "text": f"Text {n}",
            "audio": str(clips_dir / f"clip_{n:04d}.wav"),
            "duration": 3.0,
        }
        for n in nums
    ]


class TestBuildTrainingManifests:
    def test_split_sizes_and_ref_excluded(self, tmp_path):
        clips = tmp_path / "clips"
        clips.mkdir()
        verified = _verified([1, 2, 3, 4, 5], clips)

        train_path, val_path = build_training_manifests(
            verified, ref_num=1, clips_dir=clips, training_dir=tmp_path
        )

        assert train_path == tmp_path / "manifest_train.jsonl"
        assert val_path == tmp_path / "manifest_val.jsonl"

        train = [json.loads(line) for line in train_path.read_text().splitlines()]
        val = [json.loads(line) for line in val_path.read_text().splitlines()]

        # 5 clips - 1 ref = 4 entries; 90/10 split → 1 val, 3 train.
        assert len(train) + len(val) == 4
        assert len(val) == 1
        assert len(train) == 3

        # Ref clip (1) must not appear anywhere.
        all_nums = {e["clip_num"] for e in train + val}
        assert 1 not in all_nums

        # Every entry carries the resolved ref audio path.
        ref_audio = str((clips / "clip_0001.wav").resolve())
        assert all(e["ref_audio"] == ref_audio for e in train + val)

    def test_seed_determinism(self, tmp_path):
        clips = tmp_path / "clips"
        clips.mkdir()
        verified = _verified(list(range(1, 11)), clips)

        t1, v1 = build_training_manifests(
            verified, ref_num=1, clips_dir=clips, training_dir=tmp_path
        )
        first_train = t1.read_text()
        first_val = v1.read_text()

        # Re-running with the same input must produce byte-identical manifests
        # (random.seed(42) is fixed inside the helper).
        t2, v2 = build_training_manifests(
            verified, ref_num=1, clips_dir=clips, training_dir=tmp_path
        )
        assert t2.read_text() == first_train
        assert v2.read_text() == first_val

    def test_min_one_val_entry(self, tmp_path):
        clips = tmp_path / "clips"
        clips.mkdir()
        # 2 clips - 1 ref = 1 trainable entry → val is forced to >= 1.
        verified = _verified([1, 2], clips)

        train_path, val_path = build_training_manifests(
            verified, ref_num=1, clips_dir=clips, training_dir=tmp_path
        )
        val = val_path.read_text().splitlines()
        assert len(val) == 1
        assert val_path.exists() and train_path.exists()
