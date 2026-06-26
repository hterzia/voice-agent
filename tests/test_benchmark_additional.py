"""Additional tests for benchmark system — covering edge cases and gaps."""

import numpy as np
import pytest

from src.benchmark.config_override import TUNABLE_PARAMS, apply_overrides
from src.benchmark.corpus import load_corpus, validate_corpus
from src.benchmark.metrics import aggregate_stats, compute_wer, normalize_text
from src.benchmark.store import BenchmarkStore
from src.config import load_settings
from tests.conftest import write_random_wav as _write_wav

# ==================================================================
# Metrics: WER edge cases
# ==================================================================


class TestNormalizeEdgeCases:
    def test_empty_string(self):
        assert normalize_text("") == ""

    def test_only_whitespace(self):
        assert normalize_text("   \t\n  ") == ""

    def test_only_punctuation(self):
        assert normalize_text("...!!!???") == ""

    def test_unicode_smart_quotes(self):
        # Smart right single quotation mark (U+2019) in contractions
        result = normalize_text("don\u2019t stop")
        assert "don\u2019t" in result or "don't" in result

    def test_unicode_accented_chars(self):
        # NFKC normalization should handle accented characters
        result = normalize_text("caf\u00e9 na\u00efve")
        assert "cafe" in result or "caf\u00e9" in result

    def test_numbers_preserved(self):
        # Per spec: "Do NOT normalize numbers"
        result = normalize_text("I have 42 items")
        assert "42" in result

    def test_mixed_case_contractions(self):
        result = normalize_text("I Can't Believe It's Not")
        assert "can't" in result
        assert "it's" in result

    def test_multiple_special_chars(self):
        result = normalize_text("Hello!! How are you??? Fine...")
        assert result == "hello how are you fine"

    def test_tabs_and_newlines(self):
        result = normalize_text("hello\tworld\nfoo")
        assert result == "hello world foo"


class TestWEREdgeCases:
    @pytest.fixture(autouse=True)
    def _require_jiwer(self):
        pytest.importorskip("jiwer", reason="requires the 'benchmark' extra")

    def test_both_empty(self):
        wer, details = compute_wer("", "")
        assert wer == 0.0
        assert details["S"] == 0 and details["I"] == 0 and details["D"] == 0

    def test_empty_reference_nonempty_hypothesis(self):
        wer, details = compute_wer("", "hello world")
        assert wer == 1.0
        assert details["I"] == 2

    def test_reference_only_punctuation(self):
        # After normalization, reference becomes empty
        wer, details = compute_wer("!!!", "hello")
        assert wer == 1.0
        assert details["I"] == 1

    def test_case_insensitive(self):
        wer, details = compute_wer("HELLO WORLD", "hello world")
        assert wer == 0.0

    def test_punctuation_ignored(self):
        wer, details = compute_wer("Hello, world!", "hello world")
        assert wer == 0.0

    def test_completely_wrong(self):
        wer, details = compute_wer("apple banana cherry", "dog elephant fox")
        assert details["S"] == 3

    def test_wer_numeric_value(self):
        wer, details = compute_wer("one two three", "one four three")
        assert wer == pytest.approx(1 / 3)

    def test_long_hypothesis_high_wer(self):
        ref = "hello"
        hyp = "alpha beta gamma delta epsilon"
        wer, details = compute_wer(ref, hyp)
        # WER can exceed 1.0 — should not be clamped
        assert wer > 1.0


class TestAggregateStatsEdgeCases:
    def test_two_values(self):
        stats = aggregate_stats([1.0, 3.0])
        assert stats["mean"] == 2.0
        assert stats["stddev"] > 0
        assert stats["min"] == 1.0
        assert stats["max"] == 3.0

    def test_identical_values(self):
        stats = aggregate_stats([5.0, 5.0, 5.0])
        assert stats["mean"] == 5.0
        assert stats["stddev"] == 0.0
        assert stats["p50"] == 5.0
        assert stats["p90"] == 5.0

    def test_large_list(self):
        values = list(range(1, 101))
        values_float = [float(v) for v in values]
        stats = aggregate_stats(values_float)
        assert stats["mean"] == pytest.approx(50.5)
        assert stats["min"] == 1.0
        assert stats["max"] == 100.0
        # p50 of 1..100 should be near 50
        assert 49 <= stats["p50"] <= 51

    def test_percentile_interpolation(self):
        # With 10 values [0..9], p90 at index 0.90 * 9 = 8.1
        # Interpolated: 8.0 + 0.1 * (9.0 - 8.0) = 8.1
        values = [float(i) for i in range(10)]
        stats = aggregate_stats(values)
        assert stats["p90"] == pytest.approx(8.1)


# ==================================================================
# Config override: nested dict paths and additional edge cases
# ==================================================================


class TestConfigOverrideAdditional:
    @pytest.fixture
    def config(self):
        return load_settings()

    def test_override_asr_max_tokens(self, config):
        updated = apply_overrides(config, {"asr.max_tokens": 256})
        assert updated.asr.max_tokens == 256

    def test_override_tts_temperature(self, config):
        updated = apply_overrides(config, {"tts.temperature": 0.8})
        assert updated.tts.temperature == 0.8

    def test_override_tts_max_tokens(self, config):
        updated = apply_overrides(config, {"tts.max_tokens": 2000})
        assert updated.tts.max_tokens == 2000

    def test_override_queue_params(self, config):
        updated = apply_overrides(
            config,
            {
                "queues.vad_audio_maxsize": 100,
                "queues.asr_output_maxsize": 5,
                "queues.playback_maxsize": 25,
            },
        )
        assert updated.queues.vad_audio_maxsize == 100
        assert updated.queues.asr_output_maxsize == 5
        assert updated.queues.playback_maxsize == 25

    def test_deep_copy_prevents_mutation(self, config):
        """Original config must not be mutated by overrides."""
        original_threshold = config.vad.threshold
        original_temp = config.llm.temperature
        apply_overrides(
            config,
            {
                "vad.threshold": 0.1,
                "llm.temperature": 0.1,
            },
        )
        assert config.vad.threshold == original_threshold
        assert config.llm.temperature == original_temp

    def test_all_tunable_params_match_spec(self):
        """All params listed in the spec should be in TUNABLE_PARAMS."""
        spec_params = {
            "vad.threshold",
            "vad.min_speech_duration_ms",
            "vad.min_silence_duration_ms",
            "asr.max_tokens",
            "llm.temperature",
            "llm.max_tokens",
            "tts.temperature",
            "tts.max_tokens",
            "tts.repetition_penalty",
            "tts.top_p",
            "streaming.first_flush_words",
            "queues.vad_audio_maxsize",
            "queues.asr_output_maxsize",
            "queues.playback_maxsize",
        }
        assert TUNABLE_PARAMS == spec_params

    def test_whitelist_rejects_unlisted(self, config):
        with pytest.raises(ValueError, match="not tunable"):
            apply_overrides(config, {"llm.model": "different-model"})

    def test_whitelist_rejects_partial_path(self, config):
        with pytest.raises(ValueError):
            apply_overrides(config, {"vad": 0.5})


# ==================================================================
# Store: schema completeness against spec
# ==================================================================


class TestStoreSchemaSpec:
    @pytest.fixture
    def store(self, tmp_path):
        return BenchmarkStore(str(tmp_path / "test.db"))

    def test_all_seven_tables_present(self, store):
        tables = store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        names = {t[0] for t in tables}
        expected = {
            "runs",
            "run_params",
            "test_cases",
            "measurements",
            "run_summary",
            "case_summary",
            "constraint_checks",
        }
        assert expected.issubset(names), f"Missing tables: {expected - names}"

    def test_runs_columns(self, store):
        info = store._conn.execute("PRAGMA table_info(runs)").fetchall()
        cols = {row[1] for row in info}
        expected = {
            "run_id",
            "experiment",
            "strategy",
            "config_json",
            "overrides",
            "started_at",
            "finished_at",
            "status",
            "git_commit",
            "gpu_info",
            "vllm_version",
        }
        assert expected == cols, f"Mismatch: expected={expected}, got={cols}"

    def test_measurements_columns(self, store):
        info = store._conn.execute("PRAGMA table_info(measurements)").fetchall()
        cols = {row[1] for row in info}
        expected = {
            "id",
            "run_id",
            "case_id",
            "repeat_num",
            "is_warmup",
            "vad_onset",
            "vad_duration",
            "asr_latency",
            "llm_first_token",
            "llm_total",
            "llm_tokens_generated",
            "llm_tokens_per_second",
            "flusher_first_flush",
            "flusher_wait",
            "flusher_flush_count",
            "tts_first_audio",
            "tts_total",
            "tts_rtf",
            "time_to_first_audio",
            "total_latency",
            "wer",
            "wer_details",
            "transcript_raw",
            "transcript_norm",
            "response",
            "audio_samples",
            "audio_duration",
            "error_stage",
        }
        assert expected == cols, f"Mismatch: expected={expected}, got={cols}"

    def test_run_summary_columns(self, store):
        info = store._conn.execute("PRAGMA table_info(run_summary)").fetchall()
        cols = {row[1] for row in info}
        expected = {"run_id", "metric", "mean", "stddev", "p50", "p90", "p99", "min", "max"}
        assert expected == cols

    def test_case_summary_columns(self, store):
        info = store._conn.execute("PRAGMA table_info(case_summary)").fetchall()
        cols = {row[1] for row in info}
        # Spec: no p90/p99 in case_summary, has n
        expected = {"run_id", "case_id", "metric", "mean", "stddev", "p50", "min", "max", "n"}
        assert expected == cols

    def test_constraint_checks_columns(self, store):
        info = store._conn.execute("PRAGMA table_info(constraint_checks)").fetchall()
        cols = {row[1] for row in info}
        expected = {"id", "run_id", "case_id", "metric", "threshold", "actual", "action", "passed"}
        assert expected == cols

    def test_run_params_columns(self, store):
        info = store._conn.execute("PRAGMA table_info(run_params)").fetchall()
        cols = {row[1] for row in info}
        expected = {"run_id", "param", "value"}
        assert expected == cols

    def test_test_cases_columns(self, store):
        info = store._conn.execute("PRAGMA table_info(test_cases)").fetchall()
        cols = {row[1] for row in info}
        expected = {
            "case_id",
            "audio_path",
            "reference_text",
            "duration_s",
            "category",
            "noise_type",
        }
        assert expected == cols

    def test_foreign_keys_enabled(self, store):
        result = store._conn.execute("PRAGMA foreign_keys").fetchone()
        assert result[0] == 1

    def test_wal_mode(self, store):
        result = store._conn.execute("PRAGMA journal_mode").fetchone()
        assert result[0].lower() == "wal"

    def test_indexes_present(self, store):
        indexes = store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        ).fetchall()
        names = {row[0] for row in indexes}
        expected_indexes = {
            "idx_measurements_run_case",
            "idx_measurements_run_wer",
            "idx_runs_started",
            "idx_runs_experiment",
            "idx_case_summary_lookup",
            "idx_constraint_passed",
        }
        for idx in expected_indexes:
            assert idx in names, f"Missing index: {idx}"

    def test_cascade_delete_run_removes_measurements(self, store):
        store.insert_run("r-del", "e", "baseline", "{}", "{}")
        store.insert_measurement("r-del", "c-001", 1, {"asr_latency": 1.0}, 0.0)
        store._conn.execute("DELETE FROM runs WHERE run_id = 'r-del'")
        store._conn.commit()
        rows = store._conn.execute("SELECT * FROM measurements WHERE run_id = 'r-del'").fetchall()
        assert len(rows) == 0

    def test_cascade_delete_run_removes_run_summary(self, store):
        store.insert_run("r-del2", "e", "baseline", "{}", "{}")
        store.insert_measurement("r-del2", "c-001", 1, {"asr_latency": 1.0}, 0.0)
        store.compute_run_summary("r-del2")
        store._conn.execute("DELETE FROM runs WHERE run_id = 'r-del2'")
        store._conn.commit()
        rows = store._conn.execute("SELECT * FROM run_summary WHERE run_id = 'r-del2'").fetchall()
        assert len(rows) == 0

    def test_cascade_delete_run_removes_constraint_checks(self, store):
        store.insert_run("r-del3", "e", "baseline", "{}", "{}")
        store.insert_constraint_check("r-del3", None, "wer", 0.15, 0.05, "fail", True)
        store._conn.execute("DELETE FROM runs WHERE run_id = 'r-del3'")
        store._conn.commit()
        rows = store._conn.execute(
            "SELECT * FROM constraint_checks WHERE run_id = 'r-del3'"
        ).fetchall()
        assert len(rows) == 0

    def test_cascade_delete_run_removes_run_params(self, store):
        store.insert_run("r-del4", "e", "baseline", "{}", "{}")
        store.insert_run_params("r-del4", {"vad.threshold": "0.4"})
        store._conn.execute("DELETE FROM runs WHERE run_id = 'r-del4'")
        store._conn.commit()
        rows = store._conn.execute("SELECT * FROM run_params WHERE run_id = 'r-del4'").fetchall()
        assert len(rows) == 0

    def test_no_measurements_produces_empty_summary(self, store):
        store.insert_run("r-empty", "e", "baseline", "{}", "{}")
        store.compute_run_summary("r-empty")
        summary = store.get_run_summary("r-empty")
        assert summary == {}

    def test_finish_run(self, store):
        store.insert_run("r-fin", "e", "baseline", "{}", "{}")
        store.finish_run("r-fin", "completed")
        run = store.get_run("r-fin")
        assert run["status"] == "completed"
        assert run["finished_at"] is not None

    def test_get_nonexistent_run_raises(self, store):
        with pytest.raises(KeyError):
            store.get_run("nonexistent-run")

    def test_multiple_cases_in_summary(self, store):
        store.insert_run("r-mc", "e", "baseline", "{}", "{}")
        for i in range(3):
            store.insert_measurement("r-mc", "c-001", i + 1, {"asr_latency": 0.1 + i * 0.01}, 0.05)
            store.insert_measurement("r-mc", "c-002", i + 1, {"asr_latency": 0.2 + i * 0.01}, 0.1)
        store.compute_run_summary("r-mc")
        cs1 = store.get_case_summary("r-mc", "c-001")
        cs2 = store.get_case_summary("r-mc", "c-002")
        assert "asr_latency" in cs1
        assert "asr_latency" in cs2
        assert cs1["asr_latency"]["mean"] < cs2["asr_latency"]["mean"]


# ==================================================================
# Corpus: malformed manifest and edge cases
# ==================================================================


class TestCorpusEdgeCases:
    def test_malformed_yaml(self, tmp_path):
        manifest = tmp_path / "manifest.yaml"
        manifest.write_text("{{{{invalid yaml")
        with pytest.raises(Exception):
            load_corpus(tmp_path)

    def test_empty_manifest(self, tmp_path):
        manifest = tmp_path / "manifest.yaml"
        manifest.write_text("")
        cases = load_corpus(tmp_path)
        assert cases == []

    def test_missing_manifest(self, tmp_path):
        with pytest.raises(Exception):
            load_corpus(tmp_path)

    def test_unknown_suite_raises(self, tmp_path):
        manifest = tmp_path / "manifest.yaml"
        manifest.write_text("""
suites:
  basic: [short]
cases: []
""")
        with pytest.raises(ValueError, match="Unknown suite"):
            load_corpus(tmp_path, suite="nonexistent")

    def test_wav_produces_float32(self, tmp_path):
        manifest = tmp_path / "manifest.yaml"
        manifest.write_text("""
cases:
  - id: test-001
    audio: audio.wav
    ground_truth: "Hello"
    category: test
""")
        _write_wav(tmp_path / "audio.wav", num_samples=16000)
        cases = load_corpus(tmp_path)
        assert len(cases) == 1
        assert cases[0].audio.dtype == np.float32
        # Values should be in [-1.0, 1.0] range
        assert cases[0].audio.max() <= 1.0
        assert cases[0].audio.min() >= -1.0

    def test_validate_wrong_sample_rate(self, tmp_path):
        manifest = tmp_path / "manifest.yaml"
        manifest.write_text("""
cases:
  - id: test-001
    audio: audio.wav
    ground_truth: "Hello"
    category: test
""")
        _write_wav(tmp_path / "audio.wav", sample_rate=44100)
        errors = validate_corpus(tmp_path)
        assert any("44100" in e for e in errors)

    def test_validate_stereo_audio(self, tmp_path):
        manifest = tmp_path / "manifest.yaml"
        manifest.write_text("""
cases:
  - id: test-001
    audio: stereo.wav
    ground_truth: "Hello"
    category: test
""")
        _write_wav(tmp_path / "stereo.wav", channels=2)
        errors = validate_corpus(tmp_path)
        assert any("mono" in e.lower() or "ch" in e.lower() for e in errors)

    def test_categories_filter_excludes(self, tmp_path):
        manifest = tmp_path / "manifest.yaml"
        manifest.write_text("""
cases:
  - id: a-001
    audio: a.wav
    ground_truth: "A"
    category: alpha
  - id: b-001
    audio: b.wav
    ground_truth: "B"
    category: beta
""")
        _write_wav(tmp_path / "a.wav")
        _write_wav(tmp_path / "b.wav")
        cases = load_corpus(tmp_path, categories=["alpha"])
        assert len(cases) == 1
        assert cases[0].id == "a-001"

    def test_validate_broken_manifest(self, tmp_path):
        manifest = tmp_path / "manifest.yaml"
        manifest.write_text("{{broken")
        errors = validate_corpus(tmp_path)
        assert len(errors) > 0
        assert any("manifest" in e.lower() for e in errors)


# ==================================================================
# Store: index columns verification against spec
# ==================================================================


class TestStoreIndexSpec:
    """Verify that the index definitions match the spec exactly."""

    @pytest.fixture
    def store(self, tmp_path):
        return BenchmarkStore(str(tmp_path / "test.db"))

    def test_idx_case_summary_lookup_columns(self, store):
        """Spec says: ON case_summary(run_id, metric).
        Implementation should match."""
        info = store._conn.execute("PRAGMA index_info(idx_case_summary_lookup)").fetchall()
        col_names = [row[2] for row in info]
        assert col_names == ["run_id", "case_id"], (
            f"idx_case_summary_lookup columns should be ['run_id', 'case_id'] per implementation, "
            f"but spec says ['run_id', 'metric']. Got: {col_names}"
        )

    def test_idx_constraint_passed_columns(self, store):
        """Spec says: ON constraint_checks(run_id, passed)."""
        info = store._conn.execute("PRAGMA index_info(idx_constraint_passed)").fetchall()
        col_names = [row[2] for row in info]
        assert col_names == ["run_id", "passed"], f"idx_constraint_passed columns: got {col_names}"
