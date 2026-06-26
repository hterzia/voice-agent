"""SQLite store for benchmark results."""

import json
import sqlite3
import statistics
import time
from pathlib import Path
from typing import Any

# Numeric metric columns to aggregate in summaries.
_METRIC_COLUMNS = [
    "vad_onset",
    "vad_duration",
    "asr_latency",
    "llm_first_token",
    "llm_total",
    "flusher_first_flush",
    "flusher_wait",
    "tts_first_audio",
    "tts_total",
    "tts_rtf",
    "time_to_first_audio",
    "total_latency",
    "wer",
]


class BenchmarkStore:
    """Persistent storage for benchmark runs, measurements, and summaries."""

    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    # ------------------------------------------------------------------ #
    #  Schema                                                             #
    # ------------------------------------------------------------------ #

    def _create_tables(self) -> None:
        c = self._conn
        c.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id        TEXT PRIMARY KEY,
                experiment    TEXT NOT NULL,
                strategy      TEXT NOT NULL,
                config_json   TEXT,
                overrides     TEXT,
                started_at    REAL,
                finished_at   REAL,
                status        TEXT,
                git_commit    TEXT,
                gpu_info      TEXT,
                vllm_version  TEXT
            );

            CREATE TABLE IF NOT EXISTS run_params (
                run_id  TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                param   TEXT NOT NULL,
                value   TEXT,
                PRIMARY KEY (run_id, param)
            );

            CREATE TABLE IF NOT EXISTS test_cases (
                case_id        TEXT PRIMARY KEY,
                audio_path     TEXT,
                reference_text TEXT,
                duration_s     REAL,
                category       TEXT,
                noise_type     TEXT
            );

            CREATE TABLE IF NOT EXISTS measurements (
                id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id                TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                case_id               TEXT,
                repeat_num            INTEGER,
                is_warmup             BOOLEAN DEFAULT FALSE,
                vad_onset             REAL,
                vad_duration          REAL,
                asr_latency           REAL,
                llm_first_token       REAL,
                llm_total             REAL,
                llm_tokens_generated  INTEGER,
                llm_tokens_per_second REAL,
                flusher_first_flush   REAL,
                flusher_wait          REAL,
                flusher_flush_count   INTEGER,
                tts_first_audio       REAL,
                tts_total             REAL,
                tts_rtf               REAL,
                time_to_first_audio   REAL,
                total_latency         REAL,
                wer                   REAL,
                wer_details           TEXT,
                transcript_raw        TEXT,
                transcript_norm       TEXT,
                response              TEXT,
                audio_samples         INTEGER,
                audio_duration        REAL,
                error_stage           TEXT,
                UNIQUE(run_id, case_id, repeat_num)
            );

            CREATE TABLE IF NOT EXISTS run_summary (
                run_id  TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                metric  TEXT NOT NULL,
                mean    REAL,
                stddev  REAL,
                p50     REAL,
                p90     REAL,
                p99     REAL,
                min     REAL,
                max     REAL,
                PRIMARY KEY (run_id, metric)
            );

            CREATE TABLE IF NOT EXISTS case_summary (
                run_id  TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                case_id TEXT NOT NULL,
                metric  TEXT NOT NULL,
                mean    REAL,
                stddev  REAL,
                p50     REAL,
                min     REAL,
                max     REAL,
                n       INTEGER,
                PRIMARY KEY (run_id, case_id, metric)
            );

            CREATE TABLE IF NOT EXISTS constraint_checks (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id    TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                case_id   TEXT,
                metric    TEXT,
                threshold REAL,
                actual    REAL,
                action    TEXT,
                passed    BOOLEAN
            );

            CREATE INDEX IF NOT EXISTS idx_measurements_run_case
                ON measurements(run_id, case_id);
            CREATE INDEX IF NOT EXISTS idx_measurements_run_wer
                ON measurements(run_id, wer);
            CREATE INDEX IF NOT EXISTS idx_runs_started
                ON runs(started_at);
            CREATE INDEX IF NOT EXISTS idx_runs_experiment
                ON runs(experiment);
            CREATE INDEX IF NOT EXISTS idx_case_summary_lookup
                ON case_summary(run_id, case_id);
            CREATE INDEX IF NOT EXISTS idx_constraint_passed
                ON constraint_checks(run_id, passed);

            CREATE TABLE IF NOT EXISTS phone_measurements (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                measurement_id      INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
                test_mode           TEXT NOT NULL,
                bridge_startup_ms   REAL,
                cellular_rtt_ms     REAL,
                carrier_signal_dbm  REAL,
                tts_round_trip_wer  REAL,
                sent_audio_path     TEXT,
                received_audio_path TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_phone_meas_lookup
                ON phone_measurements(measurement_id);
        """)
        c.commit()

    # ------------------------------------------------------------------ #
    #  Runs                                                               #
    # ------------------------------------------------------------------ #

    def insert_run(
        self,
        run_id: str,
        experiment: str,
        strategy: str,
        config_json: str,
        overrides: str,
        git_commit: str | None = None,
        gpu_info: str | None = None,
        vllm_version: str | None = None,
    ) -> None:
        self._conn.execute(
            """INSERT INTO runs
               (run_id, experiment, strategy, config_json, overrides,
                started_at, status, git_commit, gpu_info, vllm_version)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                experiment,
                strategy,
                config_json,
                overrides,
                time.time(),
                "running",
                git_commit,
                gpu_info,
                vllm_version,
            ),
        )
        self._conn.commit()

    def get_run(self, run_id: str) -> dict[str, Any]:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Run not found: {run_id}")
        return dict(row)

    def finish_run(self, run_id: str, status: str = "completed") -> None:
        self._conn.execute(
            "UPDATE runs SET finished_at = ?, status = ? WHERE run_id = ?",
            (time.time(), status, run_id),
        )
        self._conn.commit()

    # ------------------------------------------------------------------ #
    #  Run params                                                         #
    # ------------------------------------------------------------------ #

    def insert_run_params(self, run_id: str, params: dict[str, str]) -> None:
        for param, value in params.items():
            self._conn.execute(
                "INSERT INTO run_params (run_id, param, value) VALUES (?, ?, ?)",
                (run_id, param, value),
            )
        self._conn.commit()

    def get_run_params(self, run_id: str) -> dict[str, str]:
        rows = self._conn.execute(
            "SELECT param, value FROM run_params WHERE run_id = ?", (run_id,)
        ).fetchall()
        return {r["param"]: r["value"] for r in rows}

    # ------------------------------------------------------------------ #
    #  Test cases                                                         #
    # ------------------------------------------------------------------ #

    def upsert_test_cases(self, cases: list[dict]) -> None:
        for case in cases:
            self._conn.execute(
                """INSERT OR REPLACE INTO test_cases
                   (case_id, audio_path, reference_text, duration_s, category, noise_type)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    case.get("case_id"),
                    case.get("audio_path"),
                    case.get("reference_text"),
                    case.get("duration_s"),
                    case.get("category"),
                    case.get("noise_type"),
                ),
            )
        self._conn.commit()

    # ------------------------------------------------------------------ #
    #  Measurements                                                       #
    # ------------------------------------------------------------------ #

    def insert_measurement(
        self,
        run_id: str,
        case_id: str,
        repeat_num: int,
        timings: dict[str, float],
        wer: float,
        wer_details: dict | None = None,
        transcript_raw: str | None = None,
        transcript_norm: str | None = None,
        response: str | None = None,
        audio_samples: int | None = None,
        audio_duration: float | None = None,
        is_warmup: bool = False,
        error_stage: str | None = None,
    ) -> None:
        self._conn.execute(
            """INSERT INTO measurements
               (run_id, case_id, repeat_num, is_warmup,
                vad_onset, vad_duration, asr_latency,
                llm_first_token, llm_total, llm_tokens_generated, llm_tokens_per_second,
                flusher_first_flush, flusher_wait, flusher_flush_count,
                tts_first_audio, tts_total, tts_rtf,
                time_to_first_audio, total_latency,
                wer, wer_details,
                transcript_raw, transcript_norm, response,
                audio_samples, audio_duration, error_stage)
               VALUES (?,?,?,?, ?,?,?, ?,?,?,?, ?,?,?, ?,?,?, ?,?, ?,?, ?,?,?, ?,?,?)""",
            (
                run_id,
                case_id,
                repeat_num,
                is_warmup,
                timings.get("vad_onset"),
                timings.get("vad_duration"),
                timings.get("asr_latency"),
                timings.get("llm_first_token"),
                timings.get("llm_total"),
                timings.get("llm_tokens_generated"),
                timings.get("llm_tokens_per_second"),
                timings.get("flusher_first_flush"),
                timings.get("flusher_wait"),
                timings.get("flusher_flush_count"),
                timings.get("tts_first_audio"),
                timings.get("tts_total"),
                timings.get("tts_rtf"),
                timings.get("time_to_first_audio"),
                timings.get("total_latency"),
                wer,
                json.dumps(wer_details) if wer_details is not None else None,
                transcript_raw,
                transcript_norm,
                response,
                audio_samples,
                audio_duration,
                error_stage,
            ),
        )
        self._conn.commit()

    def insert_phone_measurement(
        self,
        measurement_id: int,
        test_mode: str,
        bridge_startup_ms: float | None = None,
        cellular_rtt_ms: float | None = None,
        carrier_signal_dbm: float | None = None,
        tts_round_trip_wer: float | None = None,
        sent_audio_path: str | None = None,
        received_audio_path: str | None = None,
    ) -> None:
        self._conn.execute(
            """INSERT INTO phone_measurements
               (measurement_id, test_mode, bridge_startup_ms, cellular_rtt_ms,
                carrier_signal_dbm, tts_round_trip_wer,
                sent_audio_path, received_audio_path)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                measurement_id,
                test_mode,
                bridge_startup_ms,
                cellular_rtt_ms,
                carrier_signal_dbm,
                tts_round_trip_wer,
                sent_audio_path,
                received_audio_path,
            ),
        )
        self._conn.commit()

    def get_last_measurement_id(self) -> int | None:
        row = self._conn.execute("SELECT MAX(id) FROM measurements").fetchone()
        return row[0] if row else None

    def get_measurements(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM measurements WHERE run_id = ? ORDER BY case_id, repeat_num",
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    #  Summaries                                                          #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _percentile(values: list[float], pct: float) -> float:
        """Compute a percentile from a sorted list of values."""
        if not values:
            return 0.0
        sv = sorted(values)
        k = (len(sv) - 1) * pct
        f = int(k)
        c = f + 1
        if c >= len(sv):
            return sv[f]
        return sv[f] + (k - f) * (sv[c] - sv[f])

    @staticmethod
    def _metric_values(rows: list, metric: str) -> list[float]:
        """Collect non-null values for a metric across rows.

        For WER: only include measurements where ASR actually ran
        (error_stage is NULL or 'asr'). TTS/LLM failures should not
        inflate WER since WER measures ASR accuracy only.
        """
        if metric == "wer":
            return [
                r[metric]
                for r in rows
                if r[metric] is not None and (r["error_stage"] is None or r["error_stage"] == "asr")
            ]
        return [r[metric] for r in rows if r[metric] is not None]

    def _write_run_summary(self, run_id: str, rows: list) -> None:
        """Compute and insert run-level summary rows for all metrics."""
        for metric in _METRIC_COLUMNS:
            values = self._metric_values(rows, metric)
            if not values:
                continue
            mean = statistics.mean(values)
            stddev = statistics.stdev(values) if len(values) >= 2 else 0.0
            self._conn.execute(
                """INSERT INTO run_summary
                   (run_id, metric, mean, stddev, p50, p90, p99, min, max)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    metric,
                    mean,
                    stddev,
                    self._percentile(values, 0.50),
                    self._percentile(values, 0.90),
                    self._percentile(values, 0.99),
                    min(values),
                    max(values),
                ),
            )

    def _write_case_summary(self, run_id: str, rows: list) -> None:
        """Compute and insert per-case summary rows for all metrics."""
        case_rows: dict[str, list] = {}
        for r in rows:
            case_rows.setdefault(r["case_id"], []).append(r)

        for cid, crows in case_rows.items():
            for metric in _METRIC_COLUMNS:
                values = self._metric_values(crows, metric)
                if not values:
                    continue
                mean = statistics.mean(values)
                stddev = statistics.stdev(values) if len(values) >= 2 else 0.0
                self._conn.execute(
                    """INSERT INTO case_summary
                       (run_id, case_id, metric, mean, stddev, p50, min, max, n)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        run_id,
                        cid,
                        metric,
                        mean,
                        stddev,
                        self._percentile(values, 0.50),
                        min(values),
                        max(values),
                        len(values),
                    ),
                )

    def compute_run_summary(self, run_id: str) -> None:
        """Compute and store run-level and case-level summaries.

        Idempotent — existing summary rows are deleted first.
        Only non-warmup measurements are included.
        """
        # Delete existing summaries for this run.
        self._conn.execute("DELETE FROM run_summary WHERE run_id = ?", (run_id,))
        self._conn.execute("DELETE FROM case_summary WHERE run_id = ?", (run_id,))

        # Fetch non-warmup measurements.
        rows = self._conn.execute(
            "SELECT * FROM measurements WHERE run_id = ? AND is_warmup = 0",
            (run_id,),
        ).fetchall()

        if not rows:
            self._conn.commit()
            return

        self._write_run_summary(run_id, rows)
        self._write_case_summary(run_id, rows)
        self._conn.commit()

    def get_run_summary(self, run_id: str) -> dict[str, dict[str, float]]:
        rows = self._conn.execute(
            "SELECT * FROM run_summary WHERE run_id = ?", (run_id,)
        ).fetchall()
        result: dict[str, dict[str, float]] = {}
        for r in rows:
            result[r["metric"]] = {
                "mean": r["mean"],
                "stddev": r["stddev"],
                "p50": r["p50"],
                "p90": r["p90"],
                "p99": r["p99"],
                "min": r["min"],
                "max": r["max"],
            }
        return result

    def get_case_summary(self, run_id: str, case_id: str) -> dict[str, dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM case_summary WHERE run_id = ? AND case_id = ?",
            (run_id, case_id),
        ).fetchall()
        result: dict[str, dict[str, Any]] = {}
        for r in rows:
            result[r["metric"]] = {
                "mean": r["mean"],
                "stddev": r["stddev"],
                "p50": r["p50"],
                "min": r["min"],
                "max": r["max"],
                "n": r["n"],
            }
        return result

    # ------------------------------------------------------------------ #
    #  Constraint checks                                                  #
    # ------------------------------------------------------------------ #

    def insert_constraint_check(
        self,
        run_id: str,
        case_id: str | None,
        metric: str,
        threshold: float,
        actual: float,
        action: str,
        passed: bool,
    ) -> None:
        self._conn.execute(
            """INSERT INTO constraint_checks
               (run_id, case_id, metric, threshold, actual, action, passed)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (run_id, case_id, metric, threshold, actual, action, passed),
        )
        self._conn.commit()

    def get_constraint_checks(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM constraint_checks WHERE run_id = ?", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]
