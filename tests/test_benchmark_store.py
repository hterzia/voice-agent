import pytest

from src.benchmark.store import BenchmarkStore


@pytest.fixture
def store(tmp_path):
    db_path = tmp_path / "test.db"
    return BenchmarkStore(str(db_path))


def test_create_tables(store):
    tables = store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    names = {t[0] for t in tables}
    for table in [
        "runs",
        "measurements",
        "run_summary",
        "run_params",
        "test_cases",
        "case_summary",
        "constraint_checks",
    ]:
        assert table in names, f"Missing table: {table}"


def test_insert_and_get_run(store):
    store.insert_run(
        run_id="run-001",
        experiment="test-exp",
        strategy="baseline",
        config_json="{}",
        overrides="{}",
        git_commit="abc123",
    )
    run = store.get_run("run-001")
    assert run["experiment"] == "test-exp"
    assert run["strategy"] == "baseline"


def test_insert_measurement(store):
    store.insert_run(
        run_id="run-001", experiment="test", strategy="baseline", config_json="{}", overrides="{}"
    )
    store.insert_measurement(
        run_id="run-001",
        case_id="short-001",
        repeat_num=1,
        timings={
            "asr_latency": 0.15,
            "llm_first_token": 0.6,
            "time_to_first_audio": 1.2,
            "total_latency": 3.5,
        },
        wer=0.05,
        wer_details={"S": 1, "I": 0, "D": 0, "N": 20},
        transcript_raw="hello",
        transcript_norm="hello",
        response="hi there",
        audio_samples=24000,
        audio_duration=1.0,
    )
    rows = store.get_measurements("run-001")
    assert len(rows) == 1
    assert rows[0]["asr_latency"] == 0.15


def test_compute_run_summary_idempotent(store):
    store.insert_run(
        run_id="run-001", experiment="t", strategy="baseline", config_json="{}", overrides="{}"
    )
    for i in range(5):
        store.insert_measurement(
            run_id="run-001",
            case_id="s-001",
            repeat_num=i + 1,
            timings={"time_to_first_audio": 1.0 + i * 0.1, "total_latency": 3.0},
            wer=0.05,
        )
    store.compute_run_summary("run-001")
    s1 = store.get_run_summary("run-001")
    store.compute_run_summary("run-001")
    s2 = store.get_run_summary("run-001")
    assert s1 == s2


def test_foreign_keys_enforced(store):
    with pytest.raises(Exception):
        store.insert_measurement(
            run_id="nonexistent", case_id="s-001", repeat_num=1, timings={}, wer=0.0
        )


def test_unique_measurement_constraint(store):
    store.insert_run(
        run_id="run-001", experiment="t", strategy="baseline", config_json="{}", overrides="{}"
    )
    store.insert_measurement(run_id="run-001", case_id="s-001", repeat_num=1, timings={}, wer=0.0)
    with pytest.raises(Exception):
        store.insert_measurement(
            run_id="run-001", case_id="s-001", repeat_num=1, timings={}, wer=0.0
        )


def test_warmup_excluded_from_summary(store):
    store.insert_run(
        run_id="run-001", experiment="t", strategy="baseline", config_json="{}", overrides="{}"
    )
    store.insert_measurement(
        run_id="run-001",
        case_id="s-001",
        repeat_num=0,
        timings={"time_to_first_audio": 99.0},
        wer=0.0,
        is_warmup=True,
    )
    for i in range(3):
        store.insert_measurement(
            run_id="run-001",
            case_id="s-001",
            repeat_num=i + 1,
            timings={"time_to_first_audio": 1.0},
            wer=0.05,
        )
    store.compute_run_summary("run-001")
    summary = store.get_run_summary("run-001")
    assert summary["time_to_first_audio"]["mean"] == pytest.approx(1.0)


def test_insert_test_cases(store):
    store.upsert_test_cases(
        [
            {
                "case_id": "s-001",
                "audio_path": "short/hello.wav",
                "reference_text": "Hello",
                "duration_s": 1.0,
                "category": "short",
            }
        ]
    )
    row = store._conn.execute("SELECT * FROM test_cases WHERE case_id='s-001'").fetchone()
    assert row is not None


def test_insert_constraint_check(store):
    store.insert_run(
        run_id="run-001", experiment="t", strategy="baseline", config_json="{}", overrides="{}"
    )
    store.insert_constraint_check(
        run_id="run-001",
        case_id=None,
        metric="wer",
        threshold=0.15,
        actual=0.043,
        action="fail",
        passed=True,
    )
    checks = store.get_constraint_checks("run-001")
    assert len(checks) == 1
    assert checks[0]["passed"] == 1


def test_case_summary_computed(store):
    store.insert_run(
        run_id="run-001", experiment="t", strategy="baseline", config_json="{}", overrides="{}"
    )
    for i in range(5):
        store.insert_measurement(
            run_id="run-001",
            case_id="s-001",
            repeat_num=i + 1,
            timings={"time_to_first_audio": 1.0 + i * 0.1},
            wer=0.05,
        )
    store.compute_run_summary("run-001")
    cs = store.get_case_summary("run-001", "s-001")
    assert "time_to_first_audio" in cs


def test_insert_run_params(store):
    store.insert_run(
        run_id="run-001", experiment="t", strategy="baseline", config_json="{}", overrides="{}"
    )
    store.insert_run_params(
        "run-001", {"vad.threshold": "0.4", "vad.min_silence_duration_ms": "400"}
    )
    params = store.get_run_params("run-001")
    assert params["vad.threshold"] == "0.4"


# --- Phone measurements tests ---


def test_phone_measurements_table_exists(store):
    tables = store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    names = {t[0] for t in tables}
    assert "phone_measurements" in names


def test_insert_phone_measurement(store):
    # Need a run and measurement first (foreign key)
    store.insert_run(
        run_id="run-ph1", experiment="phone", strategy="volte", config_json="{}", overrides="{}"
    )
    store.insert_measurement(
        run_id="run-ph1", case_id="ph-001", repeat_num=1, timings={"asr_latency": 0.2}, wer=0.1
    )
    mid = store.get_last_measurement_id()
    assert mid is not None

    store.insert_phone_measurement(
        measurement_id=mid,
        test_mode="volte",
        bridge_startup_ms=345.6,
        cellular_rtt_ms=78.2,
        carrier_signal_dbm=-85.0,
        tts_round_trip_wer=0.12,
        sent_audio_path="/tmp/sent.wav",
        received_audio_path="/tmp/recv.wav",
    )

    row = store._conn.execute(
        "SELECT * FROM phone_measurements WHERE measurement_id = ?", (mid,)
    ).fetchone()
    assert row is not None
    assert row["test_mode"] == "volte"
    assert row["bridge_startup_ms"] == pytest.approx(345.6)
    assert row["cellular_rtt_ms"] == pytest.approx(78.2)
    assert row["carrier_signal_dbm"] == pytest.approx(-85.0)
    assert row["tts_round_trip_wer"] == pytest.approx(0.12)
    assert row["sent_audio_path"] == "/tmp/sent.wav"
    assert row["received_audio_path"] == "/tmp/recv.wav"


def test_phone_measurement_fk_constraint(store):
    """phone_measurements.measurement_id must reference a valid measurements.id."""
    with pytest.raises(Exception):
        store.insert_phone_measurement(
            measurement_id=99999,  # nonexistent
            test_mode="volte",
        )


def test_get_last_measurement_id(store):
    store.insert_run(
        run_id="run-ph2", experiment="phone", strategy="volte", config_json="{}", overrides="{}"
    )
    store.insert_measurement(run_id="run-ph2", case_id="ph-001", repeat_num=1, timings={}, wer=0.0)
    store.insert_measurement(run_id="run-ph2", case_id="ph-001", repeat_num=2, timings={}, wer=0.0)

    last_id = store.get_last_measurement_id()
    assert last_id is not None

    # Verify it's the MAX by inserting one more
    store.insert_measurement(run_id="run-ph2", case_id="ph-001", repeat_num=3, timings={}, wer=0.0)
    new_last_id = store.get_last_measurement_id()
    assert new_last_id > last_id


def test_get_last_measurement_id_empty(store):
    """With no measurements inserted, get_last_measurement_id returns None."""
    result = store.get_last_measurement_id()
    assert result is None
