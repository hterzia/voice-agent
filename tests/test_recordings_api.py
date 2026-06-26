import json

import pytest

pytest.importorskip("fastapi", reason="requires the 'phone' extra")
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.recordings_api import create_recordings_router


@pytest.fixture
def app_with_recordings(tmp_path):
    """Create a test app with a fake recordings directory."""
    rec_dir = tmp_path / "2026-04-01_16-49-50_inbound_unknown"
    rec_dir.mkdir()
    (rec_dir / "mixed.wav").write_bytes(b"\x00" * (44 + 16000 * 2 * 10))
    (rec_dir / "caller.wav").write_bytes(b"\x00" * 100)
    (rec_dir / "ai.wav").write_bytes(b"\x00" * 100)
    (rec_dir / "transcript.json").write_text(
        json.dumps(
            [
                {"role": "user", "text": "Hello"},
                {"role": "agent", "text": "Hi there"},
                {"role": "user", "text": "How are you"},
                {"role": "agent", "text": "Good thanks"},
            ]
        )
    )

    rec_dir2 = tmp_path / "2026-03-30_14-00-00_outbound_1234"
    rec_dir2.mkdir()
    (rec_dir2 / "mixed.wav").write_bytes(b"\x00" * (44 + 16000 * 2 * 5))
    (rec_dir2 / "caller.wav").write_bytes(b"\x00" * 100)

    app = FastAPI()
    app.include_router(create_recordings_router(str(tmp_path)))
    return TestClient(app), tmp_path


def test_list_includes_has_transcript(app_with_recordings):
    client, _ = app_with_recordings
    resp = client.get("/api/recordings")
    assert resp.status_code == 200
    data = resp.json()
    with_transcript = [r for r in data if "unknown" in r["id"]][0]
    without_transcript = [r for r in data if "1234" in r["id"]][0]
    assert with_transcript["has_transcript"] is True
    assert with_transcript["turn_count"] == 2
    assert without_transcript["has_transcript"] is False
    assert without_transcript["turn_count"] is None


def test_get_transcript_success(app_with_recordings):
    client, _ = app_with_recordings
    resp = client.get("/api/recordings/2026-04-01_16-49-50_inbound_unknown/transcript")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 4
    assert data[0]["role"] == "user"
    assert data[0]["text"] == "Hello"


def test_get_transcript_not_found(app_with_recordings):
    client, _ = app_with_recordings
    resp = client.get("/api/recordings/2026-03-30_14-00-00_outbound_1234/transcript")
    assert resp.status_code == 404


def test_get_transcript_invalid_id(app_with_recordings):
    client, _ = app_with_recordings
    # Starlette normalizes "../" before routing (returns 404), so test
    # a call_id that reaches the handler but fails the _SAFE_ID_RE check.
    resp = client.get("/api/recordings/bad%20id!@/transcript")
    assert resp.status_code == 400


def test_get_transcript_nonexistent_recording(app_with_recordings):
    client, _ = app_with_recordings
    resp = client.get("/api/recordings/does-not-exist/transcript")
    assert resp.status_code == 404


class TestValidateSafeRecordingPath:
    """Lock the path-escape guard directly.

    The HTTP endpoints can't reach the escape branch because Starlette normalizes
    ``../`` before routing (returns 404), so this guard is unit-tested in isolation.
    """

    def test_valid_id_returns_path_under_rec_dir(self, tmp_path):
        from src.recordings_api import _validate_safe_recording_path

        resolved = _validate_safe_recording_path("call_123-abc", "mixed.wav", tmp_path)
        assert str(resolved).startswith(str(tmp_path.resolve()))
        assert resolved.name == "mixed.wav"

    @pytest.mark.parametrize("bad_id", ["../escape", "a/b", "id with space", "bad!", "..", "a.b"])
    def test_unsafe_call_id_rejected(self, tmp_path, bad_id):
        from fastapi import HTTPException

        from src.recordings_api import _validate_safe_recording_path

        with pytest.raises(HTTPException) as exc:
            _validate_safe_recording_path(bad_id, "mixed.wav", tmp_path)
        assert exc.value.status_code == 400
        assert exc.value.detail == "Invalid call_id"

    def test_filename_escaping_rec_dir_rejected(self, tmp_path):
        from fastapi import HTTPException

        from src.recordings_api import _validate_safe_recording_path

        # call_id passes the regex but the filename climbs out of rec_dir.
        with pytest.raises(HTTPException) as exc:
            _validate_safe_recording_path("validid", "../../etc/passwd", tmp_path)
        assert exc.value.status_code == 400
        assert exc.value.detail == "Invalid path"
