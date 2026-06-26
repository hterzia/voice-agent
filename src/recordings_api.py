"""Recordings API — browse and serve call recording WAV files.

Mountable as a standalone router on any FastAPI app. Used by the phone
gateway (port 8090) where call recordings are created.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

log = logging.getLogger(__name__)

_VALID_TRACKS = {"caller", "ai", "mixed"}
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]+$")
# Recordings are mixed/written at 16 kHz mono int16; duration math assumes it.
_EXPECTED_SAMPLE_RATE = 16000


def _validate_safe_recording_path(call_id: str, filename: str, rec_dir: Path) -> Path:
    """Resolve ``rec_dir/call_id/filename`` and guard against path escape.

    Mirrors the per-handler check exactly: reject a ``call_id`` that fails the
    safe-id regex (HTTP 400 "Invalid call_id"), then resolve the path and reject
    any result that escapes ``rec_dir`` (HTTP 400 "Invalid path"). Returns the
    resolved path on success; existence is checked by the caller.
    """
    if not _SAFE_ID_RE.match(call_id):
        raise HTTPException(400, "Invalid call_id")
    resolved = (rec_dir / call_id / filename).resolve()
    if not str(resolved).startswith(str(rec_dir.resolve())):
        raise HTTPException(400, "Invalid path")
    return resolved


def _scan_recording_entry(entry: Path) -> dict | None:
    """Build the listing dict for one recording directory, or None to skip.

    Skips non-directories and names that don't parse into the
    ``timestamp_time_direction_caller`` shape, and directories with no track
    WAVs. Mirrors the original inline loop body exactly.
    """
    if not entry.is_dir():
        return None
    parts = entry.name.split("_")
    if len(parts) < 4:
        return None

    timestamp = f"{parts[0]} {parts[1].replace('-', ':')}"
    direction = parts[2]
    caller_id = "_".join(parts[3:])

    tracks = []
    duration_s = 0.0
    for track_name in ("caller", "ai", "mixed"):
        wav = entry / f"{track_name}.wav"
        if wav.exists():
            tracks.append(track_name)
            if track_name == "mixed":
                size = wav.stat().st_size
                duration_s = max(0, (size - 44)) / (_EXPECTED_SAMPLE_RATE * 2)

    if not tracks:
        return None

    transcript_path = entry / "transcript.json"
    has_transcript = transcript_path.exists()
    turn_count = None
    if has_transcript:
        try:
            transcript = json.loads(transcript_path.read_text())
            turn_count = sum(1 for t in transcript if t.get("role") == "user")
        except Exception:
            log.warning("Failed to parse transcript for %s", entry.name, exc_info=True)

    return {
        "id": entry.name,
        "timestamp": timestamp,
        "direction": direction,
        "caller_id": caller_id,
        "duration_s": round(duration_s, 1),
        "tracks": tracks,
        "has_transcript": has_transcript,
        "turn_count": turn_count,
    }


async def _list_recordings(recording_dir: str) -> list[dict]:
    rec_dir = Path(recording_dir)
    if not rec_dir.is_dir():
        return []

    recordings = []
    for entry in sorted(rec_dir.iterdir(), reverse=True):
        rec = _scan_recording_entry(entry)
        if rec is not None:
            recordings.append(rec)
    return recordings


async def _get_transcript(recording_dir: str, call_id: str):
    rec_dir = Path(recording_dir)
    transcript_path = _validate_safe_recording_path(call_id, "transcript.json", rec_dir)
    if not transcript_path.exists():
        raise HTTPException(404, "Transcript not found")
    return json.loads(transcript_path.read_text())


async def _get_metadata(recording_dir: str, call_id: str):
    rec_dir = Path(recording_dir)
    meta_path = _validate_safe_recording_path(call_id, "metadata.json", rec_dir)
    if not meta_path.exists():
        return {"system_prompt": None}
    return json.loads(meta_path.read_text())


async def _get_recording(recording_dir: str, call_id: str, track: str, download: int):
    if not _SAFE_ID_RE.match(call_id):
        raise HTTPException(400, "Invalid call_id")
    if track not in _VALID_TRACKS:
        raise HTTPException(400, f"Invalid track: must be one of {_VALID_TRACKS}")

    rec_dir = Path(recording_dir)
    wav_path = _validate_safe_recording_path(call_id, f"{track}.wav", rec_dir)
    if not wav_path.exists():
        raise HTTPException(404, "Recording not found")

    disposition = "attachment" if download else "inline"
    filename = f"{call_id}_{track}.wav"
    return FileResponse(
        wav_path,
        media_type="audio/wav",
        headers={"Content-Disposition": f'{disposition}; filename="{filename}"'},
    )


def create_recordings_router(recording_dir: str = "recordings") -> APIRouter:
    """Return a router with /api/recordings endpoints."""
    router = APIRouter(prefix="/api")

    @router.get("/recordings")
    async def list_recordings():
        return await _list_recordings(recording_dir)

    @router.get("/recordings/{call_id}/transcript")
    async def get_transcript(call_id: str):
        return await _get_transcript(recording_dir, call_id)

    @router.get("/recordings/{call_id}/metadata")
    async def get_metadata(call_id: str):
        return await _get_metadata(recording_dir, call_id)

    @router.get("/recordings/{call_id}/{track}")
    async def get_recording(call_id: str, track: str, download: int = 0):
        return await _get_recording(recording_dir, call_id, track, download)

    return router
