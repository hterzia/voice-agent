# Recording Transcript Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a full-page transcript detail view to the recordings page at :8090/recordings, with a bottom audio bar.

**Architecture:** SPA-style list/detail toggle in recordings.html. New transcript API endpoint in recordings_api.py. Transcript bubble CSS copied from operator console. Audio bar at bottom with track switching.

**Tech Stack:** FastAPI (Python API), vanilla HTML/CSS/JS (no framework), existing project design system (VT323/Inter fonts, green/lime/pink/blue palette)

**Spec:** `docs/superpowers/specs/2026-04-01-recording-transcript-viewer-design.md`

---

### Task 1: Add transcript API endpoint + update list response

**Files:**
- Modify: `src/web/recordings_api.py`
- Test: `tests/test_recordings_api.py` (create)

- [ ] **Step 1: Write failing tests**

Create `tests/test_recordings_api.py`:

```python
import json
import pytest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from fastapi import FastAPI

from src.web.recordings_api import create_recordings_router


@pytest.fixture
def app_with_recordings(tmp_path):
    """Create a test app with a fake recordings directory."""
    # Recording with transcript
    rec_dir = tmp_path / "2026-04-01_16-49-50_inbound_unknown"
    rec_dir.mkdir()
    (rec_dir / "mixed.wav").write_bytes(b"\x00" * (44 + 16000 * 2 * 10))  # 10s
    (rec_dir / "caller.wav").write_bytes(b"\x00" * 100)
    (rec_dir / "ai.wav").write_bytes(b"\x00" * 100)
    (rec_dir / "transcript.json").write_text(json.dumps([
        {"role": "user", "text": "Hello"},
        {"role": "agent", "text": "Hi there"},
        {"role": "user", "text": "How are you"},
        {"role": "agent", "text": "Good thanks"},
    ]))

    # Recording without transcript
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
    assert with_transcript["turn_count"] == 2  # 2 user messages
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
    resp = client.get("/api/recordings/../etc/passwd/transcript")
    assert resp.status_code == 400


def test_get_transcript_nonexistent_recording(app_with_recordings):
    client, _ = app_with_recordings
    resp = client.get("/api/recordings/does-not-exist/transcript")
    assert resp.status_code == 404
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_recordings_api.py -v`
Expected: FAIL — `has_transcript` not in response, `/transcript` endpoint doesn't exist

- [ ] **Step 3: Implement API changes**

Modify `src/web/recordings_api.py`:

1. In `list_recordings()`, after building the tracks list, add:
   ```python
   transcript_path = entry / "transcript.json"
   has_transcript = transcript_path.exists()
   turn_count = None
   if has_transcript:
       try:
           transcript = json.loads(transcript_path.read_text())
           turn_count = sum(1 for t in transcript if t.get("role") == "user")
       except Exception:
           pass
   ```
   Add to the recording dict: `"has_transcript": has_transcript, "turn_count": turn_count`

2. Add `import json` at top.

3. Add new endpoint after `get_recording`:
   ```python
   @router.get("/recordings/{call_id}/transcript")
   async def get_transcript(call_id: str):
       if not _SAFE_ID_RE.match(call_id):
           raise HTTPException(400, "Invalid call_id")
       rec_dir = Path(recording_dir)
       transcript_path = (rec_dir / call_id / "transcript.json").resolve()
       if not str(transcript_path).startswith(str(rec_dir.resolve())):
           raise HTTPException(400, "Invalid path")
       if not transcript_path.exists():
           raise HTTPException(404, "Transcript not found")
       return json.loads(transcript_path.read_text())
   ```

   **IMPORTANT:** The transcript endpoint must be defined BEFORE the `get_recording` endpoint with the `{call_id}/{track}` path, otherwise FastAPI will match "transcript" as a `{track}` parameter. Reorder the endpoints so `/recordings/{call_id}/transcript` comes before `/recordings/{call_id}/{track}`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_recordings_api.py -v`
Expected: all 5 PASS

- [ ] **Step 5: Run full test suite**

Run: `pytest tests/ -q`
Expected: 590+ passed

- [ ] **Step 6: Commit**

```bash
git add src/web/recordings_api.py tests/test_recordings_api.py
git commit -m "feat(recordings): add transcript API endpoint + turn_count in list"
```

---

### Task 2: Rewrite recordings.html with detail view

**Files:**
- Modify: `src/web/static/recordings.html` (complete rewrite)

This is the bulk of the work. The page needs:
- Updated CSS vars (`--green-lifted`, `--text-faint`)
- Updated viewport meta (`viewport-fit=cover`)
- List view: simplified cards with chevron, turn count, no inline waveform/player
- Detail view: header + transcript bubbles + bottom audio bar
- JS: list/detail toggle, transcript fetch/render, audio player with track switching

- [ ] **Step 1: Rewrite the full recordings.html**

Key implementation details:

**HTML structure:**
```html
<div id="listView">
  <header>...</header>
  <div class="page">
    <div class="list-header">...</div>
    <div id="recList"></div>
  </div>
</div>

<div id="detailView" style="display:none">
  <div class="detail-header">
    <div class="back-btn" onclick="showList()">←</div>
    <div class="detail-meta">
      <div class="detail-title" id="detailTitle"></div>
      <div class="detail-sub" id="detailSub"></div>
    </div>
    <div class="detail-badge" id="detailBadge"></div>
  </div>
  <div class="transcript-area" id="transcriptArea"></div>
  <div class="audio-bar">
    <div class="track-tabs" id="trackTabs"></div>
    <div class="playback-row">
      <button class="play-btn" id="playBtn" onclick="togglePlay()">▶</button>
      <input type="range" class="seek-bar" id="seekBar" min="0" max="100" value="0">
      <span class="time-display" id="timeDisplay">0:00 / 0:00</span>
    </div>
  </div>
  <audio id="audioEl" preload="none"></audio>
</div>
```

**CSS additions for detail view:**
- `.detail-header` — 44px flex row, back arrow + meta + badge
- `.transcript-area` — flex:1, overflow-y auto, padding 16px 12px, background `var(--green-lifted)`
- `.msg-group`, `.msg-bubble` — copy from operator.html (blue/pink bubbles, border-radius 2/12/12/12 and 12/2/12/12)
- `.audio-bar` — fixed bottom, track tabs + play/seek/time row
- `.track-tab` — flex:1, VT323 font, active/inactive states
- `.seek-bar` — styled `<input type="range">`, 4px track
- `.no-transcript` — centered empty state
- Mobile media query: hide site header in detail view, safe-area padding on audio bar

**JS functions:**
- `showDetail(rec)` — saves scroll position, hides list, shows detail, fetches transcript, sets up audio
- `showList()` — hides detail, shows list, restores scroll position, pauses audio
- `renderTranscript(messages)` — creates bubble DOM using `textContent` (XSS safe)
- `togglePlay()` — play/pause toggle
- `switchTrack(track)` — saves currentTime, changes audio src, restores position after loadedmetadata
- `updateSeek()` — requestAnimationFrame loop for seek bar + time display
- `fmtTime(seconds)` — "M:SS" formatter
- Keyboard: Escape = back, Space = play/pause (in detail view)

**List card changes:**
- Remove waveform canvas, progress bar, inline audio controls
- Add chevron (›) and turn count
- Entire card tappable via onclick="showDetail(rec)"

- [ ] **Step 2: Test manually**

Open `http://<server>:8090/recordings` on phone and desktop:
1. List loads with cards showing turn counts
2. Tap a card → detail view slides in
3. Transcript renders with blue/pink bubbles
4. Audio bar: tap play, seek works, track switching preserves position
5. Back arrow returns to list at same scroll position
6. Test a recording without transcript → "NO TRANSCRIPT" state
7. Test on mobile: site header hidden, audio bar has safe area padding

- [ ] **Step 3: Commit**

```bash
git add src/web/static/recordings.html
git commit -m "feat(recordings): full-page transcript detail view with bottom audio bar"
```

---

### Task 3: Rebuild Docker container and verify

**Files:** None (deployment)

- [ ] **Step 1: Run unit tests**

Run: `pytest tests/ -q`
Expected: 590+ passed (including new recordings API tests)

- [ ] **Step 2: Rebuild phone gateway container**

```bash
docker compose build phone-gateway && docker compose up -d phone-gateway
```

- [ ] **Step 3: Verify endpoints**

```bash
# List with has_transcript + turn_count
curl -s http://localhost:8090/api/recordings | python -m json.tool | head -20

# Transcript endpoint
curl -s http://localhost:8090/api/recordings/<a-recording-with-transcript>/transcript | python -m json.tool

# Recordings page loads
curl -s -o /dev/null -w "%{http_code}" http://localhost:8090/recordings
```

- [ ] **Step 4: Test on mobile device**

Open `http://<server>:8090/recordings` on phone. Verify:
- List cards show turn count and chevron
- Tapping opens full-page detail with transcript
- Audio bar plays at bottom
- Track switching works
- Back returns to list
- Everything readable and tappable on small screen

- [ ] **Step 5: Commit (if any fixes needed)**
