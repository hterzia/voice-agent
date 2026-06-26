# Recording Transcript Viewer — Design Spec

## Summary

Add a full-page detail view to the recordings page (`:8090/recordings`) that displays call transcripts in chat-bubble format — the same visual treatment as the operator console's live transcript — with a bottom-fixed audio player for listening.

## User decisions

- **Layout**: Full-page detail view (not expandable cards, not split pane)
- **Audio bar position**: Bottom of screen (thumb-zone on mobile)
- **Header**: Compact single-block — caller ID as title, meta stacked below, direction badge right. ~44px
- **No-transcript state**: Same detail layout with "NO TRANSCRIPT" centered message, audio bar still functional
- **Transcript is hero**: Primary content, fills the screen. Audio playback is a utility, no auto-sync/follow-along needed
- **Mobile-first**: Must work on phones (320-428px), tablets, and desktop

## Architecture

### Navigation flow

```
Recordings List → tap card → Detail View (SPA, no reload) → back arrow → List
```

The list and detail views are both in `recordings.html`. JavaScript toggles visibility with a CSS transition (opacity + translateX, 150ms). List scroll position is saved before entering detail view and restored on back.

Site header (nav bar) is hidden in detail view on mobile to maximize transcript space.

### API changes

**New endpoint** in `src/web/recordings_api.py`:

```
GET /api/recordings/{call_id}/transcript
```

- Returns: JSON response `[{role: "user"|"agent", text: "..."}, ...]`
- Content-Type: `application/json`
- 404 with `{"detail": "Transcript not found"}` if no transcript.json exists
- Same `_SAFE_ID_RE` validation and path traversal protection as existing endpoints

**Modified endpoint**:

```
GET /api/recordings
```

Add two fields to each recording object:
- `has_transcript: boolean` — whether transcript.json exists
- `turn_count: int | null` — number of user messages in the transcript (null if no transcript). A "turn" = one `role: "user"` entry.

### UI changes

All in `src/web/static/recordings.html`.

#### CSS prerequisites

Add to `:root` block (missing from recordings.html but used by transcript styles):
- `--green-lifted: #0e3129` (transcript panel background)
- `--text-faint: rgba(255, 253, 248, 0.15)` (empty state text)

Update viewport meta tag to `viewport-fit=cover` for safe-area-inset support.

#### Detail view layout (mobile-first)

```
+--------------------------------------------------+
| <- +1 (313) 555-0188              [OUT]          |  44px header
|    Apr 1 4:49pm · 42s · 8 turns                  |
+--------------------------------------------------+
|                                                   |
|  CALLER                                           |
|  +-----------------------------------+            |
|  | Hello, I'm calling about my       |            |
|  | appointment.                      |            |
|  +-----------------------------------+            |
|                                                   |
|                                  AGENT            |
|           +-----------------------------------+   |
|           | Hi! I'd be happy to help you with |   |  scrollable
|           | your appointment.                 |   |  transcript
|           +-----------------------------------+   |
|                                                   |
|  CALLER                                           |
|  +-----------------------------------+            |
|  | Can I reschedule to Friday?       |            |
|  +-----------------------------------+            |
|                                                   |
+--------------------------------------------------+
| [  CALLER  ] [   AI   ] [ MIXED ]               |  track tabs
| (o)  [===========----------]  0:15 / 0:42       |  play + seek
+--------------------------------------------------+  + safe area
```

#### Component specs

**Header:**
- Back arrow: `←` character, tappable (44px hit area), returns to list
- Caller ID: VT323, 15px, offwhite — the title
- Meta line: Inter, 10px, text-dim — date, time, duration, turn count
- Direction badge: VT323, 11px, yellow bg at 15% opacity, right-aligned

**Transcript area:**
- Fills space between header and audio bar
- Scrollable with `-webkit-overflow-scrolling: touch` on iOS
- Shows a "Loading..." state while fetching transcript
- Transcript text must be HTML-escaped (use `textContent`, not `innerHTML`) to prevent XSS
- Bubble styling matches operator console:
  - Caller (role=user): blue (#3a86ff) bg, dark green (#0c2c23 / `var(--green)`) text, left-aligned, border-radius `2px 12px 12px 12px`
  - Agent (role=agent): pink (#ff006e) bg, offwhite text, right-aligned, border-radius `12px 2px 12px 12px`
  - Max-width: 85% on mobile, 70% on desktop
- Speaker labels: VT323, 11px, text-dim, above each bubble
- No timestamps per message (data doesn't have them)

**No-transcript empty state:**
- "NO TRANSCRIPT" in VT323, 20px, `var(--text-faint)` (15% opacity)
- Subtitle: "This recording was made before transcript logging was added"
- Audio bar still fully functional below

**Bottom audio bar (~100px including safe area):**
- Track selector: tabs rendered only for tracks that exist (not all recordings have all 3). VT323 font, equal-width flex.
  - Active tab: solid color bg (lime for mixed, blue for caller, pink for AI)
  - Inactive tabs: color at 15% opacity with border
- Play/pause: 36px circle, lime bg, toggles play/pause icon
- Seek bar: styled `<input type="range">` — 4px tall track, filled portion in active track color. Native touch/drag handling.
- Time display: VT323, 13px, text-dim, "0:15 / 0:42" format. Total duration from API `duration_s` field (avoids mobile Safari preload issue). Current time from `audio.currentTime`.
- Track switching preserves playback position: save `currentTime` before changing `src`, restore after `loadedmetadata` event fires
- Padding: includes `env(safe-area-inset-bottom)` for notched phones

#### List view changes

Each recording card in the list gets:
- A right chevron (›) indicating it's tappable
- Turn count from API `turn_count` field (e.g., "8 turns"), shown if available
- Duration always visible
- Tap anywhere on the card opens the detail view

Remove the current inline audio player/waveform from the list cards — audio playback moves to the detail view.

#### Desktop adaptation (>768px)

Same full-page detail view, just wider:
- Transcript bubbles: max-width 70% (narrower relative to page)
- Audio bar: centered, max-width ~600px
- Header: can show full "RECORDING" title alongside caller ID
- Keyboard shortcuts: Escape = back, Space = play/pause

### Files to modify

| File | Change |
|------|--------|
| `src/web/recordings_api.py` | Add transcript endpoint. Add `has_transcript` + `turn_count` to list response |
| `src/web/static/recordings.html` | Add detail view HTML/CSS/JS. Modify list cards. Add bottom audio bar. Add missing CSS vars. Update viewport meta |

### Data flow

1. User opens `:8090/recordings` → list view loads, fetches `GET /api/recordings`
2. Response includes `has_transcript` and `turn_count` per recording
3. User taps a card → JS saves scroll position, hides list (with transition), shows detail view, shows "Loading..."
4. Detail view fetches `GET /api/recordings/{id}/transcript`
   - Success (200): renders transcript bubbles using `textContent` for escaping
   - Not found (404): shows "NO TRANSCRIPT" empty state
5. Audio bar creates `<audio>` element, sets `src` to `GET /api/recordings/{id}/mixed` (or first available track)
6. User taps back → JS hides detail (with transition), restores list scroll position

### What this does NOT include

- No auto-scroll/sync between audio playback and transcript
- No word-level timestamps or highlighting
- No transcript editing or annotation
- No search within transcripts
- No "Transcribe" button for old recordings (can add later)
- No pushState/browser back button handling (operations tool, acceptable tradeoff)
