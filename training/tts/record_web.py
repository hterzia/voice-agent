#!/usr/bin/env python3
"""Web-based recording tool for Qwen3-TTS training data.

Runs on the GPU server, access from your phone over HTTPS.
Captures raw PCM at the device's native rate, resamples to 24kHz server-side.

Usage:
    python training/record_web.py                          # all sentences
    python training/record_web.py --batches 1,12,5,3       # specific batches
    python training/record_web.py --port 8089              # custom port

Then open https://<gpu-server-ip>:8089 on your phone.
Accept the self-signed cert warning.
"""

import argparse
import json
import os
import re
import subprocess
import threading
import wave
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

# Pure helpers were extracted into focused modules to keep this file to the
# FastAPI app + route handlers. They are re-imported (and re-exported via
# __all__) here so the routes — and the test suite, which imports them via
# `training.record_web` (shim → training.tts.record_web) — keep working.
from training.tts.audio_utils import (
    SAMPLE_RATE,
    decode_wav_bytes,
    parse_script,
    resample,
    save_wav,
    trim_silence,
)
from training.tts.text_norm import _compute_cer, _int_to_words, _normalize_for_cer
from training.tts.training_job import build_training_manifests, select_training_gpu
from training.tts.voice_analysis import (
    VOICE_LORA_ACCENTS,
    VOICE_REAL_ACCENT,
    VOICE_WAVEFORM_BUCKETS,
    VOICE_ZEROSHOT_ACCENT,
    _accent_for_samples,
    _analyze_clip_quality,
    _compute_waveform,
    _voice_sort_key,
    rank_reference_candidates,
    score_reference_text,
)

# Re-export the moved helpers so existing import paths (and tests) keep working.
__all__ = [
    "SAMPLE_RATE",
    "VOICE_LORA_ACCENTS",
    "VOICE_REAL_ACCENT",
    "VOICE_WAVEFORM_BUCKETS",
    "VOICE_ZEROSHOT_ACCENT",
    "_accent_for_samples",
    "_analyze_clip_quality",
    "_compute_cer",
    "_compute_waveform",
    "_int_to_words",
    "_normalize_for_cer",
    "_voice_sort_key",
    "build_training_manifests",
    "decode_wav_bytes",
    "parse_script",
    "rank_reference_candidates",
    "resample",
    "save_wav",
    "score_reference_text",
    "select_training_gpu",
    "trim_silence",
]

TRAINING_DIR = Path(__file__).parent.parent
CLIPS_DIR = TRAINING_DIR / "clips"
SCRIPT_FILE = TRAINING_DIR / "recording_script.md"
REF_CLIP_FILE = TRAINING_DIR / "ref_clip.json"
OUTPUT_DIR = TRAINING_DIR / "output"
STATUS_FILE = OUTPUT_DIR / "status.json"
VOICE_SAMPLES_DIR = TRAINING_DIR / "voice_samples"
VOICE_MANIFEST_FILE = VOICE_SAMPLES_DIR / "manifest.json"
ASR_URL = "https://localhost:8088/api/asr"

app = FastAPI()

# ── Global state for preprocess and training jobs ──
preprocess_state = {
    "status": "idle",  # idle | running | complete
    "progress": 0,
    "total": 0,
    "verified": [],
    "flagged": [],
    "error": None,
}

training_process = None  # subprocess.Popen

# Parsed at startup
ALL_SENTENCES = {}
ACTIVE_SENTENCES = []

_initialized = False


def init_app(batches: list[int] | None = None) -> FastAPI:
    """Initialize the recording app and return it (for sub-app mounting).

    Call this before mounting as a sub-application so that sentences are loaded.
    """
    global ACTIVE_SENTENCES, _initialized
    if _initialized:
        return app

    all_sentences = parse_script(SCRIPT_FILE) if SCRIPT_FILE.exists() else []
    if batches:
        batch_set = set(batches)
        ACTIVE_SENTENCES = [s for s in all_sentences if s["batch_num"] in batch_set]
    else:
        ACTIVE_SENTENCES = all_sentences

    _initialized = True
    return app


@app.get("/", response_class=HTMLResponse)
async def index():
    return RECORDING_HTML


@app.get("/api/sentences")
async def get_sentences():
    recorded = set()
    if CLIPS_DIR.exists():
        for f in CLIPS_DIR.glob("clip_*.wav"):
            m = re.match(r"clip_(\d+)\.wav", f.name)
            if m:
                recorded.add(int(m.group(1)))

    result = []
    for s in ACTIVE_SENTENCES:
        result.append({**s, "recorded": s["num"] in recorded})
    return result


@app.get("/api/progress")
async def get_progress():
    recorded = []
    if CLIPS_DIR.exists():
        for f in sorted(CLIPS_DIR.glob("clip_*.wav")):
            m = re.match(r"clip_(\d+)\.wav", f.name)
            if m:
                recorded.append(int(m.group(1)))

    total_active = len(ACTIVE_SENTENCES)
    active_nums = {s["num"] for s in ACTIVE_SENTENCES}
    done = len([n for n in recorded if n in active_nums])
    return {"recorded": recorded, "total": total_active, "done": done}


def _process_and_save_clip(data: bytes, num: int) -> dict:
    """Shared audio processing: decode → resample → trim → save.

    Returns dict with ok, duration, file on success, or error on failure.
    """
    if len(data) < 44:
        return {"error": "empty audio"}

    audio, orig_sr = decode_wav_bytes(data)
    if len(audio) < 100:
        return {"error": "too short"}

    audio = resample(audio, orig_sr, SAMPLE_RATE)
    audio = trim_silence(audio, SAMPLE_RATE)

    duration = len(audio) / SAMPLE_RATE
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    path = CLIPS_DIR / f"clip_{num:04d}.wav"
    save_wav(path, audio, SAMPLE_RATE)

    return {"ok": True, "duration": round(duration, 1), "file": path.name}


@app.post("/api/clips/{num}")
async def save_clip(num: int, request: Request):
    data = await request.body()
    result = _process_and_save_clip(data, num)
    if "error" in result:
        return JSONResponse(result, status_code=400)
    return result


@app.get("/api/clips/{num}")
async def get_clip(num: int):
    path = CLIPS_DIR / f"clip_{num:04d}.wav"
    if not path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path, media_type="audio/wav")


@app.delete("/api/clips/{num}")
async def delete_clip(num: int):
    path = CLIPS_DIR / f"clip_{num:04d}.wav"
    if path.exists():
        path.unlink()
    return {"ok": True}


@app.get("/api/recorded-clips")
async def get_recorded_clips():
    """Return all recorded clips with metadata."""
    clips = []
    if not CLIPS_DIR.exists():
        return clips

    # Build lookup from ACTIVE_SENTENCES
    sentence_map = {s["num"]: s for s in ACTIVE_SENTENCES}

    # Read current reference
    ref_num = None
    if REF_CLIP_FILE.exists():
        try:
            ref_data = json.loads(REF_CLIP_FILE.read_text())
            ref_num = ref_data.get("clip_num")
        except (json.JSONDecodeError, OSError):
            pass

    for f in sorted(CLIPS_DIR.glob("clip_*.wav")):
        m = re.match(r"clip_(\d+)\.wav", f.name)
        if not m:
            continue
        num = int(m.group(1))

        # Get duration from WAV header
        try:
            with wave.open(str(f), "rb") as wf:
                frames = wf.getnframes()
                sr = wf.getframerate()
                duration = round(frames / sr, 1) if sr > 0 else 0.0
        except Exception:
            duration = 0.0

        info = sentence_map.get(num, {})
        clips.append(
            {
                "num": num,
                "text": info.get("text", f"Clip {num}"),
                "duration": duration,
                "batch": info.get("batch", ""),
                "is_ref": num == ref_num,
            }
        )

    return clips


REF_PROMPT = (
    "The morning light filtered through the window as I sat down "
    "with my coffee and opened my laptop to start the day."
)
REF_CUSTOM_NUM = 0  # Reserved clip number for dedicated reference


@app.post("/api/ref-clip/custom")
async def save_custom_ref(request: Request):
    """Save a dedicated reference recording (clip_0000.wav)."""
    data = await request.body()
    result = _process_and_save_clip(data, REF_CUSTOM_NUM)
    if "error" in result:
        return JSONResponse(result, status_code=400)

    REF_CLIP_FILE.write_text(json.dumps({"clip_num": REF_CUSTOM_NUM}))
    result["clip_num"] = REF_CUSTOM_NUM
    return result


@app.post("/api/ref-clip/{num}")
async def set_ref_clip(num: int):
    """Set the reference clip."""
    path = CLIPS_DIR / f"clip_{num:04d}.wav"
    if not path.exists():
        return JSONResponse({"error": "clip not found"}, status_code=404)
    REF_CLIP_FILE.write_text(json.dumps({"clip_num": num}))
    return {"ok": True, "clip_num": num}


@app.get("/api/ref-prompt")
async def get_ref_prompt():
    """Return the dedicated reference recording prompt."""
    return {"text": REF_PROMPT}


@app.get("/api/ref-clip")
async def get_ref_clip():
    """Get current reference clip."""
    if REF_CLIP_FILE.exists():
        try:
            data = json.loads(REF_CLIP_FILE.read_text())
            return {"clip_num": data.get("clip_num")}
        except (json.JSONDecodeError, OSError):
            pass
    return {"clip_num": None}


# ── Preprocess (ASR verification) ──


def _run_preprocess(entries, asr_url, cer_threshold):
    """Background thread: run ASR on all clips and update preprocess_state."""
    import httpx

    preprocess_state["status"] = "running"
    preprocess_state["total"] = len(entries)
    preprocess_state["progress"] = 0
    preprocess_state["verified"] = []
    preprocess_state["flagged"] = []
    preprocess_state["error"] = None

    for i, entry in enumerate(entries):
        try:
            with open(entry["audio"], "rb") as f:
                resp = httpx.post(
                    asr_url,
                    files={"audio": ("clip.wav", f, "audio/wav")},
                    timeout=30.0,
                    verify=False,
                )
            if resp.status_code == 200:
                transcript = resp.json().get("transcript", "")
                cer = _compute_cer(entry["text"], transcript)
                entry["asr_transcript"] = transcript
                entry["cer"] = round(cer, 4)

                if cer > cer_threshold:
                    preprocess_state["flagged"].append(entry)
                else:
                    preprocess_state["verified"].append(entry)
            else:
                preprocess_state["verified"].append(entry)
        except Exception:
            preprocess_state["verified"].append(entry)

        preprocess_state["progress"] = i + 1

    preprocess_state["status"] = "complete"


@app.post("/api/preprocess")
async def start_preprocess(request: Request):
    """Start ASR verification of all recorded clips."""
    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    cer_threshold = body.get("cer_threshold", 0.15)
    asr_url = body.get("asr_url", ASR_URL)

    if preprocess_state["status"] == "running":
        return JSONResponse({"error": "already running"}, status_code=409)

    # Build entries from recorded clips
    sentence_map = {s["num"]: s for s in ACTIVE_SENTENCES}
    entries = []
    if CLIPS_DIR.exists():
        for f in sorted(CLIPS_DIR.glob("clip_*.wav")):
            m = re.match(r"clip_(\d+)\.wav", f.name)
            if not m:
                continue
            num = int(m.group(1))
            info = sentence_map.get(num)
            if not info:
                continue
            try:
                with wave.open(str(f), "rb") as wf:
                    dur = round(wf.getnframes() / wf.getframerate(), 2)
            except Exception:
                dur = 0.0
            entries.append(
                {
                    "audio": str(f.resolve()),
                    "text": info["text"],
                    "clip_num": num,
                    "batch": info["batch"],
                    "duration": dur,
                }
            )

    if not entries:
        return JSONResponse({"error": "no clips found"}, status_code=400)

    thread = threading.Thread(
        target=_run_preprocess, args=(entries, asr_url, cer_threshold), daemon=True
    )
    thread.start()
    return {"ok": True, "total": len(entries)}


@app.get("/api/preprocess/status")
async def get_preprocess_status():
    return preprocess_state


@app.post("/api/preprocess/reverify/{num}")
async def reverify_clip(num: int):
    """Re-verify a single clip after re-recording."""
    import httpx

    path = CLIPS_DIR / f"clip_{num:04d}.wav"
    if not path.exists():
        return JSONResponse({"error": "clip not found"}, status_code=404)

    sentence_map = {s["num"]: s for s in ACTIVE_SENTENCES}
    info = sentence_map.get(num)
    if not info:
        return JSONResponse({"error": "sentence not found"}, status_code=404)

    try:
        with open(str(path), "rb") as f:
            resp = httpx.post(
                ASR_URL,
                files={"audio": ("clip.wav", f, "audio/wav")},
                timeout=30.0,
                verify=False,
            )
        transcript = resp.json().get("transcript", "") if resp.status_code == 200 else ""
        cer = _compute_cer(info["text"], transcript)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

    try:
        with wave.open(str(path), "rb") as wf:
            dur = round(wf.getnframes() / wf.getframerate(), 2)
    except Exception:
        dur = 0.0

    entry = {
        "audio": str(path.resolve()),
        "text": info["text"],
        "clip_num": num,
        "batch": info["batch"],
        "duration": dur,
        "asr_transcript": transcript,
        "cer": round(cer, 4),
    }

    # Update preprocess_state: remove from flagged, add to verified or re-flag
    preprocess_state["flagged"] = [e for e in preprocess_state["flagged"] if e["clip_num"] != num]
    preprocess_state["verified"] = [e for e in preprocess_state["verified"] if e["clip_num"] != num]

    if cer > 0.15:
        preprocess_state["flagged"].append(entry)
    else:
        preprocess_state["verified"].append(entry)

    return {"ok": True, "cer": round(cer, 4), "transcript": transcript, "passed": cer <= 0.15}


# ── Reference recommendation ──


@app.get("/api/recommend-ref")
async def recommend_ref():
    """Analyze verified clips and recommend top 3 for reference audio."""
    # Use verified clips from preprocess, or all clips if preprocess hasn't run
    if preprocess_state["verified"]:
        candidates = preprocess_state["verified"]
    else:
        sentence_map = {s["num"]: s for s in ACTIVE_SENTENCES}
        candidates = []
        if CLIPS_DIR.exists():
            for f in sorted(CLIPS_DIR.glob("clip_*.wav")):
                m = re.match(r"clip_(\d+)\.wav", f.name)
                if not m:
                    continue
                num = int(m.group(1))
                info = sentence_map.get(num)
                if info:
                    candidates.append(
                        {"clip_num": num, "text": info["text"], "audio": str(f.resolve())}
                    )

    top3, ref_prompt = rank_reference_candidates(candidates, CLIPS_DIR, _analyze_clip_quality)
    return {"recommendations": top3, "ref_prompt": ref_prompt}


# ── Training ──


@app.post("/api/train/start")
async def start_training(request: Request):
    """Start the full training pipeline (prepare_data → train)."""
    global training_process

    if training_process and training_process.poll() is None:
        return JSONResponse({"error": "training already running"}, status_code=409)

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    speaker = body.get("speaker", "hrag")
    epochs = body.get("epochs", 10)

    # Write manifests from preprocess results
    verified = preprocess_state.get("verified", [])
    if not verified:
        return JSONResponse({"error": "no verified clips — run preprocess first"}, status_code=400)

    # Get ref clip
    ref_num = None
    if REF_CLIP_FILE.exists():
        try:
            ref_num = json.loads(REF_CLIP_FILE.read_text()).get("clip_num")
        except Exception:
            pass
    if ref_num is None:
        return JSONResponse({"error": "no reference clip selected"}, status_code=400)

    # Build manifests (ref excluded, deterministic 90/10 split) and write them.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_jsonl, val_jsonl = build_training_manifests(verified, ref_num, CLIPS_DIR, TRAINING_DIR)
    train_samples = sum(1 for _ in open(train_jsonl))
    val_samples = sum(1 for _ in open(val_jsonl))

    # Write initial status
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATUS_FILE, "w") as f:
        json.dump({"status": "preparing", "message": "Writing manifests...", "progress_pct": 0}, f)

    # Launch pipeline in background thread
    def run_pipeline():
        global training_process
        venv_python = str(Path(__file__).parent.parent.parent / ".venv" / "bin" / "python")

        # Pick the GPU with the most free memory (avoid GPU 0 which runs ASR/LLM)
        train_env = os.environ.copy()
        train_env["CUDA_VISIBLE_DEVICES"] = select_training_gpu()

        try:
            # Phase 1: encode train
            with open(STATUS_FILE, "w") as f:
                json.dump(
                    {
                        "status": "encoding",
                        "message": "Encoding training audio...",
                        "progress_pct": 5,
                    },
                    f,
                )

            data_train = str(TRAINING_DIR / "data_train.jsonl")
            data_val = str(TRAINING_DIR / "data_val.jsonl")

            r = subprocess.run(
                [
                    venv_python,
                    str(TRAINING_DIR / "prepare_data.py"),
                    "--input",
                    str(train_jsonl),
                    "--output",
                    data_train,
                ],
                capture_output=True,
                text=True,
                timeout=600,
                env=train_env,
            )
            if r.returncode != 0:
                with open(STATUS_FILE, "w") as f:
                    json.dump(
                        {"status": "error", "message": f"Encoding train failed: {r.stderr[:500]}"},
                        f,
                    )
                return

            # Phase 2: encode val
            with open(STATUS_FILE, "w") as f:
                json.dump(
                    {
                        "status": "encoding",
                        "message": "Encoding validation audio...",
                        "progress_pct": 15,
                    },
                    f,
                )

            r = subprocess.run(
                [
                    venv_python,
                    str(TRAINING_DIR / "prepare_data.py"),
                    "--input",
                    str(val_jsonl),
                    "--output",
                    data_val,
                ],
                capture_output=True,
                text=True,
                timeout=600,
                env=train_env,
            )
            if r.returncode != 0:
                with open(STATUS_FILE, "w") as f:
                    json.dump(
                        {"status": "error", "message": f"Encoding val failed: {r.stderr[:500]}"}, f
                    )
                return

            # Phase 3: train
            with open(STATUS_FILE, "w") as f:
                json.dump(
                    {"status": "training", "message": "Starting training...", "progress_pct": 20}, f
                )

            training_process = subprocess.Popen(
                [
                    venv_python,
                    str(TRAINING_DIR / "train.py"),
                    "--train",
                    data_train,
                    "--val",
                    data_val,
                    "--speaker",
                    speaker,
                    "--epochs",
                    str(epochs),
                    "--output",
                    str(OUTPUT_DIR),
                    "--status-file",
                    str(STATUS_FILE),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=train_env,
            )
            stdout, _ = training_process.communicate()

            if training_process.returncode != 0:
                # Extract last meaningful lines from output
                lines = [line for line in (stdout or "").strip().splitlines() if line.strip()]
                tail = "\n".join(lines[-10:]) if lines else "No output captured"
                with open(STATUS_FILE, "w") as f:
                    json.dump({"status": "error", "message": tail[:1000]}, f)

        except Exception as e:
            with open(STATUS_FILE, "w") as f:
                json.dump({"status": "error", "message": str(e)[:500]}, f)

    thread = threading.Thread(target=run_pipeline, daemon=True)
    thread.start()

    return {"ok": True, "train_samples": train_samples, "val_samples": val_samples}


@app.get("/api/train/status")
async def get_training_status():
    """Read current training status."""
    if STATUS_FILE.exists():
        try:
            return json.loads(STATUS_FILE.read_text())
        except Exception:
            pass
    return {"status": "idle", "message": "No training in progress"}


# ── Voice Compare (LoRA scale sweep listening tool) ──


@app.get("/api/voice-samples")
async def get_voice_samples(request: Request):
    """Read the voice-scale-sweep manifest and enrich each sample.

    Adds `audioUrl` (path-aware), `accent` (color-cycle rule) and `waveform`
    (~24 amplitude buckets). Returns the empty-state shape if the manifest is
    missing so the page can render its empty screen.
    """
    if not VOICE_MANIFEST_FILE.exists():
        return {"target": None, "samples": []}

    try:
        manifest = json.loads(VOICE_MANIFEST_FILE.read_text())
    except Exception:
        return {"target": None, "samples": []}

    raw_samples = manifest.get("samples", []) or []

    # Path-aware base so audio URLs work whether mounted at / or /recording/.
    api_base = request.url.path.rstrip("/")
    if api_base.endswith("/api/voice-samples"):
        api_base = api_base[: -len("/api/voice-samples")]

    samples = []
    for raw in raw_samples:
        s = dict(raw)
        fname = s.get("file")
        if fname:
            s["audioUrl"] = f"{api_base}/voice-samples/{fname}"
            s["waveform"] = _compute_waveform(VOICE_SAMPLES_DIR / fname)
        else:
            s["audioUrl"] = None
            s["waveform"] = []
        if "id" not in s:
            s["id"] = fname or s.get("label", "")
        samples.append(s)

    _accent_for_samples(samples)
    samples.sort(key=_voice_sort_key)

    return {"target": manifest.get("target"), "samples": samples}


@app.get("/voice-samples/{filename}")
async def get_voice_sample_file(filename: str):
    """Serve a voice-sample WAV (path-traversal guarded)."""
    if not re.fullmatch(r"[\w.-]+\.wav", filename):
        return JSONResponse({"error": "invalid filename"}, status_code=400)
    path = VOICE_SAMPLES_DIR / filename
    if not path.exists() or not path.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path, media_type="audio/wav")


RECORDING_HTML = (Path(__file__).parent / "templates" / "record_web.html").read_text(
    encoding="utf-8"
)


def main():
    global ACTIVE_SENTENCES

    parser = argparse.ArgumentParser(description="Web recorder for TTS training")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument(
        "--batches",
        type=str,
        default=None,
        help="Comma-separated batch numbers (e.g., 1,12,5,3)",
    )
    parser.add_argument(
        "--cert",
        type=str,
        default=str(Path(__file__).parent.parent.parent / "certs" / "cert.pem"),
    )
    parser.add_argument(
        "--key",
        type=str,
        default=str(Path(__file__).parent.parent.parent / "certs" / "key.pem"),
    )
    args = parser.parse_args()

    all_sentences = parse_script(SCRIPT_FILE)

    if args.batches:
        batch_nums = {int(b.strip()) for b in args.batches.split(",")}
        ACTIVE_SENTENCES = [s for s in all_sentences if s["batch_num"] in batch_nums]
    else:
        ACTIVE_SENTENCES = all_sentences

    print(f"Loaded {len(ACTIVE_SENTENCES)} sentences")
    print(f"Recording to {CLIPS_DIR}/")
    print(f"\nOpen https://<your-ip>:{args.port} on your phone")
    print("Accept the self-signed cert warning.\n")

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ssl_keyfile=args.key,
        ssl_certfile=args.cert,
    )


if __name__ == "__main__":
    main()
