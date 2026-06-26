# Services Reference

All services, servers, and tools in the voice agent project.

## Quick Reference

| Service | Command | Port | Persistent? |
|---------|---------|------|-------------|
| Model servers (ASR+LLM) | `docker compose up -d` | 8003, 8011 | Yes |
| Voice agent (web) | `python -m src.web` | 8088 | Yes |
| Voice agent (native) | `python -m src.main` | — | Session |
| Phone gateway | `python -m src.telephony` or `docker compose up -d phone-gateway` | 8090 | Yes |
| Kokoro TTS | `python scripts/kokoro_tts_server.py` | 8012 | Manual |
| Qwen3-TTS | `python scripts/qwen3_tts_server.py` | 8013 | Manual |
| Voice lab (web recorder) | `python training/tts/record_web.py` | 8089 | Session |
| Recording CLI (Mac) | `python training/tts/record.py` | — | Session |
| Push-to-talk (Mac) | `python scripts/talk.py --server IP:8088` | — | Session |

## 1. Model Servers (Docker)

Start all:
```bash
docker compose up -d
docker compose logs -f          # watch startup
watch docker compose ps         # wait for healthy
```

Stop all:
```bash
docker compose down
```

Individual services:
```bash
docker compose up -d asr        # ASR only
docker compose up -d llm        # LLM only
docker compose stop asr         # stop one
docker compose restart llm      # restart one
docker compose logs -f asr      # tail logs
```

| Service | Model | Port | GPU | Health Check |
|---------|-------|------|-----|-------------|
| `asr` | Qwen3-ASR-1.7B | 8003 | 0 | `curl -sf http://localhost:8003/health` |
| `llm` | Qwen3-14B-AWQ | 8011 | 0 | `curl -sf http://localhost:8011/health` |

Startup takes 2-3 minutes (model downloads on first run).

## 2. Voice Agent

### Web mode (browser UI)
```bash
python -m src.main --web --port 8088
```
Open `https://<server-ip>:8088` in a browser. Uses WebRTC for audio.

Options:
- `--port PORT` — server port (default: 8080)
- `--host HOST` — bind address (default: 0.0.0.0)
- `--tts {kokoro|qwen3-tts}` — override TTS provider

API endpoints (no WebRTC needed):
```bash
curl -sk https://localhost:8088/api/asr -F audio=@test.wav
curl -sk https://localhost:8088/api/tts -H "Content-Type: application/json" -d '{"text":"Hello"}' -o out.wav
curl -sk https://localhost:8088/api/chat -F audio=@test.wav -F 'history=[]'
curl -sk https://localhost:8088/health
```

### Native mode (mic/speakers)
```bash
python -m src.main
```
Uses local audio devices directly. No browser needed.

### Phone gateway mode
```bash
docker compose up -d phone-gateway
# or manually:
python -m src.main --phone --phone-config config/phone.yaml
```
Answers real phone calls via ADB + rooted Android device.

API endpoints:
```bash
curl -sk https://localhost:8090/health
curl -sk https://localhost:8090/call/status
curl -sk https://localhost:8090/call/result
curl -sk https://localhost:8090/api/recordings
curl -sk https://localhost:8090/api/recordings/{call_id}/transcript
```

Pages:
- `https://<server-ip>:8090/center` — Call center dashboard (list calls, launch live operator view)
- `https://<server-ip>:8090/live/{call_id}` — Live operator console for a specific call

Operator e2e testing:
```bash
python scripts/e2e/test_operator_e2e.py                    # loopback (no phone)
python scripts/e2e/test_phone_e2e.py twilio-operator       # real call via Twilio
```

Stop any mode: `Ctrl+C` (graceful shutdown).

## 3. TTS Servers

These are standalone FastAPI servers for alternative TTS providers. Start whichever you need.

### Kokoro TTS (82M, fast)
```bash
python scripts/kokoro_tts_server.py --port 8012 --device cuda:3
```

### Qwen3-TTS (voice cloning)
```bash
python scripts/qwen3_tts_server.py --port 8013 --device cuda:0 \
  --ref-audio assets/your_voice.wav --ref-text "transcript of that clip"
```

Stop: `Ctrl+C` or `kill $(pgrep -f kokoro_tts_server)` / `kill $(pgrep -f qwen3_tts_server)`

## 4. Recording Tools (Training Data)

### Phone recording (web UI) — the "voice lab"

Standalone FastAPI app; run on the GPU box and record from your phone's browser
over HTTPS on port 8089. Reads sentences from `training/recording_script.md`,
saves 24kHz WAVs to `training/clips/`.
```bash
.venv/bin/python training/tts/record_web.py                 # all sentences
.venv/bin/python training/tts/record_web.py --batches 1,12,5,3
.venv/bin/python training/tts/record_web.py --port 8089
# then open https://<gpu-server-ip>:8089 on your phone (accept the self-signed cert)
```

### Mac recording (CLI)
```bash
pip install sounddevice soundfile numpy   # on Mac

python training/tts/record.py                 # all sentences
python training/tts/record.py --batch 1       # batch 1 only
python training/tts/record.py --start 51      # resume from sentence 51
python training/tts/record.py --redo 14 27    # re-record specific clips
```

Transfer clips to server:
```bash
scp -r training/clips/ hrag@<gpu-server>:/mnt/nvme_fast/workspace/stt/training/clips/
```

## 5. Training Pipeline

After recording clips, run these in order:

```bash
# Install training deps (one-time)
.venv/bin/pip install -e ".[finetune]"
sudo apt install sox libsox-fmt-all

# Preprocess
python training/preprocess.py --ref-clip 1

# Encode audio
python training/prepare_data.py --input training/manifest_train.jsonl --output training/data_train.jsonl
python training/prepare_data.py --input training/manifest_val.jsonl --output training/data_val.jsonl

# Train (LoRA, ~30-60 min)
python training/train.py --train training/data_train.jsonl --val training/data_val.jsonl --speaker hrag

# Test
python training/infer.py --checkpoint training/output/checkpoint-epoch-9 --speaker hrag --text "Hello world"

# Evaluate
python training/evaluate.py --checkpoint training/output/checkpoint-epoch-9 --speaker hrag --val training/data_val.jsonl
```

See `training/README.md` for full details.

## 6. Test & Debug Tools

```bash
# Unit tests
pytest tests/ -v

# E2E pipeline test (needs model servers)
python scripts/e2e/test_pipeline_e2e.py

# E2E WebUI test (needs app + model servers)
python scripts/e2e/test_webui_e2e.py                    # monitor mode
python scripts/e2e/test_webui_e2e.py --autonomous       # auto conversation

# Audio device check
python scripts/e2e/test_audio.py

# Push-to-talk from Mac
python scripts/talk.py --server <gpu-ip>:8088

# Audio quality analysis
python scripts/analyze_audio.py /path/to/audio.wav --save /tmp/analysis.png
```

## 7. Port Map

| Port | Service | Protocol | Routes |
|------|---------|----------|--------|
| 8003 | ASR — Qwen3-ASR-1.7B (vLLM) | HTTP | `/health`, `/v1/completions` |
| 8012 | LLM — Gemma 4 E4B (vLLM, phone brain) | HTTP | `/health`, `/v1/chat/completions` |
| 8013 | TTS — Qwen3-TTS + LoRA (custom server) | HTTP | `/health`, `/synthesize` |
| 8014 | TTS-stock — Qwen3-TTS built-in voices | HTTP | `/health`, `/synthesize` |
| 8088 | Orb — Voice Agent (web UI + API) | HTTPS/WSS/WebRTC | `/`, `/api/asr`, `/api/tts`, `/api/chat`, `/ws`, `/rtc/offer` |
| 8090 | Phone Gateway (calls + operator + recordings) | HTTPS/WS | `/center`, `/live/{id}`, `/call`, `/hangup`, `/ws/operator`, `/api/recordings/*` |

## 8. Configuration Files

| File | What it configures |
|------|-------------------|
| `config/settings.yaml` | Single unified config: audio, VAD, interruption, model servers (ASR/LLM/TTS), phone gateway |
| `config/twilio.yaml` | Twilio benchmark credentials (read by `src/benchmark/twilio_config.py`) |
| `training/config/train_config.yaml` | Fine-tuning hyperparameters |
| `docker-compose.yml` | Container definitions for all services |
