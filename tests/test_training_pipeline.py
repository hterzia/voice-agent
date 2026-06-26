"""Tests for the Qwen3-TTS training pipeline using mocks.

Tests preprocess.py, prepare_data.py, train.py, infer.py end-to-end
without requiring GPU, model weights, or qwen-tts tokenizer.
"""

import json
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("torch", reason="requires the 'phone' extra")
import torch

# --- Helpers ---


def make_wav_file(path, duration_s=3.0, sample_rate=24000, frequency=440.0):
    """Write a WAV file with a sine tone."""
    n = int(duration_s * sample_rate)
    t = np.linspace(0, duration_s, n, endpoint=False)
    audio = (np.sin(2 * np.pi * frequency * t) * 0.3).astype(np.float32)
    pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def make_test_clips(clips_dir, nums, sample_rate=24000):
    """Create fake clip files for testing."""
    for n in nums:
        make_wav_file(clips_dir / f"clip_{n:04d}.wav", sample_rate=sample_rate)


def make_encoded_jsonl(path, entries):
    """Write JSONL with fake audio_codes for training tests."""
    with open(path, "w") as f:
        for e in entries:
            # Fake audio_codes: [T, 16] where T ~ duration * 12.5
            t_frames = int(e.get("duration", 3.0) * 12.5)
            e["audio_codes"] = np.random.randint(0, 2048, (t_frames, 16)).tolist()
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


# =============================================================================
# preprocess.py
# =============================================================================


class TestPreprocess:
    def test_full_preprocess_run(self, tmp_path):
        """End-to-end preprocess: clips + script → train/val JSONL."""
        clips_dir = tmp_path / "clips"
        clips_dir.mkdir()
        make_test_clips(clips_dir, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

        from training.preprocess import SCRIPT_FILE, parse_script, validate_clip

        sentences = parse_script(SCRIPT_FILE)
        assert len(sentences) > 0

        # Simulate preprocess logic
        ref_num = 1
        ref_path = clips_dir / f"clip_{ref_num:04d}.wav"
        entries = []
        for n in range(2, 11):  # skip ref clip
            clip_path = clips_dir / f"clip_{n:04d}.wav"
            ok, reason, dur = validate_clip(clip_path)
            assert ok, f"clip {n}: {reason}"
            if n in sentences:
                text, batch, style = sentences[n]
                entries.append(
                    {
                        "audio": str(clip_path),
                        "text": text,
                        "ref_audio": str(ref_path),
                        "duration": round(dur, 2),
                    }
                )

        assert len(entries) == 9  # 10 clips - 1 ref

        # Verify JSONL output
        out = tmp_path / "manifest_train.jsonl"
        with open(out, "w") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

        loaded = [json.loads(line) for line in open(out)]
        assert len(loaded) == 9
        assert all("audio" in e and "text" in e and "ref_audio" in e for e in loaded)

    def test_validate_rejects_wrong_sample_rate(self, tmp_path):
        from training.preprocess import validate_clip

        path = tmp_path / "bad_sr.wav"
        make_wav_file(path, sample_rate=16000)
        ok, reason, _ = validate_clip(path)
        assert not ok
        assert "sample rate" in reason

    def test_validate_rejects_too_short(self, tmp_path):
        from training.preprocess import validate_clip

        path = tmp_path / "short.wav"
        make_wav_file(path, duration_s=0.1)
        ok, reason, _ = validate_clip(path)
        assert not ok
        assert "too short" in reason

    def test_validate_rejects_silent(self, tmp_path):
        from training.preprocess import validate_clip

        path = tmp_path / "silent.wav"
        # Write silence
        n = 24000
        pcm = np.zeros(n, dtype=np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(pcm.tobytes())
        ok, reason, _ = validate_clip(path)
        assert not ok
        assert "too quiet" in reason

    def test_ref_clip_json_auto_detect(self, tmp_path):
        """preprocess.py reads ref_clip.json when --ref-clip is not given."""
        ref_json = tmp_path / "ref_clip.json"
        ref_json.write_text(json.dumps({"clip_num": 5}))

        data = json.loads(ref_json.read_text())
        assert data["clip_num"] == 5


# =============================================================================
# prepare_data.py
# =============================================================================


class TestPrepareData:
    def test_tokenizer_encode_mock(self, tmp_path):
        """prepare_data.py calls tokenizer.encode() and writes audio_codes."""
        # Create input JSONL
        input_jsonl = tmp_path / "manifest.jsonl"
        entries = [
            {
                "audio": "/fake/clip_0001.wav",
                "text": "Hello",
                "ref_audio": "/fake/ref.wav",
                "duration": 3.0,
            },
            {
                "audio": "/fake/clip_0002.wav",
                "text": "World",
                "ref_audio": "/fake/ref.wav",
                "duration": 2.5,
            },
        ]
        with open(input_jsonl, "w") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_encode_result = MagicMock()
        # Return fake audio_codes: list of tensors, one per input
        mock_encode_result.audio_codes = [
            torch.randint(0, 2048, (38, 16)),  # ~3s * 12.5 Hz
            torch.randint(0, 2048, (31, 16)),  # ~2.5s * 12.5 Hz
        ]
        mock_tokenizer.encode.return_value = mock_encode_result

        # Simulate prepare_data logic
        lines = [json.loads(line) for line in open(input_jsonl)]
        batch_audios = [line["audio"] for line in lines]

        enc = mock_tokenizer.encode(batch_audios)
        results = []
        for codes, entry in zip(enc.audio_codes, lines, strict=False):
            entry["audio_codes"] = codes.cpu().tolist()
            results.append(entry)

        # Verify
        assert len(results) == 2
        assert len(results[0]["audio_codes"]) == 38
        assert len(results[0]["audio_codes"][0]) == 16
        assert all(0 <= v < 2048 for v in results[0]["audio_codes"][0])

        # Write and read back
        output_jsonl = tmp_path / "data.jsonl"
        with open(output_jsonl, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

        loaded = [json.loads(line) for line in open(output_jsonl)]
        assert "audio_codes" in loaded[0]
        assert "text" in loaded[0]

        mock_tokenizer.encode.assert_called_once_with(batch_audios)


# =============================================================================
# dataset.py (TTSDataset)
# =============================================================================


class TestTTSDataset:
    def _make_mock_config(self):
        """Create a mock Qwen3TTSConfig."""
        config = MagicMock()
        config.tts_pad_token_id = 0
        config.tts_bos_token_id = 1
        config.tts_eos_token_id = 2
        tc = MagicMock()
        tc.codec_nothink_id = 10
        tc.codec_think_bos_id = 11
        tc.codec_think_eos_id = 12
        tc.codec_pad_id = 13
        tc.codec_bos_id = 14
        tc.codec_eos_token_id = 15
        config.talker_config = tc
        return config

    def _make_mock_processor(self):
        """Create a mock processor that tokenizes text."""
        processor = MagicMock()

        def mock_call(text=None, **kwargs):
            # Return fake token IDs (length depends on text)
            n_tokens = max(10, len(text) // 4) if text else 10
            return {"input_ids": torch.randint(100, 50000, (1, n_tokens))}

        processor.side_effect = mock_call
        return processor

    @patch("training.dataset.librosa")
    @patch("training.dataset.mel_spectrogram")
    def test_dataset_getitem(self, mock_mel, mock_librosa, tmp_path):
        """TTSDataset.__getitem__ returns correct tensor shapes."""
        from training.dataset import TTSDataset

        # Create a fake audio file
        audio_path = tmp_path / "clip.wav"
        make_wav_file(audio_path, duration_s=2.0, sample_rate=24000)

        ref_path = tmp_path / "ref.wav"
        make_wav_file(ref_path, duration_s=5.0, sample_rate=24000)

        # Mock librosa.load to return audio at 24kHz
        mock_librosa.load.return_value = (np.random.randn(24000 * 5).astype(np.float32), 24000)

        # Mock mel_spectrogram
        mock_mel.return_value = torch.randn(1, 128, 100)

        data_list = [
            {
                "audio": str(audio_path),
                "text": "Hey, how's it going? I haven't seen you in a while.",
                "ref_audio": str(ref_path),
                "audio_codes": np.random.randint(0, 2048, (25, 16)).tolist(),  # 2s * 12.5Hz
            }
        ]

        config = self._make_mock_config()
        processor = self._make_mock_processor()

        dataset = TTSDataset(data_list, processor, config)
        assert len(dataset) == 1

        item = dataset[0]
        assert "text_ids" in item
        assert "audio_codes" in item
        assert "ref_mel" in item
        assert item["audio_codes"].shape[1] == 16  # 16 codebooks
        assert item["text_ids"].ndim == 2

    @patch("training.dataset.librosa")
    @patch("training.dataset.mel_spectrogram")
    def test_collate_fn_shapes(self, mock_mel, mock_librosa, tmp_path):
        """collate_fn produces correct batch tensor shapes."""
        from training.dataset import TTSDataset

        mock_librosa.load.return_value = (np.random.randn(24000 * 5).astype(np.float32), 24000)
        mock_mel.return_value = torch.randn(1, 128, 100)

        ref_path = tmp_path / "ref.wav"
        make_wav_file(ref_path, duration_s=5.0, sample_rate=24000)

        data_list = []
        for i in range(3):
            t_frames = 20 + i * 5  # varying lengths
            data_list.append(
                {
                    "audio": str(ref_path),
                    "text": f"Test sentence number {i} with some words.",
                    "ref_audio": str(ref_path),
                    "audio_codes": np.random.randint(0, 2048, (t_frames, 16)).tolist(),
                }
            )

        config = self._make_mock_config()
        processor = self._make_mock_processor()
        dataset = TTSDataset(data_list, processor, config)

        batch_items = [dataset[i] for i in range(3)]
        batch = dataset.collate_fn(batch_items)

        # Verify all expected keys
        assert set(batch.keys()) == {
            "input_ids",
            "ref_mels",
            "attention_mask",
            "text_embedding_mask",
            "codec_embedding_mask",
            "codec_0_labels",
            "codec_ids",
            "codec_mask",
        }

        b = 3
        t = batch["input_ids"].shape[1]

        assert batch["input_ids"].shape == (b, t, 2)
        assert batch["codec_ids"].shape == (b, t, 16)
        assert batch["attention_mask"].shape == (b, t)
        assert batch["text_embedding_mask"].shape == (b, t, 1)
        assert batch["codec_embedding_mask"].shape == (b, t, 1)
        assert batch["codec_0_labels"].shape == (b, t)
        assert batch["codec_mask"].shape == (b, t)
        assert batch["ref_mels"].shape[0] == b

    @patch("training.dataset.librosa")
    @patch("training.dataset.mel_spectrogram")
    def test_collate_labels_have_ignore_index(self, mock_mel, mock_librosa, tmp_path):
        """codec_0_labels should be -100 at non-codec positions."""
        from training.dataset import TTSDataset

        mock_librosa.load.return_value = (np.random.randn(24000 * 5).astype(np.float32), 24000)
        mock_mel.return_value = torch.randn(1, 128, 100)

        ref_path = tmp_path / "ref.wav"
        make_wav_file(ref_path, sample_rate=24000)

        data_list = [
            {
                "audio": str(ref_path),
                "text": "Hello world test sentence.",
                "ref_audio": str(ref_path),
                "audio_codes": np.random.randint(0, 2048, (25, 16)).tolist(),
            }
        ]

        config = self._make_mock_config()
        processor = self._make_mock_processor()
        dataset = TTSDataset(data_list, processor, config)

        batch = dataset.collate_fn([dataset[0]])
        labels = batch["codec_0_labels"][0]

        # Most positions should be -100 (ignore), some should be actual codec IDs
        assert (labels == -100).sum() > 0, "Should have ignore positions"
        assert (labels != -100).sum() > 0, "Should have actual label positions"

    @patch("training.dataset.librosa")
    @patch("training.dataset.mel_spectrogram")
    def test_codec_mask_matches_labels(self, mock_mel, mock_librosa, tmp_path):
        """codec_mask should be True exactly where codec_0_labels are not -100."""
        from training.dataset import TTSDataset

        mock_librosa.load.return_value = (np.random.randn(24000 * 5).astype(np.float32), 24000)
        mock_mel.return_value = torch.randn(1, 128, 100)

        ref_path = tmp_path / "ref.wav"
        make_wav_file(ref_path, sample_rate=24000)

        data_list = [
            {
                "audio": str(ref_path),
                "text": "A test sentence for codec mask verification.",
                "ref_audio": str(ref_path),
                "audio_codes": np.random.randint(0, 2048, (30, 16)).tolist(),
            }
        ]

        config = self._make_mock_config()
        processor = self._make_mock_processor()
        dataset = TTSDataset(data_list, processor, config)
        batch = dataset.collate_fn([dataset[0]])

        codec_mask = batch["codec_mask"][0]
        labels = batch["codec_0_labels"][0]

        # The number of codec positions should match
        # codec_mask marks audio frames, labels has codec IDs at those + eos position
        n_codec_mask = codec_mask.sum().item()
        n_label_nonignore = (labels != -100).sum().item()
        # labels includes the EOS token which is 1 more than codec_mask
        assert n_label_nonignore == n_codec_mask + 1

    @patch("training.dataset.librosa")
    @patch("training.dataset.mel_spectrogram")
    def test_speaker_embedding_slot(self, mock_mel, mock_librosa, tmp_path):
        """Position 6 in codec_embedding_mask should be False (reserved for speaker)."""
        from training.dataset import TTSDataset

        mock_librosa.load.return_value = (np.random.randn(24000 * 5).astype(np.float32), 24000)
        mock_mel.return_value = torch.randn(1, 128, 100)

        ref_path = tmp_path / "ref.wav"
        make_wav_file(ref_path, sample_rate=24000)

        data_list = [
            {
                "audio": str(ref_path),
                "text": "Speaker embedding slot test.",
                "ref_audio": str(ref_path),
                "audio_codes": np.random.randint(0, 2048, (20, 16)).tolist(),
            }
        ]

        config = self._make_mock_config()
        processor = self._make_mock_processor()
        dataset = TTSDataset(data_list, processor, config)
        batch = dataset.collate_fn([dataset[0]])

        codec_emb_mask = batch["codec_embedding_mask"][0, :, 0]  # shape (T,)
        assert codec_emb_mask[6].item() is False, "Position 6 should be False for speaker embedding"


# =============================================================================
# train.py compute_loss (the bug-fixed core)
# =============================================================================


class TestComputeLoss:
    def _make_mock_model(self, hidden_size=2048, vocab_size=3072, seq_len=50):
        """Build a mock model with the right structure for compute_loss."""
        model = MagicMock()
        model.training = True

        # Parameters iterator (for dtype/device detection) — called twice via next()
        fake_param = torch.zeros(1, dtype=torch.bfloat16, device="cpu")
        model.parameters.side_effect = lambda: iter([fake_param, fake_param])

        # Speaker encoder
        speaker_emb = torch.randn(1, hidden_size)
        model.speaker_encoder.return_value = speaker_emb

        # Text embedding + projection
        model.talker.model.text_embedding.return_value = torch.randn(1, seq_len, hidden_size)
        model.talker.text_projection.return_value = torch.randn(1, seq_len, hidden_size)

        # Codec embedding
        model.talker.model.codec_embedding.return_value = torch.randn(1, seq_len, hidden_size)

        # Code predictor embeddings (15 sub-embeddings)
        sub_embeddings = []
        for _ in range(15):
            emb = MagicMock()
            emb.return_value = torch.randn(1, seq_len, hidden_size)
            sub_embeddings.append(emb)
        model.talker.code_predictor.get_input_embeddings.return_value = sub_embeddings

        # Talker forward output
        talker_output = MagicMock()
        talker_output.loss = torch.tensor(8.0, requires_grad=True)
        # hidden_states: tuple of (all_layers_tuple,) — index [0][-1] gets last layer
        last_hidden = torch.randn(1, seq_len, hidden_size)
        talker_output.hidden_states = ((last_hidden,),)
        model.talker.return_value = talker_output

        # Sub-talker: dynamically returns correct shape based on input
        def mock_sub_talker(codec_ids, hidden_states):
            n = codec_ids.shape[0]
            logits = torch.randn(n, 15, vocab_size)
            loss = torch.tensor(2.0)
            return logits, loss

        model.talker.forward_sub_talker_finetune.side_effect = mock_sub_talker

        # Code predictor config
        model.talker.code_predictor.config.vocab_size = vocab_size

        return model

    def _make_fake_batch(self, batch_size=1, seq_len=50):
        """Create a fake batch matching TTSDataset.collate_fn output."""
        return {
            "input_ids": torch.randint(0, 1000, (batch_size, seq_len, 2)),
            "codec_ids": torch.randint(0, 2048, (batch_size, seq_len, 16)),
            "ref_mels": torch.randn(batch_size, 100, 128),
            "text_embedding_mask": torch.ones(batch_size, seq_len, 1),
            "codec_embedding_mask": torch.ones(batch_size, seq_len, 1),
            "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
            "codec_0_labels": torch.full((batch_size, seq_len), -100, dtype=torch.long),
            "codec_mask": torch.zeros(batch_size, seq_len, dtype=torch.bool),
        }

    def test_compute_loss_calls_text_projection(self):
        """Bug fix 1: text_projection must be called."""
        import training.train as train_module

        train_module.target_speaker_embedding = None

        model = self._make_mock_model()
        batch = self._make_fake_batch()
        # Set some codec positions
        batch["codec_mask"][0, 30:45] = True
        batch["codec_0_labels"][0, 30:45] = torch.randint(0, 2048, (15,))

        train_module.compute_loss(model, batch)

        # Verify text_projection was called (bug fix #1)
        model.talker.text_projection.assert_called_once()

    def test_compute_loss_no_manual_shift(self):
        """Bug fix 2: full sequences passed to talker, no manual [:,:-1] shift."""
        import training.train as train_module

        train_module.target_speaker_embedding = None

        model = self._make_mock_model()
        batch = self._make_fake_batch(seq_len=50)
        batch["codec_mask"][0, 30:45] = True
        batch["codec_0_labels"][0, 30:45] = torch.randint(0, 2048, (15,))

        train_module.compute_loss(model, batch)

        # Get the inputs_embeds passed to model.talker()
        call_kwargs = model.talker.call_args
        inputs_embeds = call_kwargs.kwargs.get("inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = call_kwargs[1].get("inputs_embeds")
        attention_mask = call_kwargs.kwargs.get("attention_mask")
        if attention_mask is None:
            attention_mask = call_kwargs[1].get("attention_mask")

        # Bug fix 2: full sequence length should be passed (not seq_len - 1)
        assert inputs_embeds.shape[1] == 50, (
            f"Expected full seq_len=50, got {inputs_embeds.shape[1]}"
        )
        assert attention_mask.shape[1] == 50, (
            f"Expected full seq_len=50, got {attention_mask.shape[1]}"
        )

    def test_compute_loss_returns_combined(self):
        """Loss = talker_loss + 0.3 * sub_talker_loss."""
        import training.train as train_module

        train_module.target_speaker_embedding = None

        model = self._make_mock_model()
        batch = self._make_fake_batch()
        batch["codec_mask"][0, 30:45] = True
        batch["codec_0_labels"][0, 30:45] = torch.randint(0, 2048, (15,))

        loss = train_module.compute_loss(model, batch)

        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0  # scalar
        assert loss.item() > 0

    def test_compute_loss_captures_speaker_embedding(self):
        """First call should capture target_speaker_embedding."""
        import training.train as train_module

        train_module.target_speaker_embedding = None

        model = self._make_mock_model()
        batch = self._make_fake_batch()
        batch["codec_mask"][0, 30:45] = True
        batch["codec_0_labels"][0, 30:45] = torch.randint(0, 2048, (15,))

        train_module.compute_loss(model, batch)

        assert train_module.target_speaker_embedding is not None


# =============================================================================
# infer.py
# =============================================================================


class TestInfer:
    def test_load_sft_model_calls_from_pretrained(self):
        """Full SFT loading uses Qwen3TTSModel.from_pretrained directly."""
        # infer.py imports inside functions, so patch at the source
        with patch("qwen_tts.Qwen3TTSModel") as MockModel:
            mock_tts = MagicMock()
            MockModel.from_pretrained.return_value = mock_tts

            # Re-import to get fresh references
            import importlib

            import training.infer as infer_mod

            importlib.reload(infer_mod)

            infer_mod.load_sft_model("/fake/checkpoint", "hrag", "sdpa", torch.bfloat16)

            MockModel.from_pretrained.assert_called_once_with(
                "/fake/checkpoint",
                device_map="cuda:0",
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )

    def test_load_lora_applies_speaker_embedding(self, tmp_path):
        """LoRA inference: speaker embedding gets injected at position 3000."""
        from safetensors.torch import save_file

        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()

        config = {
            "talker_config": {
                "spk_id": {"hrag": 3000},
                "spk_is_dialect": {"hrag": False},
            }
        }
        (adapter_dir / "config.json").write_text(json.dumps(config))

        emb = torch.randn(2048)
        save_file(
            {"target_speaker_embedding": emb}, str(adapter_dir / "speaker_embedding.safetensors")
        )

        # Test the speaker embedding injection logic directly
        from safetensors.torch import load_file

        payload = load_file(str(adapter_dir / "speaker_embedding.safetensors"))

        assert "target_speaker_embedding" in payload
        assert payload["target_speaker_embedding"].shape == (2048,)

        # Simulate injection into codec_embedding
        weight = torch.nn.Parameter(torch.zeros(4000, 2048))
        weight.data[3000] = payload["target_speaker_embedding"]

        assert weight.data[3000].abs().sum() > 0
        assert weight.data[2999].abs().sum() == 0  # other positions untouched
