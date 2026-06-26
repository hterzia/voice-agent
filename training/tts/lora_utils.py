"""Shared LoRA model loading utilities.

Used by both training/infer.py and scripts/qwen3_tts_server.py.
"""

from __future__ import annotations

import json
import logging
import os

import torch

log = logging.getLogger(__name__)


def merge_lora(
    base_model_path: str,
    adapter_path: str,
    speaker_name: str,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    attn: str = "sdpa",
    scale: float = 1.0,
):
    """Load base model, merge LoRA adapter, register speaker, return Qwen3TTSModel.

    Parameters
    ----------
    base_model_path:
        HuggingFace model ID or local path for the base Qwen3-TTS model.
    adapter_path:
        Path to the LoRA adapter checkpoint directory.
    speaker_name:
        Speaker name to register in the model config.
    device:
        CUDA device string (e.g., "cuda:0").
    dtype:
        Model dtype (e.g., torch.bfloat16).
    attn:
        Attention implementation ("sdpa", "flash_attention_2", etc.).

    Returns
    -------
    Qwen3TTSModel
        Model with merged LoRA weights and registered speaker.
    """
    from peft import PeftModel
    from qwen_tts import Qwen3TTSModel
    from safetensors.torch import load_file

    log.info("Loading base model %s...", base_model_path)
    tts = Qwen3TTSModel.from_pretrained(
        base_model_path,
        device_map=device,
        torch_dtype=dtype,
        attn_implementation=attn,
    )

    log.info("Merging LoRA adapter from %s (scale=%.2f)...", adapter_path, scale)
    peft_model = PeftModel.from_pretrained(tts.model, adapter_path)
    if scale != 1.0:
        # Merge is W + scale*(B*A). peft merges at the configured alpha (i.e.
        # scale 1.0), so multiply each LoRA layer's scaling first. Lower scale =
        # closer to the base voice; higher = stronger adaptation (but can grow
        # noisy or overshoot the speaker).
        for module in peft_model.modules():
            mod_scaling = getattr(module, "scaling", None)
            if isinstance(mod_scaling, dict):
                for k in list(mod_scaling.keys()):
                    mod_scaling[k] = mod_scaling[k] * scale
    tts.model = peft_model.merge_and_unload()

    core = tts.model

    # Apply speaker config from checkpoint
    config_path = os.path.join(adapter_path, "config.json")
    if os.path.isfile(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        tc = cfg.get("talker_config", {})
        for attr in ("spk_id", "spk_is_dialect"):
            mapping = tc.get(attr, {})
            if isinstance(mapping, dict):
                getattr(core.config.talker_config, attr).update(mapping)

    # Ensure speaker is registered
    if speaker_name not in core.config.talker_config.spk_id:
        core.config.talker_config.spk_id[speaker_name] = 3000
        core.config.talker_config.spk_is_dialect[speaker_name] = False

    core.config.tts_model_type = "custom_voice"
    core.tts_model_type = "custom_voice"
    core.supported_speakers = core.config.talker_config.spk_id.keys()

    # Inject speaker embedding
    emb_path = os.path.join(adapter_path, "speaker_embedding.safetensors")
    if os.path.isfile(emb_path):
        payload = load_file(emb_path)
        spk_id = core.config.talker_config.spk_id[speaker_name]
        weight = core.talker.model.codec_embedding.weight
        weight.data[spk_id] = payload["target_speaker_embedding"].to(
            device=weight.device,
            dtype=weight.dtype,
        )
        log.info("Injected speaker embedding for '%s' at slot %d", speaker_name, spk_id)
    else:
        log.warning("No speaker embedding found at %s", emb_path)

    core.eval()
    return tts
