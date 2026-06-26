"""End-to-end pipeline test without audio hardware.

Tests the full chain: fake audio → ASR → LLM → TTS → verify output.
Requires all servers running (reads ports/models from config).
"""

import asyncio
import sys

import numpy as np

from src.config import load_settings


def _create_tts(config):
    """Create a TTS provider matching the current config."""
    provider = config.tts.provider

    if provider == "kokoro":
        from src.tts.kokoro import KokoroTTS

        return KokoroTTS(
            base_url=config.tts.url,
            voice=config.tts.voice,
        )
    else:
        from src.tts.qwen3_tts import Qwen3TTS

        return Qwen3TTS(
            base_url=config.tts.url,
            voice=config.tts.voice,
            language=config.tts.language,
        )


async def test_asr(config):
    """Test ASR with a silence clip (should return empty)."""
    print(f"1. Testing ASR ({config.asr.model} on {config.asr.url})...")
    from src.asr.qwen3 import Qwen3ASR

    asr = Qwen3ASR(base_url=config.asr.url, model=config.asr.model)
    await asr.start_stream()
    silence = np.zeros(16000, dtype=np.float32)
    await asr.feed_audio(silence)
    result = await asr.finalize()
    await asr.close()
    print(f'   ASR result for silence: "{result}" ✓')
    return True


async def test_llm(config):
    """Test LLM streaming with a simple question."""
    print(f"2. Testing LLM ({config.llm.model} on {config.llm.url})...")
    from src.llm.vllm_client import VLLMClient

    llm = VLLMClient(base_url=config.llm.url, model=config.llm.model)
    tokens = []
    async for token in llm.chat_stream(
        messages=[
            {"role": "system", "content": "Reply in one short sentence. No thinking."},
            {"role": "user", "content": "What is 2+2?"},
        ],
        max_tokens=50,
    ):
        tokens.append(token)

    response = "".join(tokens)
    await llm.close()
    print(f'   LLM response: "{response}"')
    assert len(response) > 0, "LLM returned empty response"
    print("   ✓")
    return True


async def test_tts(config):
    """Test TTS with a short sentence — verify we get audio."""
    provider = config.tts.provider
    print(f"3. Testing TTS ({provider} on {config.tts.url})...")

    tts = _create_tts(config)
    chunks = []
    async for pcm in tts.synthesize_stream("Hello, this is a test."):
        chunks.append(pcm)
        if len(chunks) >= 3:
            break  # Just verify we get audio, don't need all of it

    await tts.cancel()
    await tts.close()

    total_samples = sum(len(c) for c in chunks)
    print(f"   Got {len(chunks)} audio chunks, {total_samples} samples total")
    assert len(chunks) > 0, "TTS returned no audio"
    print("   ✓")
    return True


async def test_full_pipeline(config):
    """Test the full chain: text → LLM → TTS."""
    print("4. Testing full chain: question → LLM → TTS...")
    from src.llm.vllm_client import VLLMClient

    llm = VLLMClient(base_url=config.llm.url, model=config.llm.model)
    tts = _create_tts(config)

    # Get LLM response
    tokens = []
    async for token in llm.chat_stream(
        messages=[
            {"role": "system", "content": "Reply in one short sentence. No thinking."},
            {"role": "user", "content": "Say hello."},
        ],
        max_tokens=30,
    ):
        tokens.append(token)
    response = "".join(tokens)
    print(f'   LLM: "{response}"')

    # Send to TTS
    audio_chunks = []
    async for pcm in tts.synthesize_stream(response):
        audio_chunks.append(pcm)
        if len(audio_chunks) >= 5:
            break

    await tts.cancel()
    await llm.close()
    await tts.close()

    total_samples = sum(len(c) for c in audio_chunks)
    duration_s = total_samples / 24000
    print(f"   TTS: {len(audio_chunks)} chunks, {duration_s:.2f}s audio")
    assert len(audio_chunks) > 0, "Full pipeline produced no audio"
    print("   ✓")
    return True


async def main():
    print("=" * 50)
    print("Voice Agent End-to-End Pipeline Test")
    print("=" * 50)
    print()

    config = load_settings()

    results = {}

    for name, test_fn in [
        ("ASR", test_asr),
        ("LLM", test_llm),
        ("TTS", test_tts),
        ("Full Pipeline", test_full_pipeline),
    ]:
        try:
            results[name] = await test_fn(config)
        except Exception as e:
            print(f"   FAIL: {e}")
            results[name] = False
        print()

    # Summary
    print("=" * 50)
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    print(f"Results: {passed}/{total} passed")
    for name, ok in results.items():
        status = "✓ PASS" if ok else "✗ FAIL"
        print(f"  {status}  {name}")

    if passed < total:
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
