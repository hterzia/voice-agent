#!/usr/bin/env python3
"""Self-contained benchmark script for Vast.ai.

Merges LoRA adapters, benchmarks all models via vLLM, scores with Sonnet,
GPTQ-quantizes the winner. Run on a GPU with ≥80GB VRAM (H100/B200).

Usage:
    # On Vast.ai instance after setup:
    python vastai_benchmark.py --anthropic-key sk-ant-... [--skip-merge] [--skip-benchmark]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

# Live production prompts/scoring, imported so the benchmark tracks real behavior
# (mirrors benchmark_local.py — hardcoded copies here previously drifted stale).
from src.telephony.prompts import build_outbound_prompt as _build_outbound
from training.eval.prompts import SCORING_PROMPT
from training.eval.scenarios import load_scenarios

log = logging.getLogger(__name__)


def build_outbound_prompt(goal, context="None provided."):
    return _build_outbound(number="", goal=goal, context=context)


# ── Phone sampling params (from config/settings.yaml) ────────────────────────

PHONE_PARAMS = {
    "max_tokens": 512,
    "temperature": 0.2,
    "top_p": 0.85,
    "repetition_penalty": 1.15,
    "frequency_penalty": 0.3,
    "stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"],
}

# ── Model configs ────────────────────────────────────────────────────────────

MODELS = [
    {
        "name": "base",
        "path": "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
        "adapter": None,
        "merged": None,
        "dtype": "float16",
    },
    {
        "name": "sft-1k",
        "path": None,
        "adapter": "adapters/30b-sft-1k-cloud",
        "merged": "merged/30b-merged-1k",
        "dtype": "bfloat16",
    },
    {
        "name": "sft-30k",
        "path": None,
        "adapter": "adapters/30b-sft-30k-cloud",
        "merged": "merged/30b-merged-30k",
        "dtype": "bfloat16",
    },
    {
        "name": "sft-150k",
        "path": None,
        "adapter": "adapters/30b-sft-150k-cloud",
        "merged": "merged/30b-merged-150k",
        "dtype": "bfloat16",
    },
]

PORT = 8042

# ── Merge ─────────────────────────────────────────────────────────────────────


def merge_adapters():
    """Merge all LoRA adapters into bf16 base models."""
    import gc

    import torch
    from unsloth import FastLanguageModel

    os.makedirs("merged", exist_ok=True)

    for m in MODELS:
        if m["adapter"] is None:
            continue
        dst = m["merged"]
        if os.path.exists(os.path.join(dst, "config.json")):
            log.info("SKIP %s — already merged", dst)
            continue

        log.info("Merging %s → %s", m["adapter"], dst)
        t0 = time.time()

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=m["adapter"],
            max_seq_length=2048,
            load_in_4bit=False,
            dtype=torch.bfloat16,
        )
        log.info("  Loaded in %.0fs", time.time() - t0)

        model.save_pretrained_merged(dst, tokenizer, save_method="merged_16bit")
        log.info("  Saved in %.0fs", time.time() - t0)

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    log.info("All merges complete")


# ── vLLM server management ───────────────────────────────────────────────────


def start_vllm(model_path: str, dtype: str = "bfloat16") -> subprocess.Popen:
    """Start vLLM server, return process handle."""
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--dtype",
        dtype,
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        "2048",
        "--port",
        str(PORT),
        "--host",
        "0.0.0.0",
        "--trust-remote-code",
        "--max-num-seqs",
        "4",
    ]
    log.info("Starting vLLM: %s", model_path)
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def wait_for_server(timeout=300):
    url = f"http://localhost:{PORT}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = httpx.get(url, timeout=5)
            if r.status_code == 200:
                # Verify the model is actually loaded by listing models
                try:
                    mr = httpx.get(f"http://localhost:{PORT}/v1/models", timeout=10)
                    models_data = mr.json().get("data", [])
                    if models_data:
                        served_model = models_data[0].get("id", "unknown")
                        log.info("Server ready, serving: %s", served_model)
                        # Warmup with correct model name
                        try:
                            wr = httpx.post(
                                f"http://localhost:{PORT}/v1/chat/completions",
                                json={
                                    "model": served_model,
                                    "messages": [{"role": "user", "content": "hi"}],
                                    "max_tokens": 5,
                                    "temperature": 0.0,
                                },
                                timeout=30,
                            )
                            log.info("Warmup done (status %d)", wr.status_code)
                        except Exception as e:
                            log.warning("Warmup failed: %s", e)
                        return True
                except Exception:
                    pass
        except (httpx.ConnectError, httpx.ReadError):
            pass
        time.sleep(3)
    return False


def stop_vllm(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    # Also kill any orphaned vLLM processes on the port
    subprocess.run("pkill -f 'vllm.entrypoints'", shell=True, capture_output=True)
    time.sleep(3)
    log.info("Server stopped")


# ── Scenario runner ──────────────────────────────────────────────────────────


def generate(client, model_name, messages):
    """Single chat completion call to vLLM."""
    resp = client.post(
        f"http://localhost:{PORT}/v1/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            **PHONE_PARAMS,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def run_scenario(client, model_name, scenario):
    """Run a single scenario with scripted turns."""
    goal = scenario.get("agent_goal", "Have a conversation")
    ctx = scenario.get("agent_context", {})
    scripted = scenario.get("scripted_turns", [])

    extra = "\n".join(f"{k}: {v}" for k, v in ctx.items())
    system = build_outbound_prompt(goal=goal, context=extra or "None provided.")

    transcript = []
    agent_history = [{"role": "system", "content": system}]

    # Human greeting
    if scripted:
        greeting = scripted[0]
    else:
        greeting = "Hello?"
    transcript.append({"role": "user", "text": greeting})
    agent_history.append({"role": "user", "content": greeting})

    scripted_idx = 1
    for _turn in range(20):
        try:
            response = generate(client, model_name, agent_history)
        except Exception as e:
            log.error("Generation failed: %s", e)
            break  # stop this scenario on error, don't keep retrying

        transcript.append({"role": "agent", "text": response})
        agent_history.append({"role": "assistant", "content": response})

        if "DONE:" in response or "FAILED:" in response:
            break

        if scripted and scripted_idx < len(scripted):
            human = scripted[scripted_idx]
            scripted_idx += 1
        elif scripted and scripted_idx >= len(scripted):
            break
        else:
            break

        transcript.append({"role": "user", "text": human})
        agent_history.append({"role": "user", "content": human})

    return {
        "scenario": scenario.get("name", "unknown"),
        "category": scenario.get("_category", "unknown"),
        "model": model_name,
        "transcript": transcript,
        "goal": goal,
    }


# ── Sonnet scoring ───────────────────────────────────────────────────────────


def score_conversation(convo, api_key):
    """Score a conversation with Claude Sonnet."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    transcript = convo.get("transcript", [])
    scenario = convo.get("scenario", "unknown")
    goal = convo.get("goal", "unknown")

    user_content = (
        f"## Scenario: {scenario}\n## Goal: {goal}\n\n"
        f"## Transcript\n{json.dumps(transcript, indent=2, ensure_ascii=False)}"
    )

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            system=SCORING_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
        content = response.content[0].text

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"```json?\s*(.*?)```", content, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1))
                except json.JSONDecodeError:
                    pass
            score_match = re.search(r'"overall_score"\s*:\s*([\d.]+)', content)
            return {"overall_score": float(score_match.group(1)) if score_match else 0.5}
    except Exception as e:
        log.error("Scoring failed: %s", e)
        return {"overall_score": 0.0, "error": str(e)}


# ── GPTQ quantization ───────────────────────────────────────────────────────


def gptq_quantize(model_path, output_path):
    """GPTQ-Int4 quantize a merged bf16 model."""
    log.info("GPTQ quantizing %s → %s", model_path, output_path)
    t0 = time.time()

    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    quantize_config = BaseQuantizeConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        damp_percent=0.1,
    )

    model = AutoGPTQForCausalLM.from_pretrained(
        model_path,
        quantize_config=quantize_config,
        trust_remote_code=True,
    )

    # Calibration data
    calib_data = [
        tokenizer("Hello, how can I help you today?", return_tensors="pt"),
        tokenizer("I'd like to schedule a haircut for Wednesday at noon.", return_tensors="pt"),
        tokenizer("My name is Hrag, spelled H-R-A-G.", return_tensors="pt"),
        tokenizer("Can I book a table for four at 7pm on Friday?", return_tensors="pt"),
        tokenizer("I'm calling about the Ford F-150 listed on your website.", return_tensors="pt"),
        tokenizer("I need to cancel my appointment for tomorrow morning.", return_tensors="pt"),
        tokenizer("What are your business hours?", return_tensors="pt"),
        tokenizer("I'd like to speak with someone about my insurance claim.", return_tensors="pt"),
    ]

    model.quantize(calib_data)
    model.save_quantized(output_path)
    tokenizer.save_pretrained(output_path)

    log.info("GPTQ quantization done in %.0fs", time.time() - t0)


# ── Results ──────────────────────────────────────────────────────────────────


def print_results(all_results, output_dir):
    """Print comparison table and save results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    categories = {}

    for model_name, convos in all_results.items():
        scores = [
            c["score"]["overall_score"]
            for c in convos
            if "score" in c and "error" not in c.get("score", {})
        ]
        summary[model_name] = {
            "avg_score": round(sum(scores) / len(scores), 3) if scores else 0,
            "num_scored": len(scores),
            "scores": scores,
        }

        for c in convos:
            cat = c.get("category", "unknown")
            if cat not in categories:
                categories[cat] = {}
            if model_name not in categories[cat]:
                categories[cat][model_name] = []
            if "score" in c and "error" not in c.get("score", {}):
                categories[cat][model_name].append(c["score"]["overall_score"])

    # Print overall table
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    model_names = [m["name"] for m in MODELS]
    print(f"{'Model':<15} {'Avg Score':>10} {'Scored':>8}")
    print("-" * 33)
    for mn in model_names:
        s = summary.get(mn, {})
        print(f"{mn:<15} {s.get('avg_score', 0):>10.3f} {s.get('num_scored', 0):>8}")

    # Per-category
    print(f"\n{'Category':<20}", end="")
    for mn in model_names:
        print(f" {mn:>12}", end="")
    print()
    print("-" * (20 + 13 * len(model_names)))
    for cat in sorted(categories):
        print(f"{cat:<20}", end="")
        for mn in model_names:
            vals = categories[cat].get(mn, [])
            avg = sum(vals) / len(vals) if vals else 0
            print(f" {avg:>12.3f}", end="")
        print()

    # Determine winner
    best = max(summary.items(), key=lambda x: x[1]["avg_score"])
    print(f"\nWINNER: {best[0]} (avg score: {best[1]['avg_score']:.3f})")

    # Save
    report = {
        "summary": summary,
        "categories": {
            cat: {mn: round(sum(v) / len(v), 3) if v else 0 for mn, v in model_scores.items()}
            for cat, model_scores in categories.items()
        },
        "winner": best[0],
    }
    with open(output_dir / "benchmark_results.json", "w") as f:
        json.dump(report, f, indent=2)

    for model_name, convos in all_results.items():
        with open(output_dir / f"conversations_{model_name}.json", "w") as f:
            json.dump(convos, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_dir}/")
    return best[0]


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Vast.ai benchmark runner")
    parser.add_argument(
        "--anthropic-key", required=True, help="Anthropic API key for Sonnet scoring"
    )
    parser.add_argument(
        "--skip-merge", action="store_true", help="Skip merge step (already merged)"
    )
    parser.add_argument(
        "--skip-benchmark", action="store_true", help="Skip benchmark (already have conversations)"
    )
    parser.add_argument("--skip-quantize", action="store_true", help="Skip GPTQ quantization")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--scenarios", default="scenarios", help="Scenarios directory")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Phase 1: Merge
    if not args.skip_merge:
        log.info("=" * 50)
        log.info("PHASE 1: Merging LoRA adapters")
        log.info("=" * 50)
        merge_adapters()
    else:
        log.info("Skipping merge (--skip-merge)")

    # Phase 2: Benchmark
    all_results = {}
    if not args.skip_benchmark:
        log.info("=" * 50)
        log.info("PHASE 2: Running benchmarks")
        log.info("=" * 50)

        scenarios = load_scenarios(args.scenarios)
        log.info("Loaded %d scenarios", len(scenarios))

        for m in MODELS:
            model_name = m["name"]
            model_path = m["merged"] or m["path"]
            dtype = m["dtype"]

            log.info("\n--- Model: %s (%s) ---", model_name, model_path)

            proc = start_vllm(model_path, dtype)
            if not wait_for_server():
                try:
                    _, stderr = proc.communicate(timeout=5)
                    log.error("Server stderr:\n%s", stderr.decode()[-3000:])
                except Exception:
                    pass
                stop_vllm(proc)
                log.error("SKIP %s — server failed", model_name)
                continue

            client = httpx.Client(timeout=120)
            # Get the actual served model name from vLLM
            try:
                mr = client.get(f"http://localhost:{PORT}/v1/models")
                served_name = mr.json()["data"][0]["id"]
            except Exception:
                served_name = model_path
            log.info("Served model name: %s", served_name)

            convos = []
            for i, scenario in enumerate(scenarios):
                log.info("[%s] %d/%d: %s", model_name, i + 1, len(scenarios), scenario.get("name"))
                result = run_scenario(client, served_name, scenario)
                result["model"] = model_name  # use our name, not vLLM's
                convos.append(result)
            client.close()

            all_results[model_name] = convos
            log.info("[%s] Done — %d conversations", model_name, len(convos))

            stop_vllm(proc)
            time.sleep(5)  # GPU memory release

        # Phase 3: Score
        log.info("=" * 50)
        log.info("PHASE 3: Scoring with Sonnet")
        log.info("=" * 50)

        total = sum(len(v) for v in all_results.values())
        done = 0
        for model_name, convos in all_results.items():
            for c in convos:
                done += 1
                log.info("Scoring %d/%d: %s / %s", done, total, model_name, c.get("scenario"))
                c["score"] = score_conversation(c, args.anthropic_key)
                log.info("  → %.2f", c["score"].get("overall_score", 0))
    else:
        log.info("Skipping benchmark (--skip-benchmark)")
        # Load existing results
        for m in MODELS:
            p = Path(args.output) / f"conversations_{m['name']}.json"
            if p.exists():
                all_results[m["name"]] = json.loads(p.read_text())

    # Phase 4: Results
    if all_results:
        winner = print_results(all_results, args.output)
    else:
        log.error("No results to report")
        return

    # Phase 5: GPTQ quantize winner
    if not args.skip_quantize and winner != "base":
        log.info("=" * 50)
        log.info("PHASE 5: GPTQ quantizing winner: %s", winner)
        log.info("=" * 50)
        winner_model = next(m for m in MODELS if m["name"] == winner)
        gptq_quantize(winner_model["merged"], f"results/{winner}-gptq-int4")
    elif winner == "base":
        log.info("Base model won — no quantization needed")

    log.info("=" * 50)
    log.info("ALL DONE. Results in %s/", args.output)
    log.info("=" * 50)


if __name__ == "__main__":
    main()
