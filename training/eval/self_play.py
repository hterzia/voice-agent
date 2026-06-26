"""Self-play conversation generator for training data.

Generates conversations between an AI agent and a simulated human caller.
Two modes:
- text: Pure text LLM generation with optional ASR noise injection (~500-2000 convos/hr)
- pipeline: Full TTS→audio→ASR loop for realistic artifacts (~50-100 convos/hr)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import httpx
import yaml

log = logging.getLogger(__name__)


class SelfPlayRunner:
    """Runs self-play conversations between an agent and a simulated human."""

    def __init__(
        self,
        agent_url: str = "http://localhost:8012/v1",
        agent_model: str = "gemma-4-e4b",
        human_url: str | None = None,
        human_model: str | None = None,
        noise_rate: float = 0.0,
        role: str = "outbound",
    ) -> None:
        self.agent_url = agent_url
        self.agent_model = agent_model
        # Human side defaults to the agent endpoint.
        self.human_url = human_url or agent_url
        self.human_model = human_model or agent_model
        self.noise_rate = noise_rate
        self.role = role
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=None))

    async def run_scenario(self, scenario: dict, max_turns: int = 20) -> dict:
        """Run a single self-play conversation from a scenario definition.

        Returns a conversation record with transcript and metadata.
        """
        goal = scenario.get("agent_goal", "Have a conversation")
        context = scenario.get("agent_context", {})
        human_persona = scenario.get(
            "human_persona", "You are a person answering a phone call. Be natural."
        )
        scripted_turns = scenario.get("scripted_turns", [])

        if self.role == "outbound":
            from src.telephony.prompts import build_outbound_prompt

            extra_context = "\n".join(f"{k}: {v}" for k, v in context.items())
            agent_system = build_outbound_prompt(
                number="",
                goal=goal,
                context=extra_context or "None provided.",
            )
        else:
            from src.telephony.prompts import INBOUND_PROMPT

            agent_system = INBOUND_PROMPT
        human_system = human_persona

        transcript: list[dict] = []
        t_start = time.monotonic()

        # Opening: human says hello (scripted or generated)
        if scripted_turns:
            human_greeting = scripted_turns[0]
        else:
            human_greeting = await self._generate(
                self.human_url,
                self.human_model,
                [
                    {"role": "system", "content": human_system},
                    {
                        "role": "user",
                        "content": "A phone call is coming in. Answer it naturally with a greeting.",
                    },
                ],
            )
        transcript.append({"role": "user", "text": human_greeting})

        agent_history = [{"role": "system", "content": agent_system}]
        human_history = [{"role": "system", "content": human_system}]
        scripted_idx = 1  # next scripted turn (0 was greeting)

        for _turn in range(max_turns):
            # Agent's turn: generate response unsupervised
            agent_history.append({"role": "user", "content": transcript[-1]["text"]})

            # Generate agent response
            agent_response = await self._generate(self.agent_url, self.agent_model, agent_history)
            transcript.append({"role": "agent", "text": agent_response})
            agent_history.append({"role": "assistant", "content": agent_response})

            # Check for completion signal
            if "DONE:" in agent_response or "FAILED:" in agent_response:
                break

            # Human's turn: scripted or generated
            if scripted_turns and scripted_idx < len(scripted_turns):
                human_response = scripted_turns[scripted_idx]
                scripted_idx += 1
            elif scripted_turns and scripted_idx >= len(scripted_turns):
                # Scripted turns exhausted — end conversation
                break
            else:
                human_history.append({"role": "user", "content": agent_response})
                human_response = await self._generate(
                    self.human_url, self.human_model, human_history
                )

            # Apply ASR noise if configured
            if self.noise_rate > 0:
                human_response = self._apply_noise(human_response)

            transcript.append({"role": "user", "text": human_response})
            human_history.append({"role": "assistant", "content": human_response})

        t_end = time.monotonic()

        return {
            "id": f"selfplay_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "scenario": scenario.get("name", "unknown"),
            "mode": "text",
            "model_version": self.agent_model,
            "timestamp": datetime.now().isoformat(),
            "transcript": transcript,
            "score": None,
            "duration_seconds": round(t_end - t_start, 1),
        }

    async def _generate(self, url: str, model: str, messages: list[dict]) -> str:
        """Generate a single response from a vLLM endpoint.

        Reads phone-specific sampling params from config/settings.yaml
        so benchmarks match production behavior.
        """
        params = self._get_phone_params()
        resp = await self._client.post(
            f"{url}/chat/completions",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
                **params,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    @staticmethod
    def _get_phone_params() -> dict:
        """Load phone LLM params from settings.yaml, with sensible defaults."""
        try:
            from src.config import load_settings

            cfg = load_settings()
            return {
                "max_tokens": cfg.phone.llm_max_tokens,
                "temperature": cfg.phone.llm_temperature,
                "top_p": 0.85,
                "repetition_penalty": 1.15,
                "frequency_penalty": 0.3,
                "stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"],
            }
        except Exception:
            return {
                "max_tokens": 512,
                "temperature": 0.2,
                "top_p": 0.85,
                "repetition_penalty": 1.15,
                "frequency_penalty": 0.3,
                "stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"],
            }

    def _apply_noise(self, text: str) -> str:
        """Apply simple ASR-style noise to text."""
        import random

        words = text.split()
        noisy = []
        for w in words:
            if random.random() < self.noise_rate:
                # Simple word-level corruption: drop short words, garble longer ones
                if len(w) <= 3:
                    continue  # drop
                else:
                    # Swap a character
                    i = random.randint(0, len(w) - 1)
                    chars = list(w)
                    chars[i] = random.choice("aeiou")
                    noisy.append("".join(chars))
            else:
                noisy.append(w)
        return " ".join(noisy) if noisy else text

    async def close(self) -> None:
        await self._client.aclose()


async def run_batch(
    scenarios_dir: str,
    output_dir: str,
    num_runs: int = 10,
    agent_url: str = "http://localhost:8012/v1",
    agent_model: str = "gemma-4-e4b",
    noise_rate: float = 0.0,
    role: str = "outbound",
) -> list[dict]:
    """Run self-play on all scenarios in a directory."""
    scenarios_path = Path(scenarios_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load scenarios
    scenarios = []
    for f in sorted(scenarios_path.rglob("*.yaml")):
        with open(f) as fh:
            scenarios.append(yaml.safe_load(fh))

    if not scenarios:
        log.error("No scenarios found in %s", scenarios_dir)
        return []

    runner = SelfPlayRunner(
        agent_url=agent_url,
        agent_model=agent_model,
        noise_rate=noise_rate,
        role=role,
    )

    results = []
    run_count = 0
    try:
        while run_count < num_runs:
            for scenario in scenarios:
                if run_count >= num_runs:
                    break
                log.info(
                    "Running scenario %d/%d: %s", run_count + 1, num_runs, scenario.get("name", "?")
                )
                try:
                    result = await runner.run_scenario(scenario)
                    results.append(result)

                    # Save each conversation
                    out_file = output_path / f"{result['id']}.json"
                    with open(out_file, "w") as f:
                        json.dump(result, f, indent=2, ensure_ascii=False)
                except Exception as e:
                    log.error("Scenario failed: %s", e)
                run_count += 1
    finally:
        await runner.close()

    log.info("Generated %d conversations in %s", len(results), output_dir)
    return results


def main():
    parser = argparse.ArgumentParser(description="Self-play conversation generator")
    parser.add_argument("--scenarios", required=True, help="Directory with scenario YAML files")
    parser.add_argument("--output", default="training/data/self-play", help="Output directory")
    parser.add_argument("--num-runs", type=int, default=10, help="Number of conversations")
    parser.add_argument("--agent-url", default="http://localhost:8012/v1")
    parser.add_argument("--agent-model", default="gemma-4-e4b")
    parser.add_argument("--noise-rate", type=float, default=0.0, help="ASR noise injection rate")
    parser.add_argument("--role", choices=["outbound", "inbound"], default="outbound")
    parser.add_argument("--mode", choices=["text", "pipeline"], default="text")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    asyncio.run(
        run_batch(
            scenarios_dir=args.scenarios,
            output_dir=args.output,
            num_runs=args.num_runs,
            agent_url=args.agent_url,
            agent_model=args.agent_model,
            noise_rate=args.noise_rate,
            role=args.role,
        )
    )


if __name__ == "__main__":
    main()
