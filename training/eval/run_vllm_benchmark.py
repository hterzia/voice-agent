"""Multi-model benchmark orchestrator using fresh vLLM docker containers per model.

Unlike run_benchmarks.py (which uses Unsloth BnB NF4 via serve_benchmark.py and
cannot fit 30B-class models on a 5090), this runner spins up a vLLM container per
model, runs all scripted scenarios via SelfPlayRunner, tears down, and moves on.

Reuses training.eval.self_play.SelfPlayRunner for scenario execution and
training.eval.score.score_conversation for Sonnet scoring.

Usage:
    .venv/bin/python -m training.eval.run_vllm_benchmark \\
        --config training/eval/gemma4_bakeoff.json \\
        --scenarios training/scenarios \\
        --output training/evaluations/gemma4-bakeoff \\
        --port 8044
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from training.eval.scenarios import load_scenarios

log = logging.getLogger(__name__)


def _find_host_nvidia_lib(name: str) -> str:
    """Return the absolute versioned path of a host NVIDIA library."""
    import glob

    matches = sorted(glob.glob(f"/usr/lib/x86_64-linux-gnu/{name}.*.*.*"))
    if not matches:
        raise RuntimeError(f"host library {name} not found")
    return matches[-1]


# Driver libraries nvidia-container-cli normally injects. Each entry is
# (host-lib-name, container-path). The container path is where the image
# (or downstream loaders) expects to find the SONAME.
_NVIDIA_DRIVER_LIBS = [
    ("libcuda.so", "libcuda.so.1"),
    ("libnvidia-ml.so", "libnvidia-ml.so.1"),
    ("libnvidia-ptxjitcompiler.so", "libnvidia-ptxjitcompiler.so.1"),
    ("libnvidia-nvvm.so", "libnvidia-nvvm.so.4"),
]


def _nvidia_driver_mounts() -> list[str]:
    """Return `-v host:container:ro` arg pairs for all needed driver libs."""
    out: list[str] = []
    for host_name, container_name in _NVIDIA_DRIVER_LIBS:
        try:
            host_path = _find_host_nvidia_lib(host_name)
        except RuntimeError:
            log.warning("Skipping missing host lib %s", host_name)
            continue
        out.extend(["-v", f"{host_path}:/usr/lib/x86_64-linux-gnu/{container_name}:ro"])
    return out


def docker_run_llamacpp(
    model_path: str,
    gpus: str,
    port: int,
    container_name: str,
    image: str,
    hf_cache: str,
    ctx_size: int = 4096,
    extra_args: list[str] | None = None,
) -> str:
    """Launch a llama.cpp server container on a single GPU.

    Uses raw /dev/nvidia* device mounts + bind-mounted host libcuda/libnvidia-ml,
    bypassing nvidia-container-cli entirely. Necessary when NVML is poisoned by
    a dropped GPU (the usual `--gpus` path fails with "nvml error: unknown error").

    `gpus` must be a single device index (e.g. "1"). Multi-GPU not supported here.
    """
    if "," in gpus:
        raise ValueError("llamacpp path supports single GPU only")
    cmd = [
        "docker",
        "run",
        "-d",
        "--rm",
        "--name",
        container_name,
        "--device",
        f"/dev/nvidia{gpus}:/dev/nvidia0",
        "--device",
        "/dev/nvidiactl",
        "--device",
        "/dev/nvidia-uvm",
        "--device",
        "/dev/nvidia-uvm-tools",
        "--device",
        "/dev/nvidia-modeset",
        *_nvidia_driver_mounts(),
        "-e",
        "LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu",
        "--ipc=host",
        "-v",
        f"{hf_cache}:/root/.cache/huggingface",
        "-p",
        f"{port}:{port}",
        image,
        "-m",
        model_path,
        "-ngl",
        "99",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "--alias",
        container_name,
        "--jinja",
    ]
    if extra_args:
        cmd.extend(extra_args)
    log.info("Starting llama.cpp container: %s (GPU %s)", container_name, gpus)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"docker run failed: {result.stderr}")
    return result.stdout.strip()


def docker_run_vllm(
    model_id: str,
    gpus: str,
    tp: int,
    port: int,
    container_name: str,
    image: str,
    hf_cache: str,
    max_model_len: int = 4096,
    gpu_mem_util: float = 0.90,
    extra_args: list[str] | None = None,
    raw_devices: bool = False,
) -> str:
    """Launch a vLLM container serving `model_id`. Returns the container ID.

    When raw_devices=True, bypasses nvidia-container-cli by bind-mounting
    /dev/nvidiaN device nodes and the host libcuda/libnvml. Required when
    NVML is poisoned (e.g., a GPU has dropped off the PCIe bus). Single-GPU only.
    """
    if raw_devices:
        if "," in gpus or tp > 1:
            raise ValueError("raw_devices supports single GPU only")
        gpu_args = [
            "--device",
            f"/dev/nvidia{gpus}:/dev/nvidia0",
            "--device",
            "/dev/nvidiactl",
            "--device",
            "/dev/nvidia-uvm",
            "--device",
            "/dev/nvidia-uvm-tools",
            "--device",
            "/dev/nvidia-modeset",
            *_nvidia_driver_mounts(),
            "-e",
            "LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu",
        ]
    else:
        # Multi-GPU via --gpus needs inner quotes in the value, otherwise docker
        # parses `device=1,2` as `device=1` + count=2 and errors with
        # "cannot set both Count and DeviceIDs on device request".
        gpu_value = f'"device={gpus}"' if "," in gpus else f"device={gpus}"
        gpu_args = ["--gpus", gpu_value]
    cmd = [
        "docker",
        "run",
        "-d",
        "--rm",
        "--name",
        container_name,
        *gpu_args,
        "--ipc=host",
        "-v",
        f"{hf_cache}:/root/.cache/huggingface",
        "-p",
        f"{port}:{port}",
        "-e",
        "HF_HOME=/root/.cache/huggingface",
        image,
        "--model",
        model_id,
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--max-model-len",
        str(max_model_len),
        "--port",
        str(port),
        "--host",
        "0.0.0.0",
        "--trust-remote-code",
        "--served-model-name",
        container_name,
    ]
    if tp > 1:
        cmd.extend(["--tensor-parallel-size", str(tp)])
    if extra_args:
        cmd.extend(extra_args)
    log.info("Starting container: %s", container_name)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"docker run failed: {result.stderr}")
    return result.stdout.strip()


def wait_for_health(port: int, container_name: str, timeout: int = 900) -> bool:
    """Poll /health until ready or timeout. Returns True on success."""
    url = f"http://localhost:{port}/health"
    t0 = time.monotonic()
    last_log = t0
    consecutive_inspect_failures = 0
    # Short grace period for docker to register container
    time.sleep(2)
    while time.monotonic() - t0 < timeout:
        try:
            resp = httpx.get(url, timeout=3)
            if resp.status_code == 200:
                log.info("✓ %s ready after %.0fs", container_name, time.monotonic() - t0)
                return True
        except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
            pass
        rc = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Status}}", container_name],
            capture_output=True,
            text=True,
        )
        status = rc.stdout.strip() if rc.returncode == 0 else ""
        if rc.returncode != 0:
            consecutive_inspect_failures += 1
            if consecutive_inspect_failures >= 5:
                log.error(
                    "Container %s not found after %d inspect retries",
                    container_name,
                    consecutive_inspect_failures,
                )
                return False
        else:
            consecutive_inspect_failures = 0
            if status in ("exited", "dead", "removing"):
                log.error("Container %s in state %r", container_name, status)
                rc2 = subprocess.run(
                    ["docker", "logs", "--tail", "60", container_name],
                    capture_output=True,
                    text=True,
                )
                log.error("Container logs:\n%s", rc2.stdout[-2000:] + rc2.stderr[-2000:])
                return False
        if time.monotonic() - last_log > 20:
            log.info(
                "  ...waiting for %s (%.0fs elapsed, status=%s)",
                container_name,
                time.monotonic() - t0,
                status or "?",
            )
            last_log = time.monotonic()
        time.sleep(3)
    log.error("Timeout waiting for %s", container_name)
    return False


def stop_container(container_name: str) -> None:
    """Gracefully stop a running container and wait for GPU memory release."""
    log.info("Stopping %s", container_name)
    subprocess.run(["docker", "stop", "-t", "10", container_name], capture_output=True, timeout=30)
    # Wait a moment for VRAM to actually free
    time.sleep(5)


async def run_one_model(
    model_cfg: dict,
    scenarios: list[dict],
    port: int,
    image: str,
    hf_cache: str,
    repeats: int = 1,
) -> list[dict]:
    """Spin up container, run all scenarios, tear down."""
    from training.eval.self_play import SelfPlayRunner

    name = model_cfg["name"]
    container = f"bench-{name}"
    # Ensure no stale container with the same name
    subprocess.run(["docker", "rm", "-f", container], capture_output=True, timeout=20)

    engine = model_cfg.get("engine", "vllm")
    try:
        if engine == "llamacpp":
            docker_run_llamacpp(
                model_path=model_cfg["model_path"],
                gpus=model_cfg["gpus"],
                port=port,
                container_name=container,
                image=model_cfg.get("image", "ghcr.io/ggml-org/llama.cpp:server-cuda"),
                hf_cache=hf_cache,
                ctx_size=model_cfg.get("max_model_len", 4096),
                extra_args=model_cfg.get("extra_args"),
            )
        else:
            docker_run_vllm(
                model_id=model_cfg["model_id"],
                gpus=model_cfg["gpus"],
                tp=model_cfg.get("tp", 1),
                port=port,
                container_name=container,
                image=image,
                hf_cache=hf_cache,
                max_model_len=model_cfg.get("max_model_len", 4096),
                gpu_mem_util=model_cfg.get("gpu_memory_utilization", 0.90),
                extra_args=model_cfg.get("extra_args"),
                raw_devices=model_cfg.get("raw_devices", False),
            )
    except Exception as e:
        log.error("Failed to start container %s: %s", container, e)
        return [
            {
                "model": name,
                "scenario": s.get("name", "?"),
                "error": f"docker run failed: {e}",
                "transcript": [],
                "_category": s.get("_category", "unknown"),
                "_repeat_idx": r,
            }
            for s in scenarios
            for r in range(repeats)
        ]

    try:
        if not wait_for_health(port, container, timeout=900):
            return [
                {
                    "model": name,
                    "scenario": s.get("name", "?"),
                    "error": "server failed to start",
                    "transcript": [],
                    "_category": s.get("_category", "unknown"),
                    "_repeat_idx": r,
                }
                for s in scenarios
                for r in range(repeats)
            ]

        runner = SelfPlayRunner(
            agent_url=f"http://localhost:{port}/v1",
            agent_model=container,
            role="outbound",
        )

        convos: list[dict] = []
        try:
            total = len(scenarios) * repeats
            n = 0
            for r in range(repeats):
                for _i, scenario in enumerate(scenarios):
                    n += 1
                    log.info(
                        "[%s] %d/%d (rep %d): %s", name, n, total, r + 1, scenario.get("name", "?")
                    )
                    try:
                        result = await runner.run_scenario(scenario)
                    except Exception as e:
                        log.error("  scenario failed: %s", e)
                        result = {
                            "scenario": scenario.get("name", "?"),
                            "error": str(e),
                            "transcript": [],
                        }
                    result["model"] = name
                    result["_category"] = scenario.get("_category", "unknown")
                    result["_repeat_idx"] = r
                    convos.append(result)
            return convos
        finally:
            await runner.close()
    finally:
        stop_container(container)


async def score_all(convos: list[dict], model: str) -> None:
    from training.eval.score import score_conversation

    sem = asyncio.Semaphore(5)

    async def _score(c: dict) -> None:
        async with sem:
            if "error" in c and not c.get("transcript"):
                c["score"] = {"overall_score": 0.0, "error": c["error"]}
                return
            try:
                s = await score_conversation(c, model=model)
            except Exception as e:
                s = {"overall_score": 0.0, "error": str(e)}
            c["score"] = s
            log.info(
                "  %s / %s → %.2f",
                c.get("model", "?"),
                c.get("scenario", "?"),
                s.get("overall_score", 0.0),
            )

    await asyncio.gather(*[_score(c) for c in convos])


def print_and_save(
    all_results: dict[str, list[dict]],
    output_dir: Path,
    model_order: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}
    for name, convos in all_results.items():
        scores = [
            c["score"]["overall_score"]
            for c in convos
            if "score" in c and "error" not in c.get("score", {})
        ]
        errors = sum(1 for c in convos if "error" in c.get("score", {}))
        summary[name] = {
            "avg_score": round(sum(scores) / len(scores), 3) if scores else 0.0,
            "scored": len(scores),
            "errors": errors,
            "min": round(min(scores), 3) if scores else 0.0,
            "max": round(max(scores), 3) if scores else 0.0,
        }

    categories: dict[str, dict[str, list[float]]] = {}
    for name, convos in all_results.items():
        for c in convos:
            cat = c.get("_category", "unknown")
            categories.setdefault(cat, {}).setdefault(name, [])
            if "score" in c and "error" not in c.get("score", {}):
                categories[cat][name].append(c["score"]["overall_score"])

    print("\n" + "=" * 80)
    print("  GEMMA 4 vs QWEN 3 BAKE-OFF  (27 scripted scenarios, BF16)")
    print("=" * 80)
    print(f"{'Model':<28} {'Avg':>8} {'Min':>8} {'Max':>8} {'Scored':>8} {'Err':>6}")
    print("-" * 68)
    for name in model_order:
        s = summary.get(name, {})
        print(
            f"{name:<28} {s.get('avg_score', 0):>8.3f} "
            f"{s.get('min', 0):>8.3f} {s.get('max', 0):>8.3f} "
            f"{s.get('scored', 0):>8d} {s.get('errors', 0):>6d}"
        )

    print(f"\n{'Category':<18}", end="")
    for name in model_order:
        print(f" {name[:12]:>13}", end="")
    print()
    print("-" * (18 + 14 * len(model_order)))
    for cat in sorted(categories):
        print(f"{cat:<18}", end="")
        for name in model_order:
            vals = categories[cat].get(name, [])
            avg = sum(vals) / len(vals) if vals else 0.0
            print(f" {avg:>13.3f}", end="")
        print()

    report = {
        "summary": summary,
        "categories": {
            cat: {name: round(sum(v) / len(v), 3) if v else 0.0 for name, v in models.items()}
            for cat, models in categories.items()
        },
        "model_order": model_order,
    }
    with open(output_dir / "benchmark_results.json", "w") as f:
        json.dump(report, f, indent=2)
    for name, convos in all_results.items():
        with open(output_dir / f"conversations_{name}.json", "w") as f:
            json.dump(convos, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {output_dir}/")


async def main_async(args):
    with open(args.config) as f:
        models = json.load(f)

    scenarios = load_scenarios(args.scenarios)
    log.info(
        "Loaded %d scenarios across %d categories",
        len(scenarios),
        len({s["_category"] for s in scenarios}),
    )

    all_results: dict[str, list[dict]] = {}
    for model_cfg in models:
        name = model_cfg["name"]
        print(f"\n{'─' * 70}")
        mid = model_cfg.get("model_id") or model_cfg.get("model_path", "?")
        print(
            f"  MODEL: {name}   ({mid})   "
            f"GPUs={model_cfg['gpus']} TP={model_cfg.get('tp', 1)} "
            f"engine={model_cfg.get('engine', 'vllm')}"
        )
        print(f"{'─' * 70}")
        convos = await run_one_model(
            model_cfg,
            scenarios,
            args.port,
            args.image,
            args.hf_cache,
            repeats=args.repeats,
        )
        all_results[name] = convos
        # Intermediate save so a crash doesn't lose everything
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / f"conversations_{name}.json", "w") as f:
            json.dump(convos, f, indent=2, ensure_ascii=False)
        log.info("[%s] Saved %d conversations", name, len(convos))

    all_convos = [c for convos in all_results.values() for c in convos]
    if args.skip_scoring:
        print(
            f"\n--skip-scoring set — saved {len(all_convos)} conversations, "
            f"run score_via_cli.py to score them."
        )
        for c in all_convos:
            if not c.get("score"):
                c["score"] = {"overall_score": 0.0, "skipped": True}
        return  # skip the summary table; score_via_cli.py produces it
    print(f"\nScoring {len(all_convos)} conversations with {args.scoring_model}...")
    await score_all(all_convos, args.scoring_model)
    print_and_save(all_results, Path(args.output), [m["name"] for m in models])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", required=True, help="JSON list: [{name, model_id, gpus, tp, extra_args?}]"
    )
    parser.add_argument("--scenarios", default="training/scenarios")
    parser.add_argument("--output", default="training/evaluations/gemma4-bakeoff")
    parser.add_argument("--port", type=int, default=8044)
    parser.add_argument("--image", default="vllm/vllm-openai:gemma4")
    parser.add_argument("--hf-cache", default="/mnt/nvme_fast/resources/models/hf-cache")
    parser.add_argument("--scoring-model", default="claude-sonnet-4-6")
    parser.add_argument(
        "--skip-scoring",
        action="store_true",
        help="Skip Sonnet scoring — use score_via_cli.py later",
    )
    parser.add_argument(
        "--repeats", type=int, default=1, help="Run each scenario N times (for variance estimation)"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # Clean-exit handler so SIGINT stops the current container
    def _sigint(_sig, _frm):
        log.warning("Interrupted — stopping any running bench-* containers")
        subprocess.run("docker ps -q --filter name=bench- | xargs -r docker stop", shell=True)
        sys.exit(130)

    signal.signal(signal.SIGINT, _sigint)

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
