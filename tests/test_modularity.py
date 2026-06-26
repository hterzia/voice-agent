"""Modularity invariants — regression guards for the 2026-04-19 refactor.

Each function pins one structural rule. When they're all green, the refactor's
invariants hold; when they fail, a regression has a specific, named test to
point at.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"


def _imports_of(py_file: Path) -> set[str]:
    """Return the set of fully-qualified import targets in a .py file."""
    tree = ast.parse(py_file.read_text())
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                for alias in node.names:
                    imports.add(f"{node.module}.{alias.name}")
                imports.add(node.module)
    return imports


def _files_under(subpath: str) -> list[Path]:
    return list((SRC / subpath).rglob("*.py"))


# --- #6: supervisor and director modules no longer exist ---


def test_no_supervisor_or_director_module():
    assert not (SRC / "llm" / "supervisor.py").exists(), (
        "src/llm/supervisor.py must be deleted as part of the 2026-04-19 refactor"
    )
    assert not (SRC / "llm" / "director.py").exists(), (
        "src/llm/director.py must be deleted as part of the 2026-04-19 refactor"
    )


def test_app_config_has_no_supervisor_or_director_fields():
    from src.config import AppConfig

    cfg = AppConfig()
    assert not hasattr(cfg, "supervisor"), "AppConfig.supervisor must be removed"
    assert not hasattr(cfg, "director"), "AppConfig.director must be removed"


# --- Pipeline layering invariants ---


def test_pipeline_does_not_import_telephony():
    """`src/pipeline/` is product-agnostic; must not reach into telephony."""
    for py in _files_under("pipeline"):
        imports = _imports_of(py)
        leaks = {i for i in imports if i.startswith("src.telephony")}
        assert not leaks, f"{py.relative_to(SRC)} imports telephony: {leaks}"


def test_pipeline_does_not_import_conversation_manager():
    """Orchestrator no longer constructs a default ConversationManager inline.
    Callers (web, native, PhoneOrchestrator) pass one in."""
    for py in _files_under("pipeline"):
        imports = _imports_of(py)
        assert "src.llm.conversation" not in imports, (
            f"{py.relative_to(SRC)} imports src.llm.conversation — caller should inject ConversationManager instead"
        )


def test_pipeline_does_not_import_web():
    """Pipeline cannot reach into web product code."""
    for py in _files_under("pipeline"):
        imports = _imports_of(py)
        leaks = {i for i in imports if i.startswith("src.web")}
        assert not leaks, f"{py.relative_to(SRC)} imports web: {leaks}"


# --- Stage layering invariants (vad/asr/llm/tts are independent stages) ---


@pytest.mark.parametrize("stage", ["vad", "asr", "llm", "tts"])
def test_stage_does_not_import_pipeline_or_apps(stage):
    """Each stage (vad/asr/llm/tts) should only depend on itself + shared kernel
    (config/state/common/streaming). No upward reach into pipeline or apps."""
    for py in _files_under(stage):
        imports = _imports_of(py)
        leaks = {
            i
            for i in imports
            if i.startswith("src.pipeline")
            or i.startswith("src.web")
            or i.startswith("src.telephony")
        }
        assert not leaks, f"{py.relative_to(SRC)} (stage {stage}) leaks upward: {leaks}"


@pytest.mark.parametrize(
    "stage_a,stage_b",
    [
        ("vad", "asr"),
        ("vad", "llm"),
        ("vad", "tts"),
        ("asr", "vad"),
        ("asr", "llm"),
        ("asr", "tts"),
        ("llm", "vad"),
        ("llm", "asr"),
        ("llm", "tts"),
        ("tts", "vad"),
        ("tts", "asr"),
        ("tts", "llm"),
    ],
)
def test_stages_do_not_import_each_other(stage_a, stage_b):
    """Pipeline stages are sibling siblings; they shouldn't import each other.
    The orchestrator wires them together."""
    for py in _files_under(stage_a):
        imports = _imports_of(py)
        cross = {i for i in imports if i.startswith(f"src.{stage_b}.") or i == f"src.{stage_b}"}
        assert not cross, f"{py.relative_to(SRC)} ({stage_a}) imports from {stage_b}: {cross}"


# --- App layering invariants (web and telephony are sibling products) ---


def test_web_does_not_import_telephony():
    for py in _files_under("web"):
        imports = _imports_of(py)
        leaks = {i for i in imports if i.startswith("src.telephony")}
        assert not leaks, f"{py.relative_to(SRC)} (web) imports telephony: {leaks}"


def test_telephony_does_not_import_web():
    for py in _files_under("telephony"):
        imports = _imports_of(py)
        leaks = {i for i in imports if i.startswith("src.web")}
        assert not leaks, f"{py.relative_to(SRC)} (telephony) imports web: {leaks}"


# --- Diagnostics leaf invariant ---


def test_diagnostics_is_a_leaf():
    """`src/diagnostics/` is a low-level leaf: stdlib + numpy + httpx + the
    `src.audio.codec` util + its own intra-package modules only. It must never
    reach up into the pipeline, the products (web/telephony), or any stage
    package (vad/asr/llm/tts). Higher layers import *from* diagnostics."""
    forbidden_prefixes = (
        "src.pipeline",
        "src.web",
        "src.telephony",
        "src.vad",
        "src.asr",
        "src.llm",
        "src.tts",
    )
    for py in _files_under("diagnostics"):
        imports = _imports_of(py)
        leaks = {
            i for i in imports if any(i == p or i.startswith(p + ".") for p in forbidden_prefixes)
        }
        assert not leaks, f"{py.relative_to(SRC)} (diagnostics leaf) leaks upward: {leaks}"


# --- RAG leaf invariant ---


def test_rag_is_a_leaf():
    """`src/rag/` is a reusable retrieval leaf: stdlib + numpy +
    sentence-transformers + its own intra-package modules. It must never reach
    into the pipeline, the products (web/telephony), any stage (vad/asr/llm/tts),
    the tools/capability layer, the benchmark harness, or the operator console —
    higher layers import *from* rag. `src.config` IS permitted, but only in
    `src/rag/__main__` (the CLI resolves corpus/index paths); the engine modules
    take plain values and never import config."""
    forbidden_prefixes = (
        "src.pipeline",
        "src.web",
        "src.telephony",
        "src.vad",
        "src.asr",
        "src.llm",
        "src.tts",
        "src.tools",
        "src.benchmark",
        "src.operator",
    )
    for py in _files_under("rag"):
        imports = _imports_of(py)
        leaks = {
            i for i in imports if any(i == p or i.startswith(p + ".") for p in forbidden_prefixes)
        }
        assert not leaks, f"{py.relative_to(SRC)} (rag leaf) leaks upward: {leaks}"
        # src.config is allowed ONLY in the __main__ CLI entry point.
        if py.name != "__main__.py":
            cfg = {i for i in imports if i == "src.config" or i.startswith("src.config.")}
            assert not cfg, f"{py.relative_to(SRC)} (rag engine) must not import src.config: {cfg}"
