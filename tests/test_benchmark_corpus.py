import numpy as np
import pytest

from src.benchmark.corpus import TestCase, load_corpus, validate_corpus
from tests.conftest import write_random_wav as _write_dummy_wav


@pytest.fixture
def corpus_dir(tmp_path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("""
corpus_version: 1
categories:
  short: {description: "Short"}
  medium: {description: "Medium"}
suites:
  basic: [short]
  full: [short, medium]
cases:
  - id: short-001
    audio: short/hello.wav
    ground_truth: "Hello"
    category: short
  - id: medium-001
    audio: medium/weather.wav
    ground_truth: "What is the weather"
    category: medium
""")
    _write_dummy_wav(tmp_path / "short" / "hello.wav")
    _write_dummy_wav(tmp_path / "medium" / "weather.wav")
    return tmp_path


def test_load_corpus_all(corpus_dir):
    cases = load_corpus(corpus_dir)
    assert len(cases) == 2
    assert all(isinstance(c, TestCase) for c in cases)


def test_load_corpus_by_suite(corpus_dir):
    cases = load_corpus(corpus_dir, suite="basic")
    assert len(cases) == 1
    assert cases[0].id == "short-001"
    assert cases[0].ground_truth == "Hello"
    assert isinstance(cases[0].audio, np.ndarray)
    assert cases[0].audio.dtype == np.float32


def test_load_corpus_by_categories(corpus_dir):
    cases = load_corpus(corpus_dir, categories=["medium"])
    assert len(cases) == 1
    assert cases[0].id == "medium-001"


def test_validate_corpus_ok(corpus_dir):
    errors = validate_corpus(corpus_dir)
    assert len(errors) == 0


def test_validate_missing_audio(corpus_dir):
    (corpus_dir / "short" / "hello.wav").unlink()
    errors = validate_corpus(corpus_dir)
    assert len(errors) > 0
    assert "hello.wav" in errors[0]


def test_validate_empty_ground_truth(corpus_dir):
    manifest = corpus_dir / "manifest.yaml"
    text = manifest.read_text().replace('"Hello"', '""')
    manifest.write_text(text)
    errors = validate_corpus(corpus_dir)
    assert any("ground_truth" in e.lower() for e in errors)
