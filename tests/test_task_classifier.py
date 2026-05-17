"""Unit tests for task classification."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.task_classifier import classify_task, classify_with_confidence


def test_classifiers_agree_on_priority():
    """classify_task and classify_with_confidence must pick the same task."""
    samples = [
        "my password is secret",
        "write a python function to sort a list",
        "analyze and compare python vs rust for coding projects",
        "summarize this long document about machine learning",
        "quickly what is the capital of France?",
        "what is 2+2?",
    ]
    for text in samples:
        assert classify_task(text) == classify_with_confidence(text)["task"], repr(text)


def test_private_sensitive_wins():
    text = "my password is secret, write code"
    assert classify_task(text) == "private_sensitive"
    assert classify_with_confidence(text)["task"] == "private_sensitive"


def test_long_document_fallback():
    text = " ".join(["word"] * 600)
    assert classify_task(text) == "long_document"
