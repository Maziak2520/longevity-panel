import pytest
from unittest.mock import patch

from pydantic import BaseModel

import pipeline.llm as llm
from pipeline.cli_providers import ProviderError


class _R(BaseModel):
    x: int


def test_structured_extract_parses_and_delegates():
    with patch("pipeline.llm.structured_via_cli", return_value=_R(x=1)) as m:
        out = llm.structured_extract(
            "cli/openai-codex:gpt-6.1-sol", "sys", "usr", _R, 256)
    assert out.x == 1
    m.assert_called_once_with(
        "openai-codex", "gpt-6.1-sol", "sys", "usr", _R, 256)


def test_structured_extract_requires_exact_model():
    with patch("pipeline.llm.structured_via_cli") as m:
        with pytest.raises(ProviderError):
            llm.structured_extract("cli/openai-codex", "sys", "usr", _R, 256)
    m.assert_not_called()


def test_complete_text_parses_and_delegates():
    with patch("pipeline.llm.run_freeform", return_value="hi") as m:
        out = llm.complete_text("cli/openai-codex:gpt-6.1-sol", "prompt", 512, system="s")
    assert out == "hi"
    m.assert_called_once_with("openai-codex", "gpt-6.1-sol", "prompt", 512, "s")


def test_complete_text_default_system():
    with patch("pipeline.llm.run_freeform", return_value="ok") as m:
        llm.complete_text("cli/openai-codex:gpt-6.1-sol", "p", 128)
    m.assert_called_once_with("openai-codex", "gpt-6.1-sol", "p", 128, None)


def test_rejects_non_cli_model():
    with pytest.raises(ProviderError):
        llm.complete_text("openai/gpt-5.6-luna", "p", 128)
