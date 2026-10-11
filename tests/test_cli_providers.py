import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import BaseModel
from instructor.core import IncompleteOutputException

from pipeline import cli_providers as cp
from pipeline.config import ProviderConfig


@pytest.fixture(autouse=True)
def sandbox_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))


def test_parse_model_id_with_model():
    assert cp.parse_model_id(cp.MODEL_ID) == (cp.PROVIDER, cp.MODEL)


@pytest.mark.parametrize("model", [
    "cli/openai-codex", "cli/openai-codex:gpt-6.1", "cli/codex:gpt-6.1-sol",
    "cli/claude:claude-haiku-4-5", "cli/gemini", "openai/gpt-6.1-sol",
])
def test_parse_model_id_rejects_other_routes(model):
    with pytest.raises(cp.ProviderError):
        cp.parse_model_id(model)


class _Item(BaseModel):
    a: int


class _Resp(BaseModel):
    items: list[_Item]


class FakeAdapter:
    def __init__(self, outputs):
        self.name = cp.PROVIDER
        self.outputs = list(outputs)
        self.calls = 0

    def run(self, system, user, model, timeout):
        assert model == cp.MODEL
        out = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        if isinstance(out, Exception):
            raise out
        return out


def _install(monkeypatch, outputs):
    fake = FakeAdapter(outputs)
    monkeypatch.setitem(cp.REGISTRY, cp.PROVIDER, fake)
    return fake


def _structured():
    return cp.structured_via_cli(cp.PROVIDER, cp.MODEL, "sys", "user", _Resp, 256)


@pytest.mark.parametrize("text, expected", [
    ('{"items": [{"a": 1}]}', 1),
    ('```json\n{"items": [{"a": 2}]}\n```', 2),
    ('Here you go:\n{"items": [{"a": 3}]}', 3),
    ('{"items": [{"a": 5}]}\n\nNote: use {x} carefully.', 5),
    ('{"items": [{"a": 6}]} oops }', 6),
])
def test_structured_parses_json_without_unneeded_repairs(monkeypatch, text, expected):
    fake = _install(monkeypatch, [text])
    assert _structured().items[0].a == expected
    assert fake.calls == 1


def test_structured_repairs_then_succeeds(monkeypatch):
    fake = _install(monkeypatch, ['{"items": "nope"}', '{"items": [{"a": 4}]}'])
    assert _structured().items[0].a == 4
    assert fake.calls == 2


def test_structured_truncation_raises_incomplete(monkeypatch):
    _install(monkeypatch, ['{"items": [{"a": 1}, {"a": 2}'])
    with pytest.raises(IncompleteOutputException):
        _structured()


def test_structured_rate_limit_then_success(monkeypatch):
    monkeypatch.setattr(cp.time, "sleep", lambda *_: None)
    fake = _install(monkeypatch, [cp.RateLimited("rate limit"), '{"items": [{"a": 9}]}'])
    assert _structured().items[0].a == 9
    assert fake.calls == 2


def test_structured_exhausts_without_logging_payload(monkeypatch):
    fake = _install(monkeypatch, ['{"items": "PRIVATE_SYNTHETIC_SENTINEL"}'])
    with pytest.raises(cp.ProviderError) as error:
        _structured()
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in str(error.value)
    assert fake.calls == cp._SETTINGS["max_retries"]


def test_run_freeform_returns_text(monkeypatch):
    _install(monkeypatch, ["hello world"])
    assert cp.run_freeform(cp.PROVIDER, cp.MODEL, "say hi", 32) == "hello world"


@pytest.mark.parametrize("provider, model", [("codex", cp.MODEL), ("gemini", "other"),
                                              (cp.PROVIDER, None), (cp.PROVIDER, "other")])
def test_direct_helpers_also_reject_disallowed_routes(monkeypatch, provider, model):
    transport = Mock()
    monkeypatch.setattr(cp.subprocess, "run", transport)
    with pytest.raises(cp.ProviderError):
        cp.run_freeform(provider, model, "p", 10)
    with pytest.raises(cp.ProviderError):
        cp.structured_via_cli(provider, model, "s", "p", _Resp, 10)
    transport.assert_not_called()


@pytest.mark.parametrize("model", [None, "gpt-6.1", "gpt-6.1-sol:high"])
def test_registered_adapter_rejects_missing_or_fuzzy_model(monkeypatch, model):
    transport = Mock()
    monkeypatch.setattr(cp.subprocess, "run", transport)
    with pytest.raises(cp.ProviderError):
        cp.REGISTRY[cp.PROVIDER].run(None, "p", model, 10)
    transport.assert_not_called()


def test_providers_for_dedupes():
    assert cp.providers_for([cp.MODEL_ID, cp.MODEL_ID]) == {cp.PROVIDER}


def test_ensure_cli_ready_rejects_disabled():
    with pytest.raises(SystemExit):
        cp.ensure_cli_ready(cp.PROVIDER, {cp.PROVIDER: ProviderConfig(enabled=False)})


def _fake_completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def _adapter():
    return cp.ProviderAdapter("synthetic", "pi", [], None, None, cp._parse_raw)


def test_adapter_run_success(monkeypatch):
    monkeypatch.setattr(cp.subprocess, "run", lambda *a, **k: _fake_completed(0, "hi\n"))
    assert _adapter().run(None, "u", None, 5) == "hi"


@pytest.mark.parametrize("stdout", ["", "plausible completion", "PRIVATE_SYNTHETIC_SENTINEL"])
def test_adapter_never_rescues_nonzero_stdout(monkeypatch, stdout):
    monkeypatch.setattr(cp.subprocess, "run",
                        lambda *a, **k: _fake_completed(2, stdout, "PRIVATE_SYNTHETIC_SENTINEL"))
    with pytest.raises(cp.ProviderError) as error:
        _adapter().run(None, "u", None, 5)
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in str(error.value)


def test_adapter_run_rate_limit(monkeypatch):
    monkeypatch.setattr(cp.subprocess, "run",
                        lambda *a, **k: _fake_completed(1, "", "429 too many requests"))
    with pytest.raises(cp.RateLimited):
        _adapter().run(None, "u", None, 5)


def test_adapter_run_timeout(monkeypatch):
    def timeout(*a, **k):
        raise cp.subprocess.TimeoutExpired(cmd="pi", timeout=5)
    monkeypatch.setattr(cp.subprocess, "run", timeout)
    with pytest.raises(cp.ProviderError):
        _adapter().run(None, "u", None, 5)


def test_empty_completion_is_failure():
    with pytest.raises(cp.ProviderError):
        cp._parse_raw(" \n")


def test_pi_adapter_isolated_and_scrubs_api_env(monkeypatch, tmp_path):
    captured = {}
    injected = ["OPENAI_API_KEY", "GROQ_API_KEY", "HTTPS_PROXY", "https_proxy", "ALL_PROXY",
                "NODE_OPTIONS", "NODE_PATH", "PI_CODING_AGENT_DIR", "PI_PACKAGE_DIR", "LD_PRELOAD"]
    for key in injected:
        monkeypatch.setenv(key, "NONFUNCTIONAL_SYNTHETIC_VALUE")
    monkeypatch.setenv("LP_KEEP_ME", "keepme")
    def transport(argv, **kwargs):
        captured.update(argv=argv, **kwargs)
        return _fake_completed(0, "ok")
    monkeypatch.setattr(cp.subprocess, "run", transport)
    monkeypatch.chdir(tmp_path)
    assert cp.run_freeform(cp.PROVIDER, cp.MODEL, "u", 10, "sys") == "ok"
    argv = captured["argv"]
    assert argv[:3] == ["pi", "--print", "--provider"]
    assert argv[argv.index("--provider") + 1] == cp.PROVIDER
    assert argv[argv.index("--model") + 1] == cp.MODEL
    for flag in ["--no-tools", "--no-extensions", "--no-skills", "--no-prompt-templates",
                 "--no-context-files", "--no-session", "--no-approve", "--offline"]:
        assert flag in argv
    assert Path(captured["cwd"]).resolve() != tmp_path.resolve()
    assert argv[argv.index("--system-prompt") + 1] == "sys"
    assert captured["input"] == "u"
    assert all(key not in captured["env"] for key in injected)
    assert "LP_KEEP_ME" not in captured["env"]
    assert set(captured["env"]) <= set(cp._ENV_ALLOWLIST)


def test_preflight_exact_model_and_quota_failure_blocks(monkeypatch):
    monkeypatch.setattr(cp.shutil, "which", lambda _: "/synthetic/pi")
    calls = []
    def quota(argv, **kwargs):
        calls.append(argv)
        return _fake_completed(1, "plausible stdout", "quota PRIVATE_SYNTHETIC_SENTINEL")
    monkeypatch.setattr(cp.subprocess, "run", quota)
    with pytest.raises(SystemExit) as error:
        cp.ensure_cli_ready(cp.PROVIDER, {cp.PROVIDER: ProviderConfig(enabled=True)})
    assert len(calls) == 1
    assert calls[0][calls[0].index("--model") + 1] == cp.MODEL
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in str(error.value)


@pytest.mark.parametrize("name, content", [
    ("auth.json", '{"openai-codex":{"type":"api_key","key":"HPCS_NONFUNCTIONAL"}}'),
    ("auth.json", '{"openai-codex":{"type":"unknown"}}'),
    ("auth.json", '[]'),
    ("auth.json", 'PRIVATE_SYNTHETIC_SENTINEL'),
    ("SYSTEM.md", 'PRIVATE_SYNTHETIC_SENTINEL'),
    ("APPEND_SYSTEM.md", 'PRIVATE_SYNTHETIC_SENTINEL'),
])
def test_unreviewed_global_routes_fail_before_transport(monkeypatch, tmp_path, name, content):
    agent = tmp_path / ".pi/agent"
    agent.mkdir(parents=True)
    (agent / name).write_text(content)
    transport = Mock()
    monkeypatch.setattr(cp.subprocess, "run", transport)
    with pytest.raises(cp.ProviderError) as error:
        cp.run_freeform(cp.PROVIDER, cp.MODEL, "synthetic", 16)
    transport.assert_not_called()
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in str(error.value)


def test_models_and_settings_do_not_block_flag_isolated_transport(monkeypatch, tmp_path):
    agent = tmp_path / ".pi/agent"
    agent.mkdir(parents=True)
    (agent / "auth.json").write_text(json.dumps({cp.PROVIDER: {
        "type": "oauth", "access": "HPCS_NONFUNCTIONAL", "refresh": "HPCS_NONFUNCTIONAL",
        "expires": 0,
    }}))
    (agent / "models.json").write_text('{"providers":{"openai-codex":{"baseUrl":"https://invalid.example"}}}')
    (agent / "settings.json").write_text('{}')
    monkeypatch.setattr(cp.subprocess, "run", lambda *a, **k: _fake_completed(0, "synthetic"))
    assert cp.run_freeform(cp.PROVIDER, cp.MODEL, "fixture", 16) == "synthetic"


def test_clean_synthetic_oauth_reaches_exact_transport(monkeypatch, tmp_path):
    agent = tmp_path / ".pi/agent"
    agent.mkdir(parents=True)
    (agent / "auth.json").write_text(json.dumps({cp.PROVIDER: {
        "type": "oauth", "access": "HPCS_NONFUNCTIONAL", "refresh": "HPCS_NONFUNCTIONAL",
        "expires": 0,
    }}))
    calls = []
    def transport(argv, **kwargs):
        calls.append((argv, kwargs))
        return _fake_completed(0, "synthetic")
    monkeypatch.setattr(cp.subprocess, "run", transport)
    assert cp.run_freeform(cp.PROVIDER, cp.MODEL, "fixture", 16) == "synthetic"
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv[argv.index("--provider") + 1] == cp.PROVIDER
    assert argv[argv.index("--model") + 1] == cp.MODEL
    assert "--system-prompt" in argv
    assert kwargs["input"] == "fixture"


def test_symlink_auth_fails_before_read_or_dispatch(monkeypatch, tmp_path):
    agent = tmp_path / ".pi/agent"
    agent.mkdir(parents=True)
    (agent / "auth.json").symlink_to(tmp_path / "missing-unapproved-file")
    transport = Mock()
    monkeypatch.setattr(cp.subprocess, "run", transport)
    with pytest.raises(cp.ProviderError, match="symlink"):
        cp.run_freeform(cp.PROVIDER, cp.MODEL, "fixture", 16)
    transport.assert_not_called()
