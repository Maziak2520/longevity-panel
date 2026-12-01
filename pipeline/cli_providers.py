"""Isolated Pi completions for cli/openai-codex:gpt-6.1-sol.

Transport and credential provenance require separate installed-runtime verification.
Structured output retains schema repair and the extractor's truncation split fallback.
"""
from __future__ import annotations
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar

from instructor.core import IncompleteOutputException
from pydantic import BaseModel, ValidationError

log = logging.getLogger("pipeline.cli")
T = TypeVar("T", bound=BaseModel)

_SETTINGS = {"timeout_s": 180, "max_retries": 3, "rate_retries": 4, "deadline": None}
_MAX_RATE_RETRIES = 4  # default provider-level attempts; see configure(rate_retries=)
PROVIDER = "openai-codex"
MODEL = "gpt-6.1-sol"
MODEL_ID = f"cli/{PROVIDER}:{MODEL}"
_NEUTRAL_CWD = tempfile.gettempdir()

_ENV_ALLOWLIST = ("HOME", "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TMP", "TEMP", "TZ")


class ProviderError(RuntimeError):
    """CLI failed in a non-retryable way (bad invocation, auth, no adapter)."""


class RateLimited(ProviderError):
    """CLI reported a usage/rate limit — retry after backoff."""


class DeadlineExceeded(ProviderError):
    """The run's overall wall-clock deadline passed; no further CLI calls."""


def configure(timeout_s: int | None = None, max_retries: int | None = None,
              rate_retries: int | None = None) -> None:
    if timeout_s is not None:
        _SETTINGS["timeout_s"] = int(timeout_s)
    if max_retries is not None:
        _SETTINGS["max_retries"] = int(max_retries)
    if rate_retries is not None:
        _SETTINGS["rate_retries"] = max(1, int(rate_retries))


def set_deadline(deadline: float | None) -> None:
    """Set (or clear) a time.monotonic() deadline that bounds every CLI call."""
    _SETTINGS["deadline"] = deadline


def _remaining() -> float | None:
    deadline = _SETTINGS["deadline"]
    return None if deadline is None else deadline - time.monotonic()


def parse_model_id(model_id: str) -> tuple[str, str | None]:
    """Reject alternate, legacy, omitted or fuzzy models before dispatch."""
    if model_id != MODEL_ID:
        raise ProviderError(f"Only {MODEL_ID} is permitted")
    return PROVIDER, MODEL


_RATE_RE = re.compile(
    r"rate.?limit|usage limit|session limit|quota|429|too many requests|"
    r"try again later|5-hour",
    re.IGNORECASE,
)


def _is_rate_limit(msg: str) -> bool:
    return bool(_RATE_RE.search(msg or ""))


def _validate_agent_config() -> None:
    """Reject unreviewed global resources and stored non-OAuth routes.

    Missing credentials remain Pi's readiness error; this is not provenance proof.
    """
    agent = Path.home() / ".pi/agent"
    if any(p.is_symlink() for p in (agent, *agent.parents)):
        raise ProviderError("Unverified Pi configuration symlink")
    for name in ("SYSTEM.md", "APPEND_SYSTEM.md"):
        path = agent / name
        if path.exists() or path.is_symlink():
            raise ProviderError("Unreviewed global Pi prompt configuration; completion refused")
    auth = agent / "auth.json"
    if auth.is_symlink():
        raise ProviderError("Unverified Pi credential symlink")
    if auth.exists():
        try:
            data = json.loads(auth.read_text())
            credential = data.get(PROVIDER) if isinstance(data, dict) else None
            if not isinstance(credential, dict) or credential.get("type") != "oauth":
                raise ProviderError("Subscription OAuth credential required")
        except (OSError, ValueError):
            raise ProviderError("Invalid Pi credential configuration") from None


@dataclass
class ProviderAdapter:
    name: str
    binary: str
    flags: list[str]
    model_flag: str | None
    system_flag: str | None
    parse: Callable[[str], str]
    cwd: str | None = None

    def run(self, system: str | None, user: str, model: str | None, timeout: int) -> str:
        if self.name == PROVIDER:
            parse_model_id(f"cli/{PROVIDER}:{model or ''}")
            _validate_agent_config()
            system = system or "Complete the supplied task. Do not use external resources."
        argv = [self.binary, *self.flags]
        if model and self.model_flag:
            argv += [self.model_flag, model]
        if system and self.system_flag:
            argv += [self.system_flag, system]
            stdin = user
        else:
            stdin = f"{system}\n\n{user}" if system else user
        env = {k: os.environ[k] for k in _ENV_ALLOWLIST if k in os.environ}
        try:
            proc = subprocess.run(
                argv, input=stdin, capture_output=True, text=True,
                timeout=timeout, cwd=self.cwd, env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProviderError(f"{self.name} timed out after {timeout}s") from exc
        if proc.returncode == 0:
            return self.parse(proc.stdout)
        if _is_rate_limit(proc.stderr) or _is_rate_limit(proc.stdout):
            raise RateLimited(f"{self.name} rate-limited (exit {proc.returncode})")
        raise ProviderError(f"{self.name} exited {proc.returncode}")


def _parse_raw(stdout: str) -> str:
    text = stdout.strip()
    if not text:
        raise ProviderError("Empty CLI completion")
    return text


REGISTRY: dict[str, ProviderAdapter] = {
    PROVIDER: ProviderAdapter(
        PROVIDER, "pi",
        ["--print", "--provider", PROVIDER, "--no-tools", "--no-extensions",
         "--no-skills", "--no-prompt-templates", "--no-context-files",
         "--no-session", "--no-approve", "--offline"],
        "--model", "--system-prompt", _parse_raw, cwd=_NEUTRAL_CWD,
    ),
}


def _adapter(provider: str, model: str | None) -> ProviderAdapter:
    parse_model_id(f"cli/{provider}:{model or ''}")
    try:
        return REGISTRY[provider]
    except KeyError:
        raise ProviderError(
            f"No CLI adapter for provider {provider!r}. Known: {', '.join(REGISTRY)}"
        )


def _run_with_backoff(adapter: ProviderAdapter, system: str | None,
                      user: str, model: str | None) -> str:
    attempts = _SETTINGS["rate_retries"]
    delay = 30
    for i in range(attempts):
        timeout = _SETTINGS["timeout_s"]
        remaining = _remaining()
        if remaining is not None:
            if remaining <= 0:
                raise DeadlineExceeded(f"{adapter.name}: run deadline passed")
            timeout = max(1, min(timeout, int(remaining)))
        try:
            return adapter.run(system, user, model, timeout)
        except RateLimited:
            if i == attempts - 1:
                raise
            remaining = _remaining()
            if remaining is not None and remaining <= delay:
                # Sleeping would overrun the run deadline; surface the limit now.
                raise
            log.warning("%s rate-limited; backing off %ss", adapter.name, delay)
            time.sleep(delay)
            delay = min(delay * 2, 600)
        except ProviderError as exc:
            remaining = _remaining()
            if remaining is not None and remaining <= 0:
                raise DeadlineExceeded(f"{adapter.name}: run deadline passed") from exc
            raise
    raise ProviderError(f"{adapter.name}: rate-limit retries exhausted")


_FENCE = re.compile(r"```(?:json)?", re.IGNORECASE)


def _extract_json(text: str) -> str:
    """Return the first balanced JSON value (object/array), trimming leading
    fences/prose and any trailing prose. If the value never closes (truncated),
    return from the opening bracket to end-of-string so _balanced() flags it."""
    t = _FENCE.sub("", text).replace("```", "").strip()
    starts = [i for i in (t.find("{"), t.find("[")) if i != -1]
    if not starts:
        return ""
    start = min(starts)
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(t)):
        ch = t[i]
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return t[start:i + 1]
    return t[start:]  # never closed → truncated; _balanced() returns False


def _balanced(s: str) -> bool:
    """Crude brace/bracket balance, ignoring string contents. Empty => False."""
    if not s:
        return False
    depth = 0
    in_str = False
    esc = False
    for ch in s:
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    return depth == 0


def structured_via_cli(provider: str, model: str | None, system: str | None,
                       user: str, response_model: type[T], max_output_tokens: int) -> T:
    """Return a validated response_model from the provider CLI.

    Prompt-enforces JSON, validates, and repairs on validation failure up to
    max_retries. Unbalanced (truncated) JSON re-raises IncompleteOutputException
    so extract_claims_splitting can halve the chunk. max_output_tokens is accepted
    for signature compatibility but the CLIs manage their own output length.
    """
    adapter = _adapter(provider, model)
    schema = json.dumps(response_model.model_json_schema())
    instruction = (
        "\n\nReturn ONLY a single JSON object matching this schema. "
        "No prose, no markdown fences.\nSchema:\n" + schema
    )
    prompt = user + instruction
    last_err: Exception | None = None
    for _ in range(_SETTINGS["max_retries"]):
        text = _run_with_backoff(adapter, system, prompt, model)
        raw = _extract_json(text)
        if raw and not _balanced(raw):
            raise IncompleteOutputException()
        try:
            return response_model.model_validate_json(raw)
        except (ValidationError, ValueError) as exc:
            last_err = exc
            prompt = (
                user + instruction +
                f"\n\nYour previous reply was invalid ({exc}). Return corrected JSON only."
            )
    raise ProviderError(
        f"{provider} structured output failed after "
        f"{_SETTINGS['max_retries']} attempts ({type(last_err).__name__})"
    )


def run_freeform(provider: str, model: str | None, prompt: str,
                 max_tokens: int, system: str | None = None) -> str:
    """Freeform text completion (build path). max_tokens accepted for signature
    compatibility; the CLI manages output length."""
    return _run_with_backoff(_adapter(provider, model), system, prompt, model)


def providers_for(model_ids) -> set[str]:
    return {parse_model_id(m)[0] for m in model_ids}


def ensure_cli_ready(provider: str, providers_cfg) -> None:
    """Preflight: provider enabled in config, binary present, and authenticated.
    Raises SystemExit with an actionable message on any failure."""
    cfg = providers_cfg.get(provider)
    if cfg is None or not cfg.enabled:
        raise SystemExit(
            f"Provider '{provider}' is referenced by a model id but not enabled in "
            f"config/settings.yaml (providers.{provider}.enabled: true)."
        )
    adapter = _adapter(provider, MODEL)
    if shutil.which(adapter.binary) is None:
        raise SystemExit(
            f"CLI '{adapter.binary}' not found on PATH; owner must provision Pi "
            "and its subscription login."
        )
    try:
        adapter.run(None, "Reply with the single word ok.", MODEL,
                    min(60, _SETTINGS["timeout_s"]))
    except Exception as exc:
        raise SystemExit(
            f"CLI '{adapter.binary}' is not ready ({type(exc).__name__}); "
            "owner must check subscription authentication/quota."
        ) from None
