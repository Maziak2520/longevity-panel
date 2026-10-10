"""Offline ingest/selfcheck boundaries; all external transports replaced."""
from pathlib import Path
from unittest.mock import Mock

from click.testing import CliRunner
import pytest

from pipeline import cli_providers as cli
from pipeline.config import Expert, load_config
from pipeline.paths import AppPaths, resolve_path
from pipeline.scout.state import PendingItem, StateManager
from scripts import ingest, selfcheck


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CASE_BASE_DIR", str(tmp_path / "case"))
    config = load_config(Path(__file__).resolve().parents[1] / "config")
    config.experts = [Expert(id="synthetic", name="Synthetic", active=True, since="2026-10-10",
                            sources={"podcast": [{"url": "https://invalid.example/feed",
                                                  "transcript_strategy": "whisper"}]})]
    monkeypatch.setattr(ingest, "load_config", lambda _: config)
    monkeypatch.setattr(selfcheck, "load_config", lambda _: config)
    paths = AppPaths(resolve_path(config.paths.knowledge_store), resolve_path(config.paths.skill_output))
    state = StateManager(paths.index_dir)
    return config, paths, state


def queue(state, source_type="podcast"):
    state.add_pending(PendingItem("source", "synthetic", source_type, "https://invalid.example/episode",
                                  "Synthetic fixture", "2026-10-10"))


def test_unwired_audio_fails_and_remains_pending(configured, monkeypatch):
    _, paths, state = configured
    queue(state)
    scrape = Mock(side_effect=AssertionError("Audio must not fall back to scraping"))
    monkeypatch.setattr(ingest, "scrape_transcript", scrape)
    result = CliRunner().invoke(ingest.main, ["--limit", "1"])
    assert result.exit_code != 0
    assert [item.source_id for item in state.pop_pending()] == ["source"]
    assert not state.is_downloaded("source")
    assert not list(paths.transcripts_root.rglob("*.txt"))
    assert state.load_failed()["source"]["reason"] == "ingest_error"
    scrape.assert_not_called()


@pytest.mark.parametrize("source_type", ["youtube", "podcast"])
def test_caption_and_website_ingest_still_acknowledge(configured, monkeypatch, source_type):
    config, paths, state = configured
    queue(state, source_type)
    if source_type == "youtube":
        caption = paths.knowledge_store / "synthetic.vtt"
        caption.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nSynthetic caption.\n")
        monkeypatch.setattr(ingest, "download_captions", lambda *_: caption)
    else:
        source = config.experts[0].sources.podcast[0]
        source.transcript_strategy = "website_scrape"
        source.transcript_url_pattern = "https://invalid.example/{slug}"
        monkeypatch.setattr(ingest, "scrape_transcript", lambda *_args, **_kwargs: "Synthetic website.")
    result = CliRunner().invoke(ingest.main, ["--limit", "1"])
    assert result.exit_code == 0, result.output
    assert state.is_downloaded("source")
    assert state.pop_pending() == []
    assert (paths.transcripts_dir("synthetic") / "source.txt").read_text().startswith("Synthetic")


def test_ingest_failure_has_nonzero_exit_without_payload(configured, monkeypatch):
    _, _, state = configured
    queue(state, "youtube")
    monkeypatch.setattr(ingest, "download_captions", Mock(side_effect=RuntimeError("PRIVATE_SENTINEL")))
    result = CliRunner().invoke(ingest.main, [])
    assert result.exit_code != 0
    assert "PRIVATE_SENTINEL" not in result.output
    assert "PRIVATE_SENTINEL" not in str(state.load_failed())
    assert [item.source_id for item in state.pop_pending()] == ["source"]


@pytest.mark.parametrize("stage", ["preflight", "text", "structured"])
def test_selfcheck_failure_returns_nonzero_without_payload(configured, monkeypatch, capsys, stage):
    monkeypatch.setattr(cli, "ensure_cli_ready", Mock())
    monkeypatch.setattr(cli, "run_freeform", Mock(return_value="pong"))
    monkeypatch.setattr(cli, "structured_via_cli", Mock(return_value=selfcheck.Ping(ok=True)))
    name = {"preflight": "ensure_cli_ready", "text": "run_freeform", "structured": "structured_via_cli"}[stage]
    error = SystemExit("PRIVATE_SENTINEL") if stage == "preflight" else cli.ProviderError("PRIVATE_SENTINEL")
    monkeypatch.setattr(cli, name, Mock(side_effect=error))
    with pytest.raises(SystemExit) as stopped:
        selfcheck.main()
    assert stopped.value.code == 1
    assert "PRIVATE_SENTINEL" not in capsys.readouterr().out


def test_selfcheck_success_still_returns_normally(configured, monkeypatch, capsys):
    monkeypatch.setattr(cli, "ensure_cli_ready", Mock())
    monkeypatch.setattr(cli, "run_freeform", Mock(return_value="pong"))
    monkeypatch.setattr(cli, "structured_via_cli", Mock(return_value=selfcheck.Ping(ok=True)))
    assert selfcheck.main() is None
    assert "OK  openai-codex" in capsys.readouterr().out
