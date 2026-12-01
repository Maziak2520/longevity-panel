#!/usr/bin/env python3
"""Extract: extract claims from new transcripts."""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from dotenv import load_dotenv
from filelock import FileLock

load_dotenv()

from pipeline import cli_providers
from pipeline.config import load_config
from pipeline.paths import resolve_path, AppPaths, startup_check
from pipeline.scout.state import StateManager
from pipeline.extract.chunker import chunk_text, words_for_tokens
from pipeline.extract.extractor import extract_claims_splitting
from pipeline.extract.dedup import dedup_claims
from pipeline.models import load_claims

CONFIG_DIR = Path(__file__).parent.parent / "config"

# Distinct nonzero exits so cron logs and wrappers can tell why a run stopped.
EXIT_RATE_LIMIT_BREAKER = 75  # EX_TEMPFAIL: provider keeps rate-limiting; retry later
EXIT_DEADLINE = 76            # run's wall-clock budget spent; backlog stays queued


def _now() -> float:
    return time.monotonic()


def _is_rate_limited(exc: BaseException | None) -> bool:
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, cli_providers.RateLimited):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def _abort(code: int, message: str) -> None:
    click.echo(message)
    raise SystemExit(code)


@click.command()
@click.option("--limit", default=None, type=int, envvar="HEALTH_PANEL_EXTRACT_LIMIT",
              help="Max transcripts to process (default: api.extract_limit)")
@click.option("--max-consecutive-rate-limits", "max_rate_limits", default=None,
              type=click.IntRange(min=1), envvar="HEALTH_PANEL_MAX_CONSECUTIVE_RATE_LIMITS",
              help="Abort after N consecutive RateLimited transcripts (default: api.max_consecutive_rate_limits)")
@click.option("--deadline-minutes", default=None, type=click.FloatRange(min=0),
              envvar="HEALTH_PANEL_EXTRACT_DEADLINE_MINUTES",
              help="Abort the run after this many minutes; 0 disables (default: api.extract_deadline_minutes)")
def main(limit: int | None, max_rate_limits: int | None, deadline_minutes: float | None) -> None:
    started = _now()
    config = load_config(CONFIG_DIR)
    extract_limit = limit or config.api.extract_limit
    max_rate_limits = max_rate_limits or config.api.max_consecutive_rate_limits
    if deadline_minutes is None:
        deadline_minutes = config.api.extract_deadline_minutes
    deadline = started + deadline_minutes * 60 if deadline_minutes else None
    cli_providers.set_deadline(deadline)
    try:
        _run(config, extract_limit, max_rate_limits, deadline, deadline_minutes)
    finally:
        cli_providers.set_deadline(None)


def _run(config, extract_limit: int | None, max_rate_limits: int,
         deadline: float | None, deadline_minutes: float) -> None:
    paths = AppPaths(
        knowledge_store=resolve_path(config.paths.knowledge_store),
        skill_output=resolve_path(config.paths.skill_output),
    )
    startup_check(paths)
    cli_providers.configure(config.api.cli_timeout_s, config.extraction.max_retries,
                            config.api.rate_limit_retries)
    for provider in cli_providers.providers_for([config.extraction.model]):
        cli_providers.ensure_cli_ready(provider, config.providers)
    state = StateManager(paths.index_dir)
    valid_topics = list(config.topics.keys())

    unextracted = state.unextracted_source_ids()
    if extract_limit:
        unextracted = unextracted[:extract_limit]

    expert_map = {e.id: e for e in config.active_experts}
    downloaded = json.loads(paths.downloaded_file.read_text()) if paths.downloaded_file.exists() else {}

    success = 0
    failures = 0
    consecutive_rate_limits = 0
    for position, source_id in enumerate(unextracted):
        if deadline is not None and _now() >= deadline:
            _abort(EXIT_DEADLINE,
                   f"ABORT extract: deadline of {deadline_minutes:g} min reached; "
                   f"{success} OK, {failures} failed, {len(unextracted) - position} "
                   f"transcript(s) left queued for the next run (exit {EXIT_DEADLINE})")
        meta = downloaded.get(source_id, {})
        expert_id = meta.get("expert_id")
        if not expert_id or expert_id not in expert_map:
            continue

        expert = expert_map[expert_id]
        txt_file = paths.transcripts_dir(expert_id) / f"{source_id}.txt"
        meta_file = paths.transcripts_dir(expert_id) / f"{source_id}.meta.json"

        try:
            transcript = txt_file.read_text()
            if not transcript.strip():
                raise ValueError("Empty transcript")
            source_meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
            chunks = chunk_text(transcript, config.extraction.chunk_size_tokens, config.extraction.chunk_overlap_tokens)

            all_new_claims = []
            for chunk_idx, chunk in enumerate(chunks):
                claims = extract_claims_splitting(
                    chunk=chunk,
                    chunk_index=chunk_idx,
                    person_id=expert_id,
                    person_name=expert.name,
                    source_id=source_id,
                    source_title=source_meta.get("title", ""),
                    source_url=source_meta.get("url", ""),
                    source_date=source_meta.get("published_date", ""),
                    valid_topics=valid_topics,
                    model=config.extraction.model,
                    max_output_tokens=config.extraction.max_output_tokens,
                    overlap_words=words_for_tokens(config.extraction.chunk_overlap_tokens),
                    min_split_words=config.extraction.min_split_words,
                )
                all_new_claims.extend(claims)

            claims_file = paths.claims_file(expert_id)
            lock_file = paths.claims_lock(expert_id)
            with FileLock(str(lock_file)):
                existing = load_claims(claims_file)
                combined = dedup_claims(existing + all_new_claims)
                content = "".join(c.model_dump_json() + "\n" for c in combined)
                tmp = claims_file.with_suffix(".jsonl.tmp")
                tmp.write_text(content)
                tmp.rename(claims_file)

            state.mark_extracted(source_id)
            state.clear_failed(source_id)
        except cli_providers.DeadlineExceeded:
            # Out of time mid-transcript: not this item's fault, leave it unmarked.
            _abort(EXIT_DEADLINE,
                   f"ABORT extract: deadline of {deadline_minutes:g} min reached during "
                   f"{source_id}; {success} OK, {failures} failed, "
                   f"{len(unextracted) - position} transcript(s) left queued for the next run "
                   f"(exit {EXIT_DEADLINE})")
        except Exception as exc:
            failures += 1
            click.echo(f"  FAIL: {source_id} ({type(exc).__name__})")
            state.add_failed(source_id, "extract_error", type(exc).__name__)
            if _is_rate_limited(exc):
                consecutive_rate_limits += 1
                if consecutive_rate_limits >= max_rate_limits:
                    _abort(EXIT_RATE_LIMIT_BREAKER,
                           f"ABORT extract: rate-limit circuit breaker open after "
                           f"{consecutive_rate_limits} consecutive RateLimited transcript(s); "
                           f"{success} OK, {failures} failed, "
                           f"{len(unextracted) - position - 1} transcript(s) not attempted, "
                           f"all unextracted work stays queued (exit {EXIT_RATE_LIMIT_BREAKER})")
            else:
                consecutive_rate_limits = 0
            continue

        consecutive_rate_limits = 0
        success += 1
        click.echo(f"  OK: {source_id} — {len(all_new_claims)} claim(s)")

    click.echo(f"\nExtract complete. {success}/{len(unextracted)} transcripts processed.")
    if failures:
        raise click.ClickException(f"{failures} extraction item(s) failed; unextracted work remains retryable")


if __name__ == "__main__":
    main()
