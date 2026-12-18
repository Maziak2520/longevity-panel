#!/usr/bin/env python3
"""Build: compile skill from all claims."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from dotenv import load_dotenv

load_dotenv()

from pipeline import cli_providers
from pipeline.build.compiler import (
    compile_topic_markdown,
    group_claims_by_topic,
    load_build_state,
    meets_build_threshold,
    save_build_state,
    should_rebuild,
    topic_fingerprint,
)
from pipeline.build.git_publisher import git_publish
from pipeline.build.skill_writer import (
    TopicSummary,
    collect_topic_summaries,
    write_skill_md,
)
from pipeline.config import load_config
from pipeline.models import load_claims
from pipeline.paths import AppPaths, resolve_path, startup_check

CONFIG_DIR = Path(__file__).parent.parent / "config"


@click.command()
@click.option("--no-push", is_flag=True, default=False, help="Skip git commit and push after build")
@click.option("--topic", "only_topic", default=None, help="Rebuild a single topic only (e.g. nutrition)")
@click.option("--force", is_flag=True, default=False, help="Recompile every topic, ignoring the unchanged-since-last-build cache")
def main(no_push: bool, only_topic: str | None, force: bool) -> None:
    config = load_config(CONFIG_DIR)
    cli_providers.configure(config.api.cli_timeout_s, config.extraction.max_retries)
    for provider in cli_providers.providers_for(
        [config.extraction.build_model, config.extraction.build_map_model]
    ):
        cli_providers.ensure_cli_ready(provider, config.providers)
    paths = AppPaths(
        knowledge_store=resolve_path(config.paths.knowledge_store),
        skill_output=resolve_path(config.paths.skill_output),
    )
    startup_check(paths)
    today = date.today().isoformat()

    all_claims = []
    for expert in config.active_experts:
        claims_file = paths.claims_file(expert.id)
        all_claims.extend(load_claims(claims_file))

    grouped_all = group_claims_by_topic(all_claims)
    grouped = grouped_all
    if only_topic:
        grouped = {k: v for k, v in grouped_all.items() if k == only_topic}
        if not grouped:
            all_topics = ", ".join(grouped_all)
            raise click.ClickException(f"Topic '{only_topic}' not found in claims (available: {all_topics})")
    topic_summaries = []

    # Only recompile topics whose claims changed since the last build (unless
    # --force). Sonnet summarisation is the dominant cost, so skipping unchanged
    # topics keeps the weekly build well within the Max subscription rate window.
    build_state = load_build_state(paths.build_state_file)

    for topic, claims in grouped.items():
        if not meets_build_threshold(claims, config.build.min_experts_to_publish, config.build.min_claims_to_publish):
            click.echo(f"  SKIP {topic}: below threshold ({len(claims)} claims, {len({c.person for c in claims})} experts)")
            continue

        topic_file = paths.skill_references_dir / f"{topic.replace('_', '-')}.md"
        fingerprint = topic_fingerprint(claims)
        if not should_rebuild(fingerprint, build_state.get(topic), topic_file.exists(), force):
            click.echo(f"  SKIP {topic}: unchanged since last build ({len(claims)} claims)")
            continue

        click.echo(f"  Compiling {topic} ({len(claims)} claims)...")
        try:
            markdown = compile_topic_markdown(
                topic=topic,
                claims=claims,
                model=config.extraction.build_model,
                today=today,
                map_reduce_threshold=config.build.map_reduce_threshold,
                map_chunk_size=config.build.map_chunk_size,
                map_model=config.extraction.build_map_model,
            )
            topic_file.write_text(markdown)
            build_state[topic] = fingerprint
            topic_summaries.append(TopicSummary(
                topic=topic,
                filename=topic_file.name,
                claim_count=len(claims),
                expert_count=len({c.person for c in claims}),
                last_updated=today,
            ))
        except Exception as exc:
            click.echo(f"  FAIL {topic}: {exc}")

    save_build_state(paths.build_state_file, build_state)

    # Build the topic map from ALL reference files on disk (not just the topics
    # rebuilt this run) so a partial/single-topic build never drops other topics.
    rebuilt = {ts.topic: ts for ts in topic_summaries}
    map_summaries = collect_topic_summaries(paths.skill_references_dir, grouped_all, rebuilt)
    panel_names = [e.name for e in config.active_experts]
    write_skill_md(paths.skill_output, map_summaries, panel_names)
    click.echo(
        f"\nBuild complete. {len(topic_summaries)} topic file(s) recompiled; "
        f"{len(map_summaries)} topic(s) in map at {paths.skill_output}"
    )

    if no_push:
        click.echo("Git publish skipped (--no-push)")
    else:
        try:
            status = git_publish(paths.skill_output, today)
            click.echo(f"Git: {status}")
        except RuntimeError as exc:
            click.echo(f"Git publish failed: {exc}", err=True)


if __name__ == "__main__":
    main()
