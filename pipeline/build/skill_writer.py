from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass
class TopicSummary:
    topic: str
    filename: str
    claim_count: int
    expert_count: int
    last_updated: str


def collect_topic_summaries(
    references_dir: Path,
    grouped_claims: dict,
    rebuilt: dict[str, TopicSummary] | None = None,
) -> list[TopicSummary]:
    """Build the topic-map rows from ALL reference files on disk.

    A partial/single-topic build only produces summaries for the topics it
    rebuilt; using those alone would drop every other topic from the map even
    though its reference file is still present and valid. So we scan the
    references directory and, for topics not rebuilt this run, recompute stats
    from the full claim set and take the file's mtime as last_updated.
    """
    rebuilt = rebuilt or {}
    summaries: list[TopicSummary] = []
    for ref_file in sorted(references_dir.glob("*.md")):
        topic = ref_file.stem.replace("-", "_")
        if topic in rebuilt:
            summaries.append(rebuilt[topic])
            continue
        claims = grouped_claims.get(topic, [])
        summaries.append(TopicSummary(
            topic=topic,
            filename=ref_file.name,
            claim_count=len(claims),
            expert_count=len({c.person for c in claims}),
            last_updated=date.fromtimestamp(ref_file.stat().st_mtime).isoformat(),
        ))
    return summaries


def write_skill_md(skill_dir: Path, topics: list[TopicSummary], panel_members: list[str]) -> None:
    panel_line = " · ".join(panel_members)
    topic_rows = "\n".join(
        f"| {t.topic.replace('_', ' ').title()} | references/{t.filename} | {t.claim_count} | {t.expert_count} | {t.last_updated} |"
        for t in topics
    )

    content = f"""---
name: health-panel
description: >
  Longevity panel of 12 experts. Use when asked about health protocols,
  longevity strategies, supplements, sleep, nutrition, exercise, stress recovery,
  hormones, gut health, brain health, or any question about optimising healthspan
  and lifespan. Consult this skill before making any protocol recommendation.
  Panel members: {panel_line}.
---

# health-panel — Longevity Panel

> **Not medical advice.** This skill synthesises expert opinions for personal research. Always discuss protocol changes with your physician. For symptoms, diagnosed conditions, or prescription medications: consult a doctor first.

## Panel members

{panel_line}

## How to use this skill

1. Identify the topic(s) from the user's question (see topic map below)
2. Load the matching `references/{{topic}}.md` file(s)
3. For cross-topic questions, load all relevant files
4. **The reference files are summaries, not the full knowledge.** For an exact quote, a specific number/dose, a protocol detail, or any claim the summary does not fully cover, read the raw corpus directly — see "Source corpus" below. Never answer "not covered" without first searching `../../../Claims/`.
5. Synthesise: lead with consensus, then surface disagreements, then give a protocol recommendation naming which experts back each element
6. Cite the source episode when stating a specific protocol or number
7. Flag when an expert has changed their position over time (shown in each reference file)
8. For any question involving symptoms, a diagnosed condition, or prescription drugs: respond with "This is outside the scope of this skill — consult your physician"

## Topic map

| Topic | File | Claims | Experts | Updated |
|-------|------|--------|---------|---------|
{topic_rows}

## Source corpus — the full knowledge, not just the summaries

The reference files above are **distilled summaries**. Read the local raw corpus whenever you need depth. All paths below are relative to this skill's directory (`.claude/skills/health-panel/`), not the working directory or repository root. Local generation does not publish the corpus; availability in a published checkout requires separately authorized and verified publication.

- **`../../../Claims/{{expert}}.jsonl`** — every extracted claim, one JSON object per line (structured ground truth). Key fields: `topic`, `subtopic`, `claim_text`, `protocol_details`, `strength`, `conditions`, `contraindications`, `extracted_quote`, `person_name`, `source_title`, `source_url`, `superseded_by`. Search by keyword, e.g. `grep -i "cold exposure" ../../../Claims/*.jsonl` from this skill's directory.
- **`../../../Transcripts/{{expert}}/{{source_id}}.txt`** — full verbatim transcripts. Use for surrounding context, exact wording, or claims not yet extracted. The `{{source_id}}` matches the `source_id` field in each claim (e.g. `yt-IxHRYDM64dQ`).
- **Expert ids:** andrew-huberman, brian-johnson, dave-asprey, david-sinclair, matthew-walker, mindy-pelz, paul-mason, paul-stamets, peter-attia, rhonda-patrick, robert-lustig.

Prefer `../../../Claims/` first (structured and deduplicated); drop to `../../../Transcripts/` for full context. This corpus is the actual knowledge base — do not treat the summaries as the limit of what you can answer.

## Example consultation

**User:** "I want to add cold exposure to my morning routine — is it worth it and what protocol should I follow?"

**Approach:** Load `references/stress-recovery.md` (cold exposure is under stress_recovery), synthesise the expert positions on cold exposure specifically, lead with consensus (most advocates), surface Attia's scepticism on post-resistance timing, recommend Huberman's specific protocol, note the evidence quality.
"""
    (skill_dir / "SKILL.md").write_text(content)
