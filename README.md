# longevity-panel

Health-panel ingestion, claim extraction and Markdown compilation.

## Offline subscription phase

This worktree implements local regression fixes, not an authorized runtime release.
Historical provider decisions in `docs/adr/0003-cli-subscription-llm.md` do not describe
this phase's active dispatch policy.

- `CASE_BASE_DIR` is required when path templates use it. Destinations must be
  absolute, with no unresolved variables, `..` components or symlink ancestors.
  Startup binds both outputs to the configured `CASE_BASE_DIR` corpus and nested
  skill path before creating any directory. This rejects unbound ordinary paths;
  it does not verify actual host/container/bind identity.
- Extraction, readiness, direct compilation, map and reduce accept only
  `cli/openai-codex:gpt-6.1-sol`. Pi runs with explicit provider/model, neutral cwd,
  no tools/extensions/skills/templates/context files/session/project approval, and
  automatic network activity disabled. `--offline` does **not** prevent an explicit
  completion request; offline tests replace the transport and forbid real requests.
- Alternate providers, native Codex and omitted models fail before dispatch.
  Stored credentials, when present, must identify subscription OAuth. Global
  `models.json`, `settings.json`, `SYSTEM.md`, `APPEND_SYSTEM.md` and configuration
  symlinks are refused, not imported or rewritten. Child environments allow only
  HOME, PATH, locale, temporary-directory and timezone variables; proxy, gateway,
  Node injection and agent-directory overrides are not inherited. An explicit
  system prompt replaces defaults. Missing credentials still fail through Pi's
  readiness path; offline checks do not prove OAuth provenance, refresh or exact
  installed backend/model resolution.
  Nonzero exits and empty completions fail; diagnostics omit provider payloads.
- `pop_pending()` returns retryable work without removing it. `mark_downloaded()`
  durably acknowledges completion before removing that ID from pending state.
  Ingest limits, missing captions and interruptions leave unacknowledged work queued.
  State read-modify-write operations share a bounded cooperative local file lock,
  including pending/download acknowledgment. This does not coordinate unmanaged
  writers, broad Drive sync or remote conflict/quarantine.
- Selected podcast `whisper` ingestion fails nonzero while audio wiring is absent,
  preserves pending work and never substitutes website scraping. Caption and
  configured website ingestion remain available. Ingest errors and selfcheck
  provider failures return nonzero without raw failure payloads.
- Extraction records failure types, not provider payloads, and returns nonzero
  after finishing independent items. Missing, empty or unreadable eligible
  transcripts and corrupt metadata remain unextracted and retryable. Successful
  retries clear failures; replay after a durable claim write deduplicates claim IDs.
- Builds stop with a nonzero exit on compilation failure, without publication or
  raw exception payloads. Previously written successful topic files may remain;
  their unsaved fingerprints force a retry. Topic fingerprints include citations
  and claim content but exclude `extracted_at`. The expanded fingerprint format
  invalidates old cached hashes on the next authorized build.
- Generated raw-corpus paths resolve from `.claude/skills/health-panel/` through
  `../../../Claims/` and `../../../Transcripts/`. Local generation does not imply
  corpus publication or availability in a published checkout.
- Automatic publication is disabled for **all** builds, including when `--no-push`
  is omitted. Without an explicit `target_ref`, the standalone helper only previews
  scoped paths using `git add --dry-run`; it neither stages, commits nor pushes.
  With a valid explicit `refs/heads/...` target, transport is pinned to
  `https://github.com/Maziak2520/health-panel` and `HEAD:<target_ref>`, never an implicit
  upstream. Only `SKILL.md` and reference Markdown are selected; an existing index
  and unrelated repository files are excluded. Supplying a ref is not production
  authorization. Actual invocation still requires separate action authority,
  transaction binding and writer coordination; corpus publication is not wired.

The frozen external acceptance runner supplies synthetic fixtures, replaces
process/provider transport and records sanitized evidence. Its green result is
not deployed acceptance. Do not run `scripts/selfcheck.py` in this offline phase:
it makes real provider requests.

Before runtime use, separate authorization and verification must establish OAuth
credential type/provenance and exact installed model resolution; audio credential
wiring; case host/bind identity; preservation/cold source; single-writer and Drive
coordination; consumer convergence; scheduler behavior; cutover and rollback.
No credentials, live corpus, scheduler, deployment or publication were exercised.

## Read-only runtime/operator boundaries

`scripts/runtime.py --config DEV_JSON --task validate --run-id ID --no-push`
validates the dev envelope, release/config byte binding, external settings bundle
and pinned model/audio/environment policy. It neither reads credential descriptors'
locations nor touches the corpus. `acceptance` requires separate execution authority;
its live handler and installed verification are not implemented here.

`scripts/phase2_operator.py` supports `validate-release --offline`,
`preflight --offline` and `plan-action --offline`. It checks archive bytes and exact
regular-member hashes/modes without extraction. Action previews bind argv, target,
release, prestate hash and dev paths; they never authorize execution. The external
operator, when used, must be a byte-identical export of this source.

These commands emit one sanitized JSON object (exit 0 for validation/preview,
exit 2 for rejection). They do not establish committed-source provenance or
installed identity. Deployment, scheduler, cutover, rollback and live stage handlers
remain separate implementation/review gates, not successful no-ops.

Local synthetic regression check:
`PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest tests.test_runtime_contract`.

## Extract run bounds

`scripts/extract.py` cannot be kept alive for days by a rate-limited provider:

- **Circuit breaker:** after `api.max_consecutive_rate_limits` (default 3)
  consecutive transcripts fail `RateLimited`, the run stops with exit **75** and
  an `ABORT extract: rate-limit circuit breaker open ...` line. A successful or
  non-rate-limit result resets the count. Override with
  `--max-consecutive-rate-limits N` or `HEALTH_PANEL_MAX_CONSECUTIVE_RATE_LIMITS`.
- **Deadline:** the run stops with exit **76** (`ABORT extract: deadline ...`)
  once `api.extract_deadline_minutes` (default 150, below the 180m cron timeout)
  have passed. Every CLI call's timeout is clamped to the remaining time and no
  backoff sleep runs past it. Override with `--deadline-minutes M` or
  `HEALTH_PANEL_EXTRACT_DEADLINE_MINUTES`; `0` disables.
- **No stacked retries:** tenacity in `extract_claims_from_chunk` no longer
  retries `RateLimited` or `DeadlineExceeded`; the provider's own backoff
  (`api.rate_limit_retries`, default 2 attempts, 30s apart) is the only one.
- **Batch size:** `api.extract_limit` defaults to 30 transcripts per run
  (`--limit` / `HEALTH_PANEL_EXTRACT_LIMIT`). Unprocessed work stays queued.
