"""Synthetic guards: a rate-limited provider or a slow run cannot keep extract alive."""
from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from click.testing import CliRunner
from tenacity import wait_none

from pipeline import cli_providers as cp
from pipeline.cli_providers import DeadlineExceeded, ProviderError, RateLimited
from pipeline.config import Expert, load_config
from pipeline.extract import extractor
from pipeline.models import Claim, make_claim_id
from pipeline.paths import AppPaths, resolve_path
from pipeline.scout.state import StateManager

with patch("dotenv.load_dotenv", return_value=False):
    from scripts import extract


def _claim(source):
    return Claim(
        claim_id=make_claim_id("synthetic", source, 0, 0), person="synthetic",
        person_name="Synthetic", topic="longevity", subtopic="synthetic",
        claim_text="Synthetic claim " + source, protocol_details="", strength="weak",
        conditions="", contraindications="", extracted_quote="Synthetic quote",
        source_id=source, source_title="Synthetic", source_url="https://invalid.example/source",
        source_date="2026-12-01", extracted_at="2026-12-01T00:00:00Z", superseded_by="",
    )


class ExtractGuards(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.addCleanup(cp.set_deadline, None)
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.dict(os.environ, {
            "HOME": str(root), "CASE_BASE_DIR": str(root / "case"),
            "PYTHON_DOTENV_DISABLED": "1",
        }, clear=True))
        self.config = load_config(extract.CONFIG_DIR)
        self.config.experts = [Expert(id="synthetic", name="Synthetic", active=True,
                                      since="2026-12-01", sources={})]
        self.config.api.extract_limit = None
        self.stack.enter_context(patch.object(extract, "load_config", return_value=self.config))
        self.stack.enter_context(patch.object(extract.cli_providers, "ensure_cli_ready"))
        self.paths = AppPaths(resolve_path(self.config.paths.knowledge_store),
                              resolve_path(self.config.paths.skill_output))
        self.state = StateManager(self.paths.index_dir)
        self.calls = []

    def seed(self, *sources):
        directory = self.paths.transcripts_dir("synthetic")
        directory.mkdir(parents=True, exist_ok=True)
        for source in sources:
            (directory / f"{source}.txt").write_text("Synthetic transcript")
            self.state.mark_downloaded(source, "synthetic", "youtube", "https://invalid.example/source")

    def run_stage(self, side_effect, args=(), env=None):
        def record(**kwargs):
            self.calls.append(kwargs["source_id"])
            return side_effect(**kwargs)
        with patch.object(extract, "extract_claims_splitting", side_effect=record):
            return CliRunner().invoke(extract.main, list(args), env=env)

    # --- circuit breaker -------------------------------------------------
    def test_breaker_aborts_after_default_three_consecutive_rate_limits(self):
        sources = [f"yt-{i}" for i in range(6)]
        self.seed(*sources)

        def limited(**kwargs):
            raise RateLimited("openai-codex rate-limited (exit 1)")

        result = self.run_stage(limited)
        self.assertEqual(result.exit_code, extract.EXIT_RATE_LIMIT_BREAKER, result.output)
        self.assertEqual(len(self.calls), 3)
        self.assertIn("rate-limit circuit breaker open after 3 consecutive RateLimited", result.output)
        self.assertIn("3 transcript(s) not attempted", result.output)
        self.assertEqual(sorted(self.state.unextracted_source_ids()), sorted(sources))
        self.assertIsNone(cp._SETTINGS["deadline"])

    def test_breaker_threshold_is_configurable_by_cli_and_env(self):
        self.seed(*[f"yt-{i}" for i in range(6)])

        def limited(**kwargs):
            raise RateLimited("limited")

        result = self.run_stage(limited, ["--max-consecutive-rate-limits", "2"])
        self.assertEqual(result.exit_code, extract.EXIT_RATE_LIMIT_BREAKER)
        self.assertEqual(len(self.calls), 2)
        self.calls.clear()
        result = self.run_stage(limited, env={"HEALTH_PANEL_MAX_CONSECUTIVE_RATE_LIMITS": "5"})
        self.assertEqual(result.exit_code, extract.EXIT_RATE_LIMIT_BREAKER)
        self.assertEqual(len(self.calls), 5)

    def test_success_or_other_failure_resets_breaker(self):
        pattern = iter(["rl", "rl", "ok", "rl", "rl", "err", "rl", "rl"])
        self.seed(*[f"yt-{i}" for i in range(8)])

        def mixed(**kwargs):
            kind = next(pattern)
            if kind == "rl":
                raise RateLimited("limited")
            if kind == "err":
                raise ProviderError("structured output failed")
            return [_claim(kwargs["source_id"])]

        result = self.run_stage(mixed)
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertEqual(len(self.calls), 8)
        self.assertNotIn("circuit breaker", result.output)

    def test_rate_limit_wrapped_in_another_error_still_counts(self):
        self.seed("yt-a", "yt-b", "yt-c", "yt-d")

        def wrapped(**kwargs):
            try:
                raise RateLimited("limited")
            except RateLimited as exc:
                raise RuntimeError("wrapper") from exc

        result = self.run_stage(wrapped)
        self.assertEqual(result.exit_code, extract.EXIT_RATE_LIMIT_BREAKER)
        self.assertEqual(len(self.calls), 3)

    # --- overall deadline ------------------------------------------------
    def test_deadline_stops_between_transcripts(self):
        clock = [1000.0]
        self.stack.enter_context(patch.object(extract, "_now", side_effect=lambda: clock[0]))
        self.seed(*[f"yt-{i}" for i in range(6)])

        def slow(**kwargs):
            clock[0] += 60 * 60  # each transcript takes an hour
            return [_claim(kwargs["source_id"])]

        result = self.run_stage(slow)  # default 150 min
        self.assertEqual(result.exit_code, extract.EXIT_DEADLINE, result.output)
        self.assertEqual(len(self.calls), 3)
        self.assertIn("deadline of 150 min reached", result.output)
        self.assertIn("3 transcript(s) left queued", result.output)
        self.assertEqual(len(self.state.unextracted_source_ids()), 3)

    def test_deadline_configurable_and_zero_disables(self):
        clock = [0.0]
        self.stack.enter_context(patch.object(extract, "_now", side_effect=lambda: clock[0]))
        self.seed(*[f"yt-{i}" for i in range(4)])

        def slow(**kwargs):
            clock[0] += 600
            return [_claim(kwargs["source_id"])]

        result = self.run_stage(slow, env={"HEALTH_PANEL_EXTRACT_DEADLINE_MINUTES": "15"})
        self.assertEqual(result.exit_code, extract.EXIT_DEADLINE)
        self.assertEqual(len(self.calls), 2)
        self.calls.clear()
        result = self.run_stage(slow, ["--deadline-minutes", "0"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(self.calls), 2)

    def test_deadline_exceeded_mid_transcript_aborts_without_marking_failed(self):
        self.seed("yt-a", "yt-b")

        def out_of_time(**kwargs):
            raise DeadlineExceeded("run deadline passed")

        result = self.run_stage(out_of_time)
        self.assertEqual(result.exit_code, extract.EXIT_DEADLINE)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.state.load_failed(), {})
        self.assertIsNone(cp._SETTINGS["deadline"])

    def test_run_sets_provider_deadline_from_config(self):
        self.seed("yt-a")
        seen = []

        def capture(**kwargs):
            seen.append(cp._remaining())
            return [_claim(kwargs["source_id"])]

        result = self.run_stage(capture)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(149 * 60 < seen[0] <= 150 * 60)


class SafeDefaults(unittest.TestCase):
    def test_settings_bound_the_run(self):
        api = load_config(extract.CONFIG_DIR).api
        self.assertEqual(api.extract_limit, 30)
        self.assertEqual(api.max_consecutive_rate_limits, 3)
        self.assertEqual(api.extract_deadline_minutes, 150)
        self.assertLess(api.extract_deadline_minutes, 180)
        self.assertEqual(api.rate_limit_retries, 2)


class TenacityDoesNotRetryRateLimits(unittest.TestCase):
    KW = dict(chunk="text", chunk_index=0, person_id="p", person_name="P", source_id="s",
              source_title="", source_url="", source_date="", valid_topics=["sleep"],
              model="cli/openai-codex:gpt-6.1-sol", max_output_tokens=100)

    def test_rate_limited_is_raised_after_one_attempt(self):
        mock = MagicMock(side_effect=RateLimited("limited"))
        with patch("pipeline.extract.extractor.structured_extract", mock):
            with self.assertRaises(RateLimited):
                extractor.extract_claims_from_chunk(**self.KW)
        self.assertEqual(mock.call_count, 1)

    def test_deadline_exceeded_is_raised_after_one_attempt(self):
        mock = MagicMock(side_effect=DeadlineExceeded("late"))
        with patch("pipeline.extract.extractor.structured_extract", mock):
            with self.assertRaises(DeadlineExceeded):
                extractor.extract_claims_from_chunk(**self.KW)
        self.assertEqual(mock.call_count, 1)

    def test_other_provider_errors_keep_three_tenacity_attempts(self):
        mock = MagicMock(side_effect=ProviderError("bad json"))
        fast = extractor.extract_claims_from_chunk.retry_with(wait=wait_none())
        with patch("pipeline.extract.extractor.structured_extract", mock):
            with self.assertRaises(ProviderError):
                fast(**self.KW)
        self.assertEqual(mock.call_count, 3)


class ProviderBackoffBounds(unittest.TestCase):
    def setUp(self):
        self.saved = dict(cp._SETTINGS)
        self.addCleanup(lambda: cp._SETTINGS.update(self.saved))
        self.adapter = MagicMock(name="adapter")
        self.adapter.name = "openai-codex"

    def test_rate_retries_configurable_and_shortened(self):
        cp.configure(rate_retries=2)
        self.adapter.run.side_effect = RateLimited("limited")
        with patch.object(cp.time, "sleep") as sleep:
            with self.assertRaises(RateLimited):
                cp._run_with_backoff(self.adapter, None, "u", "m")
        self.assertEqual(self.adapter.run.call_count, 2)
        sleep.assert_called_once_with(30)

    def test_passed_deadline_makes_no_call(self):
        cp.set_deadline(time.monotonic() - 1)
        with self.assertRaises(DeadlineExceeded):
            cp._run_with_backoff(self.adapter, None, "u", "m")
        self.adapter.run.assert_not_called()

    def test_call_timeout_is_clamped_to_remaining_time(self):
        cp.configure(timeout_s=600)
        cp.set_deadline(time.monotonic() + 20)
        self.adapter.run.return_value = "ok"
        self.assertEqual(cp._run_with_backoff(self.adapter, None, "u", "m"), "ok")
        timeout = self.adapter.run.call_args.args[3]
        self.assertTrue(1 <= timeout <= 20, timeout)

    def test_no_backoff_sleep_past_deadline(self):
        cp.configure(rate_retries=4)
        cp.set_deadline(time.monotonic() + 5)
        self.adapter.run.side_effect = RateLimited("limited")
        with patch.object(cp.time, "sleep") as sleep:
            with self.assertRaises(RateLimited):
                cp._run_with_backoff(self.adapter, None, "u", "m")
        sleep.assert_not_called()
        self.assertEqual(self.adapter.run.call_count, 1)

    def test_timeout_after_deadline_becomes_deadline_exceeded(self):
        clock = [100.0]
        cp.set_deadline(105.0)

        def slow_timeout(*args):
            clock[0] = 106.0
            raise ProviderError("openai-codex timed out after 5s")

        self.adapter.run.side_effect = slow_timeout
        with patch.object(cp.time, "monotonic", side_effect=lambda: clock[0]):
            with self.assertRaises(DeadlineExceeded):
                cp._run_with_backoff(self.adapter, None, "u", "m")


if __name__ == "__main__":
    unittest.main()
