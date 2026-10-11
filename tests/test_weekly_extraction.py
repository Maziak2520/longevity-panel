"""Synthetic CLI checks; readiness and extraction transport never run live."""
from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from click.testing import CliRunner

from pipeline.config import Expert, load_config
from pipeline.models import Claim, load_claims, make_claim_id
from pipeline.paths import AppPaths, resolve_path
from pipeline.scout.state import StateManager

with patch("dotenv.load_dotenv", return_value=False):
    from scripts import extract


class Behavior(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.dict(os.environ, {
            "HOME": str(root), "CASE_BASE_DIR": str(root / "case"),
            "PYTHON_DOTENV_DISABLED": "1",
        }, clear=True))
        config = load_config(extract.CONFIG_DIR)
        config.experts = [Expert(id="synthetic", name="Synthetic", active=True,
                                since="2026-10-10", sources={})]
        self.stack.enter_context(patch.object(extract, "load_config", return_value=config))
        self.stack.enter_context(patch.object(extract.cli_providers, "ensure_cli_ready"))
        self.paths = AppPaths(resolve_path(config.paths.knowledge_store), resolve_path(config.paths.skill_output))
        self.state = StateManager(self.paths.index_dir)
        self.stack.enter_context(patch.object(extract, "extract_claims_splitting", side_effect=self.claims))

    def seed(self, source, text="Synthetic transcript"):
        directory = self.paths.transcripts_dir("synthetic")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{source}.txt").write_text(text)
        self.state.mark_downloaded(source, "synthetic", "youtube", "https://invalid.example/source")

    def claims(self, **kwargs):
        source = kwargs["source_id"]
        return [Claim(
            claim_id=make_claim_id("synthetic", source, 0, 0), person="synthetic",
            person_name="Synthetic", topic="longevity", subtopic="synthetic",
            claim_text="Synthetic claim " + source, protocol_details="", strength="weak",
            conditions="", contraindications="", extracted_quote="Synthetic quote",
            source_id=source, source_title="Synthetic", source_url="https://invalid.example/source",
            source_date="2026-10-11", extracted_at="2026-10-11T00:00:00Z", superseded_by="",
        )]

    def run_stage(self):
        return CliRunner().invoke(extract.main, [])

    def test_failure_finishes_independent_item_and_retry_clears_failure(self):
        self.seed("yt-failed")
        self.seed("yt-success")

        def fail_one(**kwargs):
            if kwargs["source_id"] == "yt-failed":
                raise RuntimeError("SYNTHETIC_PRIVATE_PAYLOAD")
            return self.claims(**kwargs)

        with patch.object(extract, "extract_claims_splitting", side_effect=fail_one):
            first = self.run_stage()
        self.assertEqual(first.exit_code, 1)
        self.assertNotIn("SYNTHETIC_PRIVATE_PAYLOAD", first.output + self.paths.failed_file.read_text())
        self.assertEqual(self.state.unextracted_source_ids(), ["yt-failed"])
        self.assertEqual(self.state.load_failed()["yt-failed"], {"reason": "extract_error", "detail": "RuntimeError"})
        self.assertEqual([c.source_id for c in load_claims(self.paths.claims_file("synthetic"))], ["yt-success"])
        second = self.run_stage()
        self.assertEqual(second.exit_code, 0, second.output)
        self.assertEqual(self.state.unextracted_source_ids(), [])
        self.assertEqual(self.state.load_failed(), {})
        self.assertEqual({c.source_id for c in load_claims(self.paths.claims_file("synthetic"))}, {"yt-failed", "yt-success"})
        self.assertEqual(self.run_stage().exit_code, 0)
        self.assertEqual(len(load_claims(self.paths.claims_file("synthetic"))), 2)

    def test_missing_empty_and_corrupt_input_remain_retryable(self):
        for problem in ("missing", "empty", "metadata"):
            source = "yt-" + problem
            with self.subTest(problem=problem):
                self.seed(source)
                directory = self.paths.transcripts_dir("synthetic")
                if problem == "missing":
                    (directory / f"{source}.txt").unlink()
                elif problem == "empty":
                    (directory / f"{source}.txt").write_text(" \n")
                else:
                    (directory / f"{source}.meta.json").write_text("SYNTHETIC_INVALID_JSON")
                result = self.run_stage()
                self.assertEqual(result.exit_code, 1)
                self.assertIn(source, self.state.unextracted_source_ids())
                self.assertIn(source, self.state.load_failed())
                self.seed(source)
                (directory / f"{source}.meta.json").unlink(missing_ok=True)
                self.assertEqual(self.run_stage().exit_code, 0)
                self.assertNotIn(source, self.state.load_failed())


if __name__ == "__main__":
    unittest.main()
