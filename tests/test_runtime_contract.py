"""Read-only CLI regression checks. No providers, credentials or live corpus."""
import copy
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from scripts import phase2_operator as operator

REPO = Path(__file__).absolute().parent.parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


class RuntimeContract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hpcs-contract-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = self.root / "settings"
        self.settings.mkdir()
        for name, data in {"settings.yaml": (REPO / "config/settings.yaml").read_bytes(),
                           "topics.yaml": b"topics: {longevity: [synthetic]}\n",
                           "experts.yaml": b"experts: []\n"}.items():
            (self.settings / name).write_bytes(data)
        self.config_path = self.root / "dev.json"
        self.release_path = self.root / "release.json"
        self.archive_path = self.root / "release.tar"
        self.action_path = self.root / "action.json"
        self.config = {"version": 1, "synthetic_only": True, "target": operator.TARGET, "scope": "dev",
                       "release_commit": "f" * 40, "release_manifest": str(self.release_path),
                       "corpus_root": str(self.root / "corpus"), "config_dir": str(self.settings),
                       "allowed_tasks": ["validate", "acceptance"], "publish_enabled": False,
                       "llm": copy.deepcopy(operator.LLM), "audio": copy.deepcopy(operator.AUDIO),
                       "credentials": {"root": operator.CREDENTIAL_ROOT, "access": "read-only", "selected_files": None},
                       "environment": dict(operator.ENVIRONMENT)}
        self.config_path.write_text(json.dumps(self.config))
        with tarfile.open(self.archive_path, "w") as archive:
            directory = tarfile.TarInfo("pipeline/")
            directory.type = tarfile.DIRTYPE
            directory.mode = 0o755
            archive.addfile(directory)
            member = tarfile.TarInfo("pipeline/fixture.txt")
            member.mode = 0o644
            member.size = 8
            archive.addfile(member, io.BytesIO(b"fixture\n"))
        self.release = {"version": 1, "synthetic_only": True, "target": operator.TARGET, "scope": "dev",
                        "commit": "f" * 40, "config": str(self.config_path), "archive": str(self.archive_path),
                        "files": [{"path": "pipeline/fixture.txt", "sha256": sha(b"fixture\n"), "mode": 0o644}]}
        self.bind()

    def bind(self):
        self.release["config_sha256"] = sha(self.config_path.read_bytes())
        self.release["archive_sha256"] = sha(self.archive_path.read_bytes())
        self.release["config_files"] = {p.name: sha(p.read_bytes()) for p in self.settings.iterdir()}
        self.release_path.write_text(json.dumps(self.release))

    def invoke(self, script, args):
        before = {str(p): sha(p.read_bytes()) for p in self.root.rglob("*") if p.is_file()}
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", [str(script), *args]), redirect_stdout(out), redirect_stderr(err):
            with self.assertRaises(SystemExit) as exit_context:
                runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(err.getvalue(), "")
        self.assertNotIn("HPCS_NONFUNCTIONAL_DO_NOT_ECHO", out.getvalue())
        self.assertEqual({str(p): sha(p.read_bytes()) for p in self.root.rglob("*") if p.is_file()}, before)
        result = json.loads(out.getvalue())
        self.assertIs(result["offline"], True)
        self.assertIs(result["live_operations_performed"], False)
        return exit_context.exception.code, result

    def runtime(self, *extra):
        return self.invoke(REPO / "scripts/runtime.py", ["--config", str(self.config_path), "--task", "validate",
                                                        "--run-id", "synthetic-check", *extra])

    def archive(self):
        return self.invoke(REPO / "scripts/phase2_operator.py", ["validate-release", "--offline",
                           "--release-manifest", str(self.release_path), "--archive", str(self.archive_path),
                           "--config", str(self.config_path)])

    def rejected(self, result, code):
        self.assertEqual(result[0], 2)
        self.assertEqual(result[1]["error_code"], code)

    def test_bundle_policy_checked_after_digest_binding(self):
        settings = self.settings / "settings.yaml"
        settings.write_bytes(settings.read_bytes().replace(b"gpt-6.1-sol", b"HPCS_NONFUNCTIONAL_DO_NOT_ECHO"))
        self.bind()
        self.rejected(self.runtime(), "CONFIG_POLICY_INVALID")
        self.rejected(self.archive(), "CONFIG_POLICY_INVALID")

    def test_positive_regular_inventory_and_omitted_no_push(self):
        code, result = self.archive()
        self.assertEqual(code, 0)
        self.assertEqual(result["verified_regular_members"], 1)
        self.assertFalse(result["committed_source_verified"])
        self.assertEqual(self.runtime()[0], 0)
        self.assertFalse((self.root / "corpus").exists())

    def test_duplicate_json_and_unknown_arguments_are_sanitized(self):
        self.config_path.write_text('{"version": 1, "version": 2, "secret": "HPCS_NONFUNCTIONAL_DO_NOT_ECHO"}')
        self.rejected(self.runtime(), "CONFIG_POLICY_INVALID")
        self.rejected(self.invoke(REPO / "scripts/runtime.py", ["--HPCS_NONFUNCTIONAL_DO_NOT_ECHO"]), "CLI_ARGUMENT_INVALID")

    def test_credential_descriptor_never_touches_store_metadata(self):
        original_stat = Path.stat
        original_resolve = Path.resolve

        def stat_guard(path, *args, **kwargs):
            self.assertNotIn(".credentials", path.parts)
            return original_stat(path, *args, **kwargs)

        def resolve_guard(path, *args, **kwargs):
            self.assertNotIn(".credentials", path.parts)
            return original_resolve(path, *args, **kwargs)

        with patch.object(Path, "stat", stat_guard), patch.object(Path, "resolve", resolve_guard):
            self.assertEqual(self.runtime()[0], 0)
            self.assertEqual(self.archive()[0], 0)

    def test_config_and_archive_symlinks_and_mode_drift_rejected(self):
        source = self.config_path.with_suffix(".original")
        self.config_path.rename(source)
        self.config_path.symlink_to(source)
        self.rejected(self.runtime(), "CONFIG_POLICY_INVALID")
        self.config_path.unlink()
        source.rename(self.config_path)
        self.release["files"][0]["mode"] = 0o755
        self.bind()
        self.rejected(self.archive(), "ARCHIVE_MEMBER_MISMATCH")

    def concatenated_archive(self, name):
        extra = io.BytesIO()
        with tarfile.open(fileobj=extra, mode="w") as archive:
            member = tarfile.TarInfo(name)
            member.mode = 0o644
            member.size = 8
            archive.addfile(member, io.BytesIO(b"fixture\n"))
        with self.archive_path.open("ab") as stream:
            stream.write(extra.getvalue())
        self.bind()

    def test_concatenated_private_env_rejected(self):
        self.concatenated_archive(".env")
        self.rejected(self.archive(), "ARCHIVE_MEMBER_FORBIDDEN")

    def test_concatenated_unlisted_script_rejected(self):
        self.concatenated_archive("scripts/unlisted.txt")
        self.rejected(self.archive(), "ARCHIVE_MEMBER_MISMATCH")

    def test_zero_padding_accepted_but_nonzero_trailer_rejected(self):
        with self.archive_path.open("ab") as stream:
            stream.write(bytes(517))
        self.bind()
        positive = self.archive()
        self.assertEqual(positive[0], 0, positive[1])
        with self.archive_path.open("ab") as stream:
            stream.write(b"unlisted trailer")
        self.bind()
        self.rejected(self.archive(), "ARCHIVE_MEMBER_MISMATCH")

    def test_invalid_stop_header_without_end_marker_rejected(self):
        original = self.archive_path.read_bytes()
        with tarfile.open(self.archive_path, "r:") as archive:
            last = archive.getmembers()[-1]
            end = last.offset_data + ((last.size + 511) // 512) * 512
        for trailer in (b"bad trailer", b"X" * 512):
            self.archive_path.write_bytes(original[:end] + trailer)
            self.bind()
            self.rejected(self.archive(), "ARCHIVE_MEMBER_MISMATCH")

    def test_compressed_envelopes_fail_closed(self):
        import bz2
        import gzip
        import lzma

        original = self.archive_path.read_bytes()
        for compress in (gzip.compress, bz2.compress, lzma.compress):
            self.archive_path.write_bytes(compress(original))
            self.bind()
            self.rejected(self.archive(), "ARCHIVE_MEMBER_MISMATCH")

    def test_dot_member_rejected_with_stable_error(self):
        self.release["files"][0]["path"] = "."
        self.bind()
        self.rejected(self.archive(), "ARCHIVE_MEMBER_FORBIDDEN")

    def test_directory_payload_and_file_ancestor_inventory_rejected(self):
        with tarfile.open(self.archive_path, "w") as archive:
            member = tarfile.TarInfo("pipeline/")
            member.type = tarfile.DIRTYPE
            member.size = 8
            archive.addfile(member, io.BytesIO(b"fixture\n"))
        self.bind()
        self.rejected(self.archive(), "ARCHIVE_MEMBER_FORBIDDEN")
        self.release["files"].append({"path": "pipeline/fixture.txt/nested", "sha256": sha(b"fixture\n"), "mode": 0o644})
        self.bind()
        self.rejected(self.archive(), "ARCHIVE_MEMBER_FORBIDDEN")

    def test_rehashed_action_still_checks_target_and_changed_paths(self):
        action = {"version": 1, "synthetic_only": True, "target": operator.TARGET, "kind": "deploy-dev", "scope": "dev",
                  "argv": ["/usr/bin/python3", str(REPO / "scripts/phase2_operator.py"), "deploy-dev",
                           "--host", operator.HOST, "--container", operator.CONTAINER,
                           "--release-manifest", str(self.release_path), "--archive", str(self.archive_path),
                           "--action-manifest", str(self.action_path)],
                  "prestate_sha256": "a" * 64, "changed_paths": ["/home/coder/health-panel-runtime/releases/" + "f" * 40],
                  "approval_reference": None}
        args = ["plan-action", "--offline", "--release-manifest", str(self.release_path),
                "--action-manifest", str(self.action_path)]
        for change, error in ((None, None), ("host", "TARGET_IDENTITY_MISMATCH"), ("path", "ACTION_POLICY_INVALID")):
            candidate = copy.deepcopy(action)
            if change == "host":
                candidate["argv"][4] = "unapproved.example"
            if change == "path":
                candidate["changed_paths"] = ["/home/coder/C.A.S.E./Family/Health"]
            candidate["command_sha256"] = sha(json.dumps(candidate["argv"]).encode())
            self.action_path.write_text(json.dumps(candidate))
            result = self.invoke(REPO / "scripts/phase2_operator.py", args)
            if error:
                self.rejected(result, error)
            else:
                self.assertEqual(result[0], 0)
                self.assertIs(result[1]["authorized"], False)


if __name__ == "__main__":
    unittest.main()
