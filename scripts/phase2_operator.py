#!/usr/bin/env python3
"""Read-only release/config validation and action previews; not a deployment tool."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile

TARGET = "home-infra/code-server-host/case-server-health-panel"
HOST = "code-server-host"
CONTAINER = "case-server"
CREDENTIAL_ROOT = "/home/coder/docker-config/Devel/.credentials"
ENVIRONMENT = {
    "HOME": "/home/coder", "USER": "coder", "TZ": "Europe/Prague",
    "PATH": "/home/coder/.npm-global/bin:/usr/local/bin:/usr/bin:/bin",
}
LLM = {
    "provider": "openai-codex", "model": "gpt-6.1-sol",
    "api": "openai-codex-responses", "base_url": "https://chatgpt.com/backend-api",
    "fallback": False,
}
AUDIO = {"provider": "groq", "purpose": "audio-transcription-only", "fallback": False}
CONFIG_FILES = {"settings.yaml", "topics.yaml", "experts.yaml"}
MAX_DOCUMENT = 1024 * 1024
MAX_ARCHIVE = 256 * 1024 * 1024
MAX_MEMBERS = 10000
PRIVATE_PARTS = {".credentials", ".pi-sessions", ".git", "C.A.S.E.", "auth.json", "credentials.enc"}


class ContractError(Exception):
    """Only stable, non-sensitive error codes cross the CLI boundary."""


class JsonParser(argparse.ArgumentParser):
    def error(self, message):
        raise ContractError("CLI_ARGUMENT_INVALID")


def require(condition, code):
    if not condition:
        raise ContractError(code)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hex_digest(value, length=64):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % length, value) is not None


def literal_path(value, code):
    require(isinstance(value, str) and value.startswith("/") and "\\" not in value
            and all(ord(c) >= 32 for c in value) and "${" not in value, code)
    path = Path(value)
    require(str(path) == value and ".." not in path.parts, code)
    return path


def private_path(path):
    return any(p in PRIVATE_PARTS or p == ".env" or p.startswith(".env.") for p in path.parts)


def input_path(value, code):
    path = literal_path(str(value), code)
    # Reject protected names before even checking filesystem metadata.
    require(not private_path(path), code)
    require(not any(p.is_symlink() for p in (path, *path.parents)), code)
    require(stat.S_ISREG(path.stat().st_mode), code)
    return path


def read_bytes(value, code, limit=MAX_DOCUMENT):
    try:
        path = input_path(value, code)
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        require(len(data) <= limit, code)
        return data
    except OSError:
        raise ContractError(code) from None


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read_object(value, code):
    data = read_bytes(value, code)
    try:
        obj = json.loads(data, object_pairs_hook=unique_object)
    except (ValueError, UnicodeError, RecursionError):
        raise ContractError(code) from None
    require(isinstance(obj, dict), code)
    return obj, data


def load_release(path):
    code = "RELEASE_MANIFEST_INVALID"
    release, _ = read_object(path, code)
    require(set(release) == {"version", "synthetic_only", "commit", "target", "scope",
                            "archive", "config", "archive_sha256", "config_sha256",
                            "config_files", "files"}, code)
    require(type(release["version"]) is int and release["version"] == 1
            and type(release["synthetic_only"]) is bool and hex_digest(release["commit"], 40), code)
    require(release["target"] == TARGET and release["scope"] == "dev", "TARGET_IDENTITY_MISMATCH")
    for name in ("archive", "config"):
        literal_path(release[name], code)
    require(hex_digest(release["archive_sha256"]) and hex_digest(release["config_sha256"]), code)
    bundle = release["config_files"]
    require(isinstance(bundle, dict) and set(bundle) == CONFIG_FILES
            and all(hex_digest(h) for h in bundle.values()), "CONFIG_BUNDLE_MISMATCH")
    require(isinstance(release["files"], list) and 0 < len(release["files"]) <= MAX_MEMBERS, code)
    return release


def validate_config(path, release_path, release):
    code = "CONFIG_POLICY_INVALID"
    config, data = read_object(path, code)
    require(digest(data) == release["config_sha256"], "CONFIG_DIGEST_MISMATCH")
    require(str(path) == release["config"], code)
    require(set(config) == {"version", "synthetic_only", "scope", "target", "release_commit",
                           "release_manifest", "corpus_root", "config_dir", "allowed_tasks",
                           "publish_enabled", "llm", "audio", "credentials", "environment"}, code)
    require(type(config["version"]) is int and config["version"] == 1
            and type(config["synthetic_only"]) is bool
            and config["synthetic_only"] == release["synthetic_only"], code)
    require(config["target"] == TARGET and config["scope"] == "dev", "TARGET_IDENTITY_MISMATCH")
    require(config["release_commit"] == release["commit"]
            and config["release_manifest"] == str(release_path), code)
    require(config["publish_enabled"] is False and config["llm"] == LLM
            and config["audio"] == AUDIO and config["environment"] == ENVIRONMENT, code)
    # Equality alone would accept integer 0 in place of a boolean false.
    require(config["llm"]["fallback"] is False and config["audio"]["fallback"] is False, code)
    tasks = config["allowed_tasks"]
    require(isinstance(tasks, list) and tasks and all(isinstance(t, str) for t in tasks)
            and len(set(tasks)) == len(tasks) and set(tasks) <= {"validate", "acceptance"}
            and "validate" in tasks, code)
    credentials = config["credentials"]
    require(isinstance(credentials, dict) and set(credentials) == {"root", "access", "selected_files"}
            and credentials["root"] == CREDENTIAL_ROOT and credentials["access"] == "read-only", code)
    selected = credentials["selected_files"]
    require((selected is None and config["synthetic_only"])
            or (isinstance(selected, list) and selected
                and all(isinstance(s, str) and s not in (".", "..") and s
                        and "/" not in s and "\\" not in s and all(ord(c) >= 32 for c in s) for s in selected)
                and len(set(selected)) == len(selected)), code)
    # Credential and corpus descriptors are lexical only: no resolve/stat/read.
    corpus = literal_path(config["corpus_root"], code)
    require(not private_path(corpus), code)
    config_dir = literal_path(config["config_dir"], code)
    require(not private_path(config_dir), code)
    bundle = {}
    for name, expected in release["config_files"].items():
        contents = read_bytes(config_dir / name, "CONFIG_BUNDLE_MISMATCH")
        require(digest(contents) == expected, "CONFIG_BUNDLE_MISMATCH")
        bundle[name] = contents
    validate_settings(bundle)
    return config, digest(data)


def validate_settings(bundle):
    import yaml

    code = "CONFIG_POLICY_INVALID"
    try:
        documents = {name: yaml.safe_load(data) for name, data in bundle.items()}
    except (yaml.YAMLError, UnicodeError, RecursionError):
        raise ContractError(code) from None
    require(all(isinstance(value, dict) for value in documents.values()), code)
    settings = documents["settings.yaml"]
    extraction = settings.get("extraction")
    require(isinstance(extraction, dict) and all(extraction.get(key) == "cli/openai-codex:gpt-6.1-sol"
            for key in ("model", "build_model", "build_map_model")), code)
    providers = settings.get("providers")
    require(providers == {"openai-codex": {"enabled": True}}
            and providers["openai-codex"]["enabled"] is True, code)
    transcription = settings.get("transcription")
    require(isinstance(transcription, dict) and transcription.get("provider") == "groq"
            and transcription.get("model") == "whisper-large-v3"
            and transcription.get("use_for_youtube") is False
            and transcription.get("use_for_podcast_audio") is True, code)
    corpus = "${CASE_BASE_DIR}/Family/Health/Longevity/Health-Panel"
    require(settings.get("paths") == {"knowledge_store": corpus,
            "skill_output": corpus + "/.claude/skills/health-panel"}, code)
    require(isinstance(documents["experts.yaml"].get("experts"), list)
            and isinstance(documents["topics.yaml"].get("topics"), dict), code)


def member_path(name, directory=False):
    code = "ARCHIVE_MEMBER_FORBIDDEN"
    require(isinstance(name, str) and name and "\\" not in name
            and all(ord(c) >= 32 for c in name), code)
    literal = name[:-1] if directory and name.endswith("/") else name
    path = PurePosixPath(literal)
    require(path.parts and not path.is_absolute() and ".." not in path.parts and str(path) == literal
            and not private_path(path), code)
    require(path.parts[0] in {"pipeline", "scripts", "config"} or literal == "requirements.txt", code)
    return literal


def validate_archive(path, release):
    code = "ARCHIVE_MEMBER_MISMATCH"
    require(str(path) == release["archive"], code)
    expected = {}
    for item in release["files"]:
        require(isinstance(item, dict) and set(item) == {"path", "sha256", "mode"}, code)
        name = member_path(item["path"])
        require(name not in expected, "ARCHIVE_MEMBER_FORBIDDEN")
        require(hex_digest(item["sha256"]) and type(item["mode"]) is int
                and item["mode"] in (0o644, 0o755), code)
        expected[name] = item
    require(not any(str(parent) in expected for name in expected
                    for parent in PurePosixPath(name).parents), "ARCHIVE_MEMBER_FORBIDDEN")
    try:
        archive_path = input_path(path, "ARCHIVE_DIGEST_MISMATCH")
        # Hash and inspect the same open archive; never extract anything.
        with archive_path.open("rb") as stream:
            archive_hash = hashlib.sha256()
            size = 0
            while chunk := stream.read(MAX_DOCUMENT):
                size += len(chunk)
                require(size <= MAX_ARCHIVE, "ARCHIVE_MEMBER_FORBIDDEN")
                archive_hash.update(chunk)
            require(archive_hash.hexdigest() == release["archive_sha256"], "ARCHIVE_DIGEST_MISMATCH")
            stream.seek(0)
            seen, regular, payload_size = set(), set(), 0
            # Release format is raw git TAR; compression must not hide trailing bytes.
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                for member in archive:
                    name = member_path(member.name, member.isdir())
                    require(name not in seen and len(seen) < MAX_MEMBERS, "ARCHIVE_MEMBER_FORBIDDEN")
                    seen.add(name)
                    require(member.isdir() or member.isreg(), "ARCHIVE_MEMBER_FORBIDDEN")
                    require(not member.mode & ~0o777, "ARCHIVE_MEMBER_FORBIDDEN")
                    if member.isdir():
                        require(member.size == 0, "ARCHIVE_MEMBER_FORBIDDEN")
                        require(any(p.startswith(name + "/") for p in expected), code)
                        continue
                    require(name in expected and member.mode == expected[name]["mode"], code)
                    payload_size += member.size
                    require(0 <= member.size and payload_size <= MAX_ARCHIVE, "ARCHIVE_MEMBER_FORBIDDEN")
                    content_hash = hashlib.sha256()
                    with archive.extractfile(member) as content:
                        while chunk := content.read(MAX_DOCUMENT):
                            content_hash.update(chunk)
                    require(content_hash.hexdigest() == expected[name]["sha256"], code)
                    regular.add(name)
                # Recheck from the last member boundary: iteration can consume and
                # discard a zero, malformed or truncated header before stopping.
                stream.seek(archive.offset)
                while block := stream.read(tarfile.BLOCKSIZE):
                    require(stream.tell() <= MAX_ARCHIVE, "ARCHIVE_MEMBER_FORBIDDEN")
                    if any(block):
                        trailing = tarfile.TarInfo.frombuf(block, archive.encoding, archive.errors)
                        name = member_path(trailing.name, trailing.isdir())
                        require(name not in seen, "ARCHIVE_MEMBER_FORBIDDEN")
                        raise ContractError(code)
            require(regular == set(expected), code)
    except (OSError, tarfile.TarError, EOFError, ValueError):
        raise ContractError(code) from None
    return archive_hash.hexdigest(), len(regular)


def plan_action(path, release_path, release):
    code = "ACTION_POLICY_INVALID"
    action, _ = read_object(path, code)
    require(set(action) == {"version", "synthetic_only", "target", "kind", "scope", "argv",
                           "command_sha256", "prestate_sha256", "changed_paths", "approval_reference"}, code)
    require(type(action["version"]) is int and action["version"] == 1
            and type(action["synthetic_only"]) is bool
            and action["synthetic_only"] == release["synthetic_only"], code)
    require(action["target"] == TARGET and action["scope"] == "dev", "TARGET_IDENTITY_MISMATCH")
    argv = action["argv"]
    require(isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv), code)
    require(hex_digest(action["command_sha256"])
            and digest(json.dumps(argv).encode()) == action["command_sha256"], "ACTION_COMMAND_MISMATCH")
    require(action["kind"] == "deploy-dev" and argv[:3] == ["/usr/bin/python3", str(Path(__file__).absolute()), "deploy-dev"], code)
    require(len(argv) in (13, 15) and len(set(argv[3::2])) == len(argv[3::2]), code)
    options = dict(zip(argv[3::2], argv[4::2]))
    require(set(options) in ({"--host", "--container", "--release-manifest", "--archive", "--action-manifest"},
                             {"--host", "--container", "--release-manifest", "--archive", "--action-manifest", "--evidence"}), code)
    require(options["--host"] == HOST and options["--container"] == CONTAINER, "TARGET_IDENTITY_MISMATCH")
    require(options["--release-manifest"] == str(release_path) and options["--archive"] == release["archive"]
            and options["--action-manifest"] == str(path), code)
    if "--evidence" in options:
        require(not private_path(literal_path(options["--evidence"], code)), code)
    require(hex_digest(action["prestate_sha256"]), code)
    paths = action["changed_paths"]
    require(isinstance(paths, list) and paths and all(isinstance(p, str) for p in paths)
            and len(set(paths)) == len(paths), code)
    roots = [Path("/home/coder/health-panel-runtime/releases") / release["commit"],
             Path("/home/coder/health-panel-runtime/config/dev"),
             Path("/home/coder/health-panel-dev/health-panel-case-subscription")]
    for value in paths:
        changed = literal_path(value, code)
        require(not private_path(changed) and (any(changed.is_relative_to(root) for root in roots)
                or value == "/home/coder/health-panel-runtime/config/dev.json"), code)
    approval = action["approval_reference"]
    require((approval is None and action["synthetic_only"])
            or (isinstance(approval, str) and approval and all(ord(c) >= 32 for c in approval)), code)
    return {"status": "PLAN_ONLY", "target": TARGET, "command_sha256": action["command_sha256"],
            "prestate_sha256": action["prestate_sha256"], "changed_paths": paths, "authorized": False}


def json_cli(operation):
    try:
        result = operation()
        exit_code = 0
    except ContractError as exc:
        result = {"status": "REJECTED", "error_code": str(exc)}
        exit_code = 2
    except Exception:
        result = {"status": "ERROR", "error_code": "CLI_INTERNAL_ERROR"}
        exit_code = 2
    result.update(offline=True, live_operations_performed=False)
    print(json.dumps(result, sort_keys=True))
    return exit_code


def main(argv=None):
    parser = JsonParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("command", choices=("validate-release", "preflight", "plan-action", "deploy-dev"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--release-manifest", required=True)
    for name in ("archive", "config", "action-manifest", "host", "container", "scope"):
        parser.add_argument("--" + name)
    args = parser.parse_args(argv)
    # No authority verifier or operational handler is in this bounded interface.
    # Absence of independent execution authority must fail before input/transport access.
    require(args.offline and args.command != "deploy-dev", "OPERATION_AUTHORITY_REQUIRED")
    require(args.host in (None, HOST) and args.container in (None, CONTAINER)
            and args.scope in (None, "dev"), "TARGET_IDENTITY_MISMATCH")
    if args.command == "preflight":
        require((args.host, args.container, args.scope) == (HOST, CONTAINER, "dev"), "TARGET_IDENTITY_MISMATCH")
    release = load_release(args.release_manifest)
    if args.command == "plan-action":
        require(args.action_manifest is not None, "ACTION_POLICY_INVALID")
        return plan_action(args.action_manifest, args.release_manifest, release)
    if args.command == "validate-release":
        require(args.archive is not None and args.config is not None, "CLI_ARGUMENT_INVALID")
    config_path = args.config if args.config is not None else release["config"]
    _, config_hash = validate_config(config_path, args.release_manifest, release)
    archive_hash, count = validate_archive(args.archive if args.archive is not None else release["archive"], release)
    return {"status": "VALIDATED_OFFLINE", "archive_sha256": archive_hash,
            "config_sha256": config_hash, "release_commit": release["commit"],
            "verified_regular_members": count, "committed_source_verified": False,
            "installed_identity_verified": False, "provider_verified": False}


if __name__ == "__main__":
    raise SystemExit(json_cli(main))
