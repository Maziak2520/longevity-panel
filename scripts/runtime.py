#!/usr/bin/env python3
"""Validate a dev runtime envelope without auth, corpus access or stage dispatch.

Execution authority and installed-runtime verification remain separate gates.
This entrypoint does not implement or advertise live acceptance execution.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parent.parent))

from scripts.phase2_operator import (
    JsonParser, json_cli, load_release, read_object, require, validate_config,
)


def main(argv=None):
    parser = JsonParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args(argv)
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", args.run_id) is not None,
            "CONFIG_POLICY_INVALID")
    envelope, _ = read_object(args.config, "CONFIG_POLICY_INVALID")
    release_path = envelope.get("release_manifest")
    require(isinstance(release_path, str), "CONFIG_POLICY_INVALID")
    release = load_release(release_path)
    config, config_hash = validate_config(args.config, release_path, release)
    require(args.task in config["allowed_tasks"], "TASK_NOT_ALLOWED")
    require(args.task == "validate", "OPERATION_AUTHORITY_REQUIRED")
    return {"status": "VALIDATED_OFFLINE", "config_sha256": config_hash,
            "release_commit": release["commit"], "installed_identity_verified": False,
            "provider_verified": False, "committed_source_verified": False}


if __name__ == "__main__":
    raise SystemExit(json_cli(main))
