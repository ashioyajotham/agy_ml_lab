#!/usr/bin/env python3
"""Antigravity PreToolUse hook enforcing human approval on locked protocol files.

Reads a camelCase PreToolUse JSON payload from stdin and writes a decision JSON
object to stdout:
- "force_ask" when an agent attempts to edit or overwrite locked evaluation
  protocol files or the append-only experiment registry.
- "allow" for all other workspace files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROTECTED_SUFFIXES: tuple[str, ...] = (
    "src/data.py",
    "src/evaluate.py",
    "tests/test_leakage.py",
    "experiments/registry.jsonl",
)


def _extract_target_path(payload: dict) -> str:
    tool_call = payload.get("toolCall") or {}
    args = tool_call.get("args") or {}
    for key in ("Path", "path", "TargetFile", "file_path"):
        val = args.get(key)
        if isinstance(val, str) and val:
            return val
    return ""


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print(json.dumps({"decision": "allow"}))
        return 0

    raw_path = _extract_target_path(payload)
    if not raw_path:
        print(json.dumps({"decision": "allow"}))
        return 0

    normalized = Path(raw_path).as_posix()
    for suffix in PROTECTED_SUFFIXES:
        if normalized == suffix or normalized.endswith(f"/{suffix}"):
            print(
                json.dumps(
                    {
                        "decision": "force_ask",
                        "reason": (
                            f"Research Integrity Guard: '{suffix}' is a locked protocol file. "
                            "Modifying it changes eval_protocol_hash or experiment provenance and "
                            "requires explicit human approval."
                        ),
                    }
                )
            )
            return 0

    print(json.dumps({"decision": "allow"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
