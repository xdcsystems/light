#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""PostToolUse hook: remind Claude to pipe large (>40-line) Bash logs through ai_worker.sh."""

import json
import sys


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0

    tool_input = payload.get("tool_input") or {}
    cmd = str(tool_input.get("command") or "")
    if "ai_worker.sh" in cmd:
        return 0

    tool_response = payload.get("tool_response") or {}
    if isinstance(tool_response, dict):
        stdout_text = str(tool_response.get("stdout") or "")
        stderr_text = str(tool_response.get("stderr") or "")
        combined = stdout_text + ("\n" if stdout_text and stderr_text else "") + stderr_text
    else:
        combined = str(tool_response)

    line_count = len(combined.splitlines()) if combined else 0
    if line_count <= 40:
        return 0

    out = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": (
                f"The previous Bash command returned {line_count} lines directly into context. "
                "In this repository, build, clang-tidy, test, and diff outputs > 20 lines should "
                "be piped through ~/.local/bin/ai_worker.sh (free Google AI Studio) to summarize "
                "instead of consuming paid Claude context."
            ),
        }
    }
    sys.stdout.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
