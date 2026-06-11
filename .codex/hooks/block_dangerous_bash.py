#!/usr/bin/env python3

import json
import re
import sys


def main() -> int:
    payload = json.load(sys.stdin)

    tool_input = payload.get("tool_input", {})
    command = tool_input.get("command", "")

    dangerous_patterns = [
        r"\brm\s+-rf\b",
        r"\bgit\s+reset\s+--hard\b",
        r"\bgit\s+clean\s+-fd\b",
        r"\bconda\s+remove\b",
        r"\bpip\s+uninstall\b",
        r"\bsudo\b",
        r">\s*/dev/sd[a-z]",
        r"\bdd\s+if=",
    ]

    for pattern in dangerous_patterns:
        if re.search(pattern, command):
            print(
                json.dumps(
                    {
                        "hookSpecificOutput": {
                            "hookEventName": "PreToolUse",
                            "permissionDecision": "deny",
                            "permissionDecisionReason": (
                                "Blocked by project hook: dangerous shell command detected."
                            ),
                        }
                    }
                )
            )
            return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())