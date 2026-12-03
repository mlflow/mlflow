#!/usr/bin/env bash
# Caps foreground Bash timeouts for the CI agents. On PreToolUse it denies a call above the cap.
# On any other event (SessionStart, SubagentStart) it states the cap, so agents know it before
# their first call. Local sessions are not capped.
set -euo pipefail

[[ "${GITHUB_ACTIONS:-}" == "true" ]] || exit 0

jq '
  120000 as $cap
  | if .hook_event_name == "PreToolUse" then
      .tool_input
      | select(.run_in_background != true and (.timeout // $cap) > $cap)
      | {
          hookSpecificOutput: {
            hookEventName: "PreToolUse",
            permissionDecision: "deny",
            permissionDecisionReason: "Foreground Bash timeout must be at most \($cap) ms. Retry with a shorter timeout, or use run_in_background: true for longer commands."
          }
        }
    else
      {
        hookSpecificOutput: {
          hookEventName: .hook_event_name,
          additionalContext: "A hook denies foreground Bash calls whose timeout is above \($cap) ms. Longer commands need run_in_background: true."
        }
      }
    end
'
