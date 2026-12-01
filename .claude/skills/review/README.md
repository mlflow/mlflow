# PR review action

A `/review` comment runs `.github/workflows/review.yml`. Maintainers can also
use its manual dispatch with `dry_run=true` to preview a review before merge.

The action runs two independent review sessions in parallel:

| Reviewer    | Model       | Effort | Tools                                                              |
| ----------- | ----------- | ------ | ------------------------------------------------------------------ |
| Claude Code | Sonnet 5.5  | high   | Read, Grep, Glob                                                   |
| Codex       | GPT-6.2 Sol | high   | Shell/file inspection; filesystem read-only, tool network disabled |

Each session gets its own archive of the pinned PR head, the PR diff, title and
description, and a fresh copy of the frozen 2025 memory. Repository instructions,
project skills, later Git history, and host session memory are excluded. The
prompt is: “Review this PR. Its diff is in `.review/pr.diff`; its title and
description are in `.review/pr_context.json`.”

The CLIs handle model calls and tool execution. Both must finish before the
publisher can post findings or approve. Their findings are combined by exact
path/line/body equality, preserving distinct concerns and the strongest duplicate
severity. There is no extra model-based judge, semantic deduplication, confidence
filter, or runtime-verification pass. The JSON schema only supplies review anchors
and severity. A comment limit does not truncate the combined findings.

## Memory

The memory content remains in the separate memory PR:
https://github.com/mlflow/internal/pull/198

The workflow checks out `nailaopus/repo_knowledge/review_memory_2025` and the Codex
model catalog from pinned internal commit `7f6e6d460995d0be65fdad58aefbb8c1c3facaee`
using a read-only App token. Claude uses native auto-memory. Codex receives an `AGENTS.md` index
and the same five topic files. No session writes back to the frozen source.

## Feedback and publication

The existing workflow gate and separate publishing job remain. Bot requests are
limited to `mlflow-app[bot]` on its own same-repository `triage/issue-*` PRs.
Reviews are queued per PR, with the existing per-PR and bot daily limits.

The publisher refreshes feedback before posting. Resolved threads, author replies,
author thumbs-up/down dismissals, and existing bot comments use deterministic
matching. Anchored findings use the existing ten-line location window; this can
match distinct concerns close together. PR-level fallbacks match exact finding
text after the bot footer is removed. Out-of-hunk low-severity findings keep the
existing posting policy; firm/block findings without a usable anchor are posted
as conversation comments with permalinks and dismissal controls.

Approval remains a code decision: a recognized XS/S/M/L size, no opt-out, no new
or unresolved concerns, and no outstanding human changes request. A clean XL PR
requests team review. The review App is the publisher; the agents receive no
GitHub publishing or MLflow tracking credentials. A completed same-head review
is reused while refreshing approval state; `/review --no-cache` starts a new one.

## Traces, cost and artifacts

The parent creates one PR review trace. The official `@mlflow/claude-code`
integration exports Claude's model/tool transcript as a separate linked trace.
Codex's rollout supplies model/tool spans inside the PR trace, with observed
timings and cache-aware usage. The generated `review.json` and posted summary
record the combined reviewer cost estimate. Costs are list-price estimates,
not billed Databricks spend; do not add linked Claude trace costs to the combined
record again.

Export failures retain completed findings and the saved CLI streams/transcripts
in the workflow artifacts. Incomplete cost capture is identified explicitly.
The publisher's actual approval and comment count are recorded on the original
trace as the existing `approved` and `comments_posted` assessments.

Installers use CLI major-version bounds and a seven-day release-age cooldown.
Node.js 24 runs the TypeScript transcript helper directly. The Python runner
uses `mlflow-tracing`; it does not depend on LiteLLM.
