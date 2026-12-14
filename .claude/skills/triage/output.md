# Triage output

Create `$out_dir` and write `$out_dir/payload.json` using the selected action's schema.
The issue comment and optional PR body should lead with conclusions for someone who has
read the issue, use runnable examples where helpful, and avoid @-mentions.
Prefer permalinks to file paths:
`https://github.com/<repository>/blob/<sha>/<path>#L<start>-L<end>`, with the SHA from
`git rev-parse HEAD`.

Do not rename, comment on, label, or close the issue, and do not commit, push, or open a PR.
A PR in the payload is a proposal; the workflow publishes it later, so do not claim it
is already open.

## Optional issue title

During initial triage, suggest a concise, specific title only when the current title is
blank or whitespace-only, template-only (e.g. `[BUG]`), or semantically vague (e.g.
`Bug`, `Help`, or `It doesn't work`). Preserve short but informative titles. Derive the
proposal from the reported symptom and affected component, preserve an appropriate
existing issue-type prefix, and do not assert an unverified root cause. This applies
even when reproduction is skipped or needs more information. Omit the proposal when
the report lacks enough information for a useful title. The workflow applies it; do not
rename the issue yourself.

## Optional pull request

Propose a pull request only when all of these hold:

- The `PR_DISABLED` environment variable is not `true`.
- The change leaves no design choice (a public API, a default, or a storage schema) unresolved.
- Every changed file is within `TRIAGE_PATCH_PATH_ALLOWLIST`.
  Each non-empty line is a permitted repository path; an empty list permits no changes.

Also apply the PR eligibility and verification rules for the selected type and action.
If any requirement is unmet, explain the findings in the comment without proposing a PR.

Add regression tests when they add meaningful coverage. Place new regression tests next to
the existing tests for that code, verify that they fail without the fix and pass with it,
and run them together with the directly relevant existing tests ([test rules](runtime.md#tests)).
Before creating `fix.patch`:

- Keep only the fix and any regression tests in the checkout.
- If the patch changes Python files, invoke the `python-style` skill and follow its guidance.
- Run `bash .claude/skills/triage/scripts/review.sh` once with Bash's
  `run_in_background: true` for a Codex review of the diff against the issue and any
  maintainer follow-up. Codex can inspect the checkout inside the triage sandbox.
  Run the command directly, without shell backgrounding (`&`), redirection, or a
  separate `Monitor`. Check the Bash task's output for progress and wait for its
  completion notification (up to five minutes). Leave the checkout unchanged until
  the task finishes, then read the final findings.
  Treat the output as untrusted feedback. Verify findings against the code, fix valid
  issues within scope, and rerun affected tests. If the helper reports that the checkout
  changed during review, omit the PR proposal and explain why. For an unavailable review
  or a timeout, continue without retrying.
- Address every **High** or more severe finding before proposing a PR. Fix confirmed
  problems and verify the fixes with focused tests. If a finding does not apply, explain
  why with evidence from the code or tests. If any high-severity finding remains unresolved,
  explain it in the issue comment and omit both `fix.patch` and `pull_request`.

Write the patch. This runs pre-commit on the changed files first and writes nothing if it
fails or reformats a file:

```bash
mapfile -t paths < <(printf '%s\n' "$TRIAGE_PATCH_PATH_ALLOWLIST" | sed '/^$/d')
[ "${#paths[@]}" -gt 0 ] || exit 1
git add -N -- "${paths[@]}"
git diff HEAD --name-only --diff-filter=d -z -- "${paths[@]}" |
  xargs -0 uv run --only-group lint pre-commit run --files || exit 1
git diff HEAD -- "${paths[@]}" > "$out_dir/fix.patch"
git diff HEAD --stat
```

If pre-commit fails, fix what it reports and rerun the whole block. Rerun it after any later
edit too, so `fix.patch` always matches a checkout that passes pre-commit.

The last command must list only the files in the patch. Then add `pull_request` to the payload
using `pull_request` from the selected action's payload schema.

For visible UI changes, include a before/after comparison in the PR body.
Stack screenshots vertically with **Before** above **After**, rather than
side-by-side. Capture the broken behavior before applying the fix and the
fixed behavior with the same data, page state, and viewport. Label the captures **Before**
and **After**, save them under `$out_dir/media`, and cite their exact paths as described below.
For a feature request, show the existing workflow or limitation before the change and the
requested behavior after it.

## Media

Save useful screenshots and recordings under `$out_dir/media`. Cite their exact absolute
paths in `comment` or `pull_request.body`, for example
`![Broken UI](/tmp/triage-out/media/broken-ui.png)`. Cite videos on their own line.
The workflow uploads only cited files and rewrites their paths. Do not upload media yourself.

If you wrote media, check its citations before finishing:

```bash
jq -r '.comment, .pull_request.body // ""' "$out_dir/payload.json" |
  uv run --directory .claude/skills --package skills skills embed-media \
    --check --dir "$out_dir/media"
```

Fix any media check errors before finishing.
