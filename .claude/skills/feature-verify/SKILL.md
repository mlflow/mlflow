---
name: feature-verify
description: Prove a change to MLflow works by driving the affected features the way a user does, using the maintained feature map, then post the evidence on the PR for reviewers to judge. Use before saying a user-facing change is done, or when asked to verify a PR or branch in the running app.
---

# Verify a change through the feature map

Prove the change in the running app, not with tests alone. Follow the
[feature map](features/README.md) for every feature the change touches, and report what you
observed, including what you couldn't verify.

## 1. Find the affected features

From the checkout under test, list the changed files and match them to features:

```bash
git diff --name-only "$(git merge-base HEAD origin/master)" |
  uv run .claude/skills/feature-verify/scripts/feature_map.py match
```

Read the map's README and every matched feature file. For each path under `unmapped` that a user
can reach, find its entry points in the code, plan checks for it, and record an `unmapped`
learning. Also plan checks for the behavior the change itself adds or fixes.

## 2. Launch

Follow [Servers](../verify/references/servers.md), and for UI checks also
[Browser checks and evidence](../verify/references/browser.md). Those references use these
variables. Set them for a local run:

```bash
trusted_checkout=$(git rev-parse --show-toplevel)
pr_checkout=$trusted_checkout
tmp_dir=$(mktemp -d)
mkdir -p "$tmp_dir/out/media" "$tmp_dir/work"
```

To compare against the base, add a worktree at the merge base under `$tmp_dir/checkouts/base`
and give it its own data and log paths, as the references describe.

## 3. Doctor

Before the first check, and again after any surprising result, confirm the instance is worth
driving:

- The process you started is alive: `kill -0 "$(cat "$tmp_dir/work/pr/backend.pid")"`.
- It answers: `curl -fsS --max-time 2 http://localhost:5000/health`.
- It owns the port and runs from the checkout under test: compare
  `lsof -nP -iTCP:5000 -sTCP:LISTEN -t` with your PID, then check its directory with
  `lsof -a -p <pid> -d cwd`.

If any check fails, stop and restart from Launch. Never drive an instance that fails these checks.

## 4. Drive

Run every driving bullet of each matched feature, including every incident check, plus the
checks you planned for the change. Record the exact input, the expected result, and the observed
result of each. For a bug fix, reproduce the failure on the base before verifying the fix.

- If a step fails as written but the product works another way, finish the check the working
  way and record a `recipe_failed` learning with the fix.
- If you hit a trap the feature file doesn't mention, record a `new_gotcha` learning.
- Never weaken a check to make it pass. If a check stays inconclusive after a retry, record a
  gap with the command, the error, and what you tried.

## 5. Evidence

Follow the evidence rules in the map's README and in the browser reference. Save media under
`$tmp_dir/out/media`. Evidence must survive cleanup.

## 6. Cleanup

Stop the processes you started, as [Servers](../verify/references/servers.md) describes, and
remove any base worktree you added. Then confirm the evidence still exists.

## 7. Report

Write `$tmp_dir/out/report.json` following the [report schema](report.schema.yml), then
validate and preview it:

```bash
uv run .claude/skills/feature-verify/scripts/report.py render --report "$tmp_dir/out/report.json"
```

Show the user the preview. Post it only after the user agrees:

```bash
uv run .claude/skills/feature-verify/scripts/report.py post \
  --report "$tmp_dir/out/report.json" --pr <number>
```

The comment asks reviewers for a verdict, `/verification good` or `/verification bad <reason>`,
and maintenance reads its learnings and bad verdicts, so report only what you observed.
