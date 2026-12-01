# MLflow feature map

This directory is the maintained source for verifying MLflow's user-facing behavior. Read this
index before driving MLflow, then use the matching feature file as the recipe.

## Baseline preconditions

- Start servers from the checkout under test as described in
  [Servers](../../verify/references/servers.md), with a disposable data directory per run.
- Drive the UI with `agent-browser` as described in
  [Browser checks and evidence](../../verify/references/browser.md).
- Never drive a server or browser session that this run did not start.

## Driving conventions

- Start every recipe from a fresh server unless its preconditions say otherwise.
- Create data through the public SDK, REST API, or UI, never by writing to the database.
- Prefer accessible roles and names over CSS selectors or DOM position.
- Write each step as a shell command, so any agent can run it.
- Treat every command as literal. Keep quoted names and flags unchanged.

## Proof and skip reporting

- Exercise the real user path, not internal setters or test-only endpoints.
- Capture the action and the resulting state, not only the final screen.
- Confirm a mutation with a second, read-only view of the stored value.
- Report an unreachable path with the command you tried and the unmet precondition.
- Never report a skipped entry point as verified through a different path.

## Feature entry contract

Each feature file is named `<feature-id>.md`, using lowercase words joined by hyphens. It starts
with YAML front matter:

```yaml
---
last_proven: "<40-character commit SHA on master where every check last passed>"
paths:
  - <repository path prefix whose changes affect this feature>
---
```

Then an H1 title and one paragraph describing the user-visible behavior, followed by exactly
these four H2 sections in this order:

1. `Sub-features` lists one `` - `sub-feature-id` description `` bullet per behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with <harness>` starts with a line that is exactly `Preconditions:`, followed by
   the shared setup, then has one bullet per
   sub-feature that names its id in backticks and pairs a user action with an exact command and
   the observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

Keep implementation details out of the map. Name only user paths, stable handles, required
state, commands, and observable proof.

## How to add or change an entry

Prove every new or changed check live on master, set `last_proven` to that commit, and run
`uv run .claude/skills/feature-verify/scripts/feature_map.py validate`. `last_proven` vouches for
every check in the file, so leave out any sub-feature you couldn't prove, and add it once it's
proven.

- **New feature.** Add `<feature-id>.md` following the contract and list it under Features.
- **New check.** Add a sub-feature bullet and a matching driving bullet.
- **Gotcha.** Add a bullet under the feature's `Gotchas`.
- **Incident.** Tag the sub-feature with its issue,
  `` - `sub-feature-id` (incident: https://github.com/mlflow/mlflow/issues/<number>) description ``,
  and add a driving bullet that walks the path that failed. Incident checks are re-proven on
  every maintenance pass and are never removed without a maintainer's approval.

## Features

The map has no features yet.
