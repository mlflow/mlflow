# MLflow feature map

This directory is the maintained source for verifying MLflow's user-facing behavior. Read this
index before driving MLflow, then use the matching feature file as the recipe.

## Baseline preconditions

- Start servers from the checkout under test as described in
  [Servers](../../review/references/servers.md), with a disposable data directory per run.
- Drive the UI as described in
  [Browser checks and evidence](../../review/references/browser.md), through the skill's
  [scripts/browser.sh](../scripts/browser.sh) wrapper.
- Never drive a server or browser session that this run did not start.

## Driving conventions

- Start every recipe from a fresh server unless its preconditions say otherwise.
- Create data through the public SDK, REST API, or UI, never by writing to the database.
- Prefer accessible roles and names over CSS selectors or DOM position.
- Run browser actions through `$browser`, the feature-verify skill's [scripts/browser.sh](../scripts/browser.sh). It
  supplies the verify session, human input mode, and the init script, so a recipe names only the
  action.
- Generalized tool use is abstracted: how the harness is invoked — its sessions, flags, and init
  scripts — lives in these conventions or in a script the skill ships, and recipes only call it.
  Feature-specific detail stays in the recipe even when it repeats.
- On the frontend dev server, a webpack "Uncaught runtime errors" overlay can cover the page and
  make clicks fail with "a click ... would land in a frame". Remove it with
  `$browser eval "document.getElementById('webpack-dev-server-client-overlay')?.remove(); 'ok'"`
  and retry the action. Record the error the overlay showed in your notes.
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
   sub-feature that starts with its id in backticks, `` - `sub-feature-id`: ``, and pairs a user
   action with an exact command, written through the harness these conventions name rather than
   raw tool invocations, and the observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

Keep implementation details out of the map. Name only user paths, stable handles, required
state, commands, and observable proof.

## Changing the map

Only two skills change this directory: `create-verification` seeds the map once, and
[maintain-verification](../../maintain-verification/SKILL.md) runs periodically to keep it correct
and add the features it lacks. Don't edit the map by hand or as part of another change. When an
entry is wrong or missing, say so in your verification report's learnings.

Whoever changes the map — whether the maintenance pass or a maintainer in a dedicated PR — also
keeps these conventions and the skill's harness scripts in step with the app and its tools, so a
tool change is a one-file fix rather than a rewrite of every recipe.

One exception: a change that moves or deletes a mapped path updates that entry's `paths` in the
same PR, because `validate` fails until it does.

Each change proves every new or changed check live on master, sets `last_proven` to that commit,
and passes `uv run .claude/skills/feature-verify/scripts/feature_map.py validate`. `last_proven`
vouches for every check in the file, so an entry leaves out any sub-feature that couldn't be
proven.

An incident check tags its sub-feature with the issue,
`` - `sub-feature-id` (incident: https://github.com/mlflow/mlflow/issues/<number>) description ``,
and has a driving bullet that walks the path that failed. Incident checks are re-proven on every
maintenance pass and are never removed without a maintainer's approval.

## Features

- [Experiment rename](./experiment-rename.md): renaming an experiment in the Settings tab or through `experiments/update`.
- [Run tags](./run-tags.md): setting and deleting run tags in the Overview tab's Tags box, and through `runs/set-tag` and `runs/delete-tag`.
- [Trace explorer](./trace-explorer.md): searching an experiment's Traces tab, opening the trace drawer, Find in trace, and `GET /api/3.0/mlflow/traces/<trace_id>`.
- [Experiment issues](./experiment-issues.md): the Issues tab's list, resolve and reopen actions, pull request links, and `issues/search`.
- [Judges](./judges.md): the Judges tab's judge cards, judge tags, and bulk delete, with `scorers/list` and `scorers/update-tags`.
- [Evaluation runs](./evaluation-runs.md): the Evaluation runs tab, an evaluation run's details page, and searching its traces.
