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
- Design-system select and combobox options can fail `$browser click @<ref>` with "is covered by",
  because the option's own wrapper sits over the target. When that happens, click the `option`
  row instead of a checkbox inside it, or open the combobox and pick with `$browser press ArrowDown`
  and `$browser press Enter`.
- Run browser actions through `$browser`, the feature-verify skill's [scripts/browser.sh](../scripts/browser.sh). It
  supplies the verify session, human input mode, and the init script, so a recipe names only the
  action.
- Generalized tool use is abstracted: how the harness is invoked — its sessions, flags, and init
  scripts — lives in these conventions or in a script the skill ships, and recipes only call it.
  Feature-specific detail stays in the recipe even when it repeats.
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

- [AI Gateway administration](./ai-gateway.md): endpoints, masked API keys, and budget policies on the Gateway pages and through REST.
- [Evaluation datasets](./evaluation-datasets.md): dataset tags through the SDK and REST, the record side panel's YAML view, and adding records from traces.
- [Evaluation runs](./evaluation-runs.md): `mlflow.genai.evaluate` runs, their quality criteria, and `mlflow runs list --filter-string`.
- [Experiment issues](./issues.md): listing, searching, resolving, and reopening issues on the Issues page and through REST.
- [Experiment rename](./experiment-rename.md): renaming an experiment in the Settings tab or through `experiments/update`.
- [Experiment tags](./experiment-tags.md): the "Manage experiment tags" button, the Settings page's tag editor, and `set-experiment-tag` / `delete-experiment-tag`.
- [Registered judge tags](./judge-tags.md): judge tag pills, editing and filtering on the Judges page, `scorers/update-tags`, older judge versions, and bulk delete.
- [Review queues](./review-queues.md): queue items, per-item assignees, and focused review on the Review page.
- [Run tags](./run-tags.md): setting and deleting run tags in the Overview tab's Tags box, and through `runs/set-tag` and `runs/delete-tag`.
- [Trace search](./trace-search.md): the Traces tab list with its `IN` and regex filters, and `mlflow traces search` JSON Lines output and paging.
