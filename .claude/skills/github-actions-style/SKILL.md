---
name: github-actions-style
description: GitHub Actions workflow and composite action conventions for MLflow. Use when writing, modifying, or reviewing workflows in .github/workflows/ or actions in .github/actions/ in this repository.
disable-model-invocation: false
---

# GitHub Actions Workflow Guidelines

## Scope

Check [`.github/policy.rego`](../../../.github/policy.rego) before adding or
removing guidance. Omit a rule only if Conftest fully enforces it. Keep guidance
and examples for cases Conftest misses.

## Name Steps When It Clarifies Their Purpose

The Actions UI shows only the first line of an unnamed `run:` step. Add a short,
action-oriented `name:` if that line misses part of the step's purpose, even
when the first command is clear.

```yaml
# Bad: the GitHub Actions UI shows only the condition.
- run: |
    if [ "$RUN_TESTS" = true ]; then
      npm test
    fi

# Good: the name explains the step.
- name: Run tests
  run: |
    if [ "$RUN_TESTS" = true ]; then
      npm test
    fi
```

Skip names that repeat a clear command (e.g., `Install dependencies` for
`npm ci`), action path (e.g., `./.github/actions/setup-python`), or job name.

## Prefer Scripts for Simple Tasks

For simple tasks, use a short `run:` step or repository script with tools
already available in the job, such as `gh`, `curl`, or Python. This reduces
supply chain risk and saves the cost of auditing, pinning, updating, and
downloading another action.

```yaml
# Bad: adds a dependency just to label a PR
- uses: example/label-pr@...
  with:
    label: needs-review

# Good
- env:
    GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
    PR_NUMBER: ${{ github.event.pull_request.number }}
    REPO: ${{ github.repository }}
  run: gh pr edit "$PR_NUMBER" --repo "$REPO" --add-label needs-review
```

Use a third-party action when it provides substantial functionality that would
be costly or error-prone to reproduce.

## Use `ubuntu-slim` for Lightweight Tasks

Prefer `ubuntu-slim` for lightweight jobs like labeling, commenting, and
notifications. Use `ubuntu-24.04` for jobs like polling that may exceed
`ubuntu-slim`'s 15-minute limit.

```yaml
# Bad
runs-on: ubuntu-24.04

# Good
runs-on: ubuntu-slim
```

## Read Event Data from the `github` Context

Read event data from the `github` context. Fetching it again with `gh` or
`actions/github-script` consumes API quota and adds a network failure point.

```yaml
# Bad
- env:
    GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
    PR_NUMBER: ${{ github.event.pull_request.number }}
  run: |
    HEAD_SHA=$(gh pr view "$PR_NUMBER" --json headRefOid -q .headRefOid)

# Good
- env:
    HEAD_SHA: ${{ github.event.pull_request.head.sha }}
  run: echo "$HEAD_SHA"
```

Fetch only missing data, such as check runs, review threads, or changed files
on `issue_comment`.

## Link to Specific Run Attempts

In logs and issue or PR comments, link to the specific run attempt. Reruns
reuse the run ID, so links without `/attempts/<number>` can lead to different
logs.

```yaml
env:
  RUN_URL: ${{ github.server_url }}/${{ github.repository }}/actions/runs/${{ github.run_id }}/attempts/${{ github.run_attempt }}
```

When linking to another run, use that run's `html_url` and `run_attempt`.
Append `/attempts/<number>` before any query string or fragment.

## Check Annotations for Job Timeouts

When a job exceeds `timeout-minutes`, GitHub Actions can set the job's
`conclusion` to `cancelled`. Checking only for `timed_out` can miss these cases.
To distinguish a timeout from other cancellations, look for
`exceeded the maximum execution time` in the job's check run annotations.
When using `GITHUB_TOKEN`, add `checks: read` to the job's `permissions` block.

```bash
gh api --paginate "repos/$GITHUB_REPOSITORY/check-runs/$job_id/annotations" \
  --jq '.[].message'
```

## Budget for Shared `GITHUB_TOKEN` Rate Limits

On GitHub Enterprise Cloud, all workflows in `mlflow/mlflow` share these
hourly `GITHUB_TOKEN` limits (check with `gh api rate_limit`).

| API                                                                                                                                           | Limit per hour  |
| --------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| [REST](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api#primary-rate-limit-for-github_token-in-github-actions) | 15,000 requests |
| [GraphQL](https://docs.github.com/en/graphql/overview/rate-limits-and-query-limits-for-the-graphql-api#primary-rate-limit)                    | 10,000 points   |

Before adding scheduled API calls or loops, estimate hourly usage and keep it
to a small fraction of the shared budget.

## Prefer Job-Level `if` Over Shell Guards

If workflow contexts tell you whether a job has work, use a job-level `if` so
GitHub can skip the job before provisioning a runner.

```yaml
# Bad: every opened issue provisions a runner before checking its title
jobs:
  label:
    runs-on: ubuntu-slim
    steps:
      - env:
          ISSUE_TITLE: ${{ github.event.issue.title }}
        run: |
          if echo "$ISSUE_TITLE" | grep -qi "bug report"; then
            gh issue edit ... --add-label bug
          fi

# Good: unrelated issues skip the job before a runner is provisioned
jobs:
  label:
    if: contains(github.event.issue.title, 'bug report')
    runs-on: ubuntu-slim
    steps:
      - run: gh issue edit ... --add-label bug
```

Keep guards in `run` when they need runner data or command results unavailable
to workflow expressions.

## Prefer `gh` Over `actions/github-script`

Use `gh` for simple operations like commenting, labeling, or cancelling runs.
It avoids checkout and JavaScript boilerplate.

```yaml
# Bad
- uses: actions/checkout@...
- uses: actions/github-script@...
  with:
    script: |
      const script = require(".github/workflows/my-script.js");
      await script({ context, github });

# Good
- env:
    GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
  run: |
    gh pr comment ...
```

## Benchmark GraphQL Queries to Avoid Timeouts

GitHub [times out GraphQL requests after 10 seconds](https://docs.github.com/en/graphql/overview/rate-limits-and-query-limits-for-the-graphql-api#timeouts),
returns `502` or `504`, and deducts extra points for the next hour. Nested
connections multiply the work, so a query can slow down sharply on large PRs.

Before adding a query, time it on realistic inputs, including large PRs with
many review threads.

```bash
time gh api graphql -F owner=mlflow -F repo=mlflow -F number=12345 -f query='...' > /dev/null
```

If timings approach or exceed the limit, lower `first`/`last` and paginate,
reduce nesting, request fewer fields, or split the query.

## Default to `GITHUB_TOKEN`

Default to `${{ secrets.GITHUB_TOKEN }}` when job permissions suffice in the
current repository. Use `actions/create-github-app-token` for cross-repository
access, separately scoped credentials, or events that must trigger another
workflow. Events from `GITHUB_TOKEN` [generally do not trigger workflows](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow).

```yaml
# Bad: this comment does not need to trigger another workflow
- uses: actions/create-github-app-token@...
  id: app-token
  with:
    # ...
- env:
    GH_TOKEN: ${{ steps.app-token.outputs.token }}
  run: gh issue comment ...

# Good
- env:
    GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
  run: gh issue comment ...
```

## Prefer the Shared Setup Actions

Use the composite actions in `.github/actions/` to share environment defaults
and keep each upstream version pin in one place.

| Toolchain       | Action                           |
| --------------- | -------------------------------- |
| Python and `uv` | `./.github/actions/setup-python` |
| Node            | `./.github/actions/setup-node`   |
| Java            | `./.github/actions/setup-java`   |

```yaml
# Bad: a second copy of the pin to keep in sync, and no uv or env defaults
- uses: actions/setup-python@...

# Good
- uses: ./.github/actions/setup-python
```

Local action paths resolve from `$GITHUB_WORKSPACE`. Include any checkout
subdirectory (e.g., `./mlflow/.github/actions/setup-python`). Never run a local
action from a PR head checkout. Author-controlled code could access job secrets.

## Use `sparse-checkout` for Partial Checkouts

Use `sparse-checkout` when a job needs only a few files or directories.
A full checkout averages about 10 seconds in this repository.

```yaml
# Bad: clones the entire repo just to run one script
- uses: actions/checkout@...
- run: bash .github/scripts/my-script.sh

# Good: only fetches what the job actually reads
- uses: actions/checkout@...
  with:
    sparse-checkout: |
      .github/scripts/my-script.sh
    sparse-checkout-cone-mode: false
- run: bash .github/scripts/my-script.sh
```

Keep the default cone mode for directories.

```yaml
- uses: actions/checkout@...
  with:
    sparse-checkout: |
      .github/scripts
      dev
```

Set `sparse-checkout-cone-mode: false` only for individual files or non-prefix
glob patterns.

## Skip Redundant `pipefail` in `shell: bash` Steps

GitHub Actions [runs `shell: bash` steps](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#defaultsrunshell)
with `bash --noprofile --norc -eo pipefail {0}`, including steps that inherit
`defaults.run.shell: bash`. Don't request redundant `set -o pipefail` commands.

## Mask Generated Secrets Immediately

GitHub automatically masks `secrets.*`. For runtime secrets (e.g., exchanged
OAuth tokens, random passphrases, or decoded secrets), emit
[`::add-mask::`](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-commands#masking-a-value-in-a-log)
immediately, before passing the value to `$GITHUB_OUTPUT` or any other command.

```yaml
# Bad: nothing stops a later command from printing the token
- run: |
    TOKEN=$(curl -sS ... | jq -r .access_token)
    echo "token=$TOKEN" >> "$GITHUB_OUTPUT"

# Good
- run: |
    TOKEN=$(curl -sS ... | jq -r .access_token)
    echo "::add-mask::$TOKEN"
    echo "token=$TOKEN" >> "$GITHUB_OUTPUT"
```

Avoid `set -x` in steps that generate secrets. It logs the assignment before
masking takes effect.

Masks apply only within a job. Runners redact masked job outputs, so mint and
mask the secret again in each job that needs it.

## Never Write Secrets to `$GITHUB_ENV`

Every later step and child process inherits values in `$GITHUB_ENV`, including
third-party actions, `npm install` scripts, and tests. Pass generated secrets
through `$GITHUB_OUTPUT` to the consuming step's `env:` block.

```yaml
# Bad: the test step inherits a token it never asked for
- id: auth
  run: |
    TOKEN=$(curl -sS ... | jq -r .access_token)
    echo "::add-mask::$TOKEN"
    echo "TOKEN=$TOKEN" >> "$GITHUB_ENV"
- run: uv run dev/deploy.py # needs $TOKEN
- run: uv run pytest tests/ # doesn't, but gets it anyway

# Good: the token reaches only the step that consumes it
- id: auth
  run: |
    TOKEN=$(curl -sS ... | jq -r .access_token)
    echo "::add-mask::$TOKEN"
    echo "token=$TOKEN" >> "$GITHUB_OUTPUT"
- env:
    TOKEN: ${{ steps.auth.outputs.token }}
  run: uv run dev/deploy.py
- run: uv run pytest tests/ # no $TOKEN in its environment
```

Scope `secrets.*` values to the consuming step's `env:` block too.

## Run Independent Steps in Parallel

Group independent steps under
[`parallel`](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#jobsjob_idstepsparallel)
to reduce job time. The job waits for the whole group to finish. For example,
install JavaScript and Python dependencies concurrently.

```yaml
- parallel:
    - run: |
        npm ci
    - run: |
        uv sync
```

Run shared prerequisites first. Keep steps sequential if they depend on each
other's outputs or side effects, or write to the same files or package-manager
state.
