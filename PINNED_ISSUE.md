# Community pull requests now require an assigned feature request

We have changed how we accept pull requests from the community. This issue explains what changed, why, and how to contribute.

## What changed

A pull request from a community contributor is now closed automatically unless its description mentions an open issue in this repository that:

- is assigned to the pull request author, and
- has both the `ready` and `enhancement` labels.

A plain mention such as `Closes #123` or `Relates to #123` is enough. This applies to pull requests opened or reopened from now on. Pull requests from MLflow maintainers and collaborators are not affected.

|                 | Who can file an issue | Who implements the change           |
| --------------- | --------------------- | ----------------------------------- |
| Bug report      | Anyone                | MLflow team                         |
| Feature request | Anyone                | Assigned contributor or MLflow team |

## Why community pull requests focus on features

Most of the work in fixing a bug happens before any code is written: reproducing the issue, finding the root cause, and choosing a fix that fits the rest of the codebase. Once that is done, the change itself is usually small. Having maintainers and our triage agent handle bug fixes from start to finish lets us ship fixes faster and keep them consistent. Your bug reports, reproduction steps, and root-cause analyses are what make that possible, and they are some of the most valuable contributions you can make.

Features are different. They are best shaped by the people who need them, so we welcome pull requests for feature requests that have been triaged and assigned.

## How to contribute

### You found a bug

1. File a [bug report](https://github.com/mlflow/mlflow/issues/new/choose) with steps to reproduce, and your root-cause analysis if you have one.
2. An automated triage agent responds with its findings. For simple, reproducible bugs, it also files a pull request with the fix.
3. Other bugs are investigated by a maintainer, who may ask for more details.
4. A maintainer reviews and merges the fix, which closes the issue.

### You want a feature

1. File a [feature request](https://github.com/mlflow/mlflow/issues/new/choose), or pick an [unclaimed one](https://github.com/mlflow/mlflow/issues?q=is%3Aissue%20state%3Aopen%20label%3Aready%20label%3Aenhancement%20no%3Aassignee).
2. A maintainer labels the request `ready` if it is reasonable. Significant changes are labeled `needs design` first.
3. Comment on the issue to request assignment.
4. Once the issue has both the `ready` and `enhancement` labels and is assigned to you, open a pull request from your fork and mention the issue in the description.

## If your pull request was closed

The comment on the pull request gives the reason. Once a qualifying issue is assigned to you, mention it in the pull request description and ask a maintainer to reopen it.

See the [contribution process](https://github.com/mlflow/mlflow/blob/master/CONTRIBUTING.md#contribution-process) for details.
