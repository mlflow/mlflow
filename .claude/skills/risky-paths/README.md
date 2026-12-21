# risky-paths

`SKILL.md` holds the checks. The `risky-paths` job in `.github/workflows/review.yml` runs them
beside the review and writes the result to an MLflow trace. It posts nothing.

## Evaluation

`scripts/evaluate.py` scores the skill on a labelled set of merged pull requests. The labelled
set is an MLflow evaluation dataset; nothing about it lives in this repository.

```bash
uv run --no-project --with 'mlflow[databricks]' --with pyyaml \
  python .claude/skills/risky-paths/scripts/evaluate.py \
  --dataset <catalog.schema.table> --experiment-id <id> --model <model>
```

It logs one MLflow run with a trace per pull request and these metrics:

| Metric                | Definition                                                                                                   |
| --------------------- | ------------------------------------------------------------------------------------------------------------ |
| `recall`              | Expected pull requests with a reported finding that matches an expected one, over all expected pull requests |
| `precision`           | True positives / (true positives + flagged clean pull requests)                                              |
| `f1`                  | Harmonic mean of `precision` and `recall`                                                                    |
| `high_impact_recall`  | `recall` over the expected pull requests with high or critical impact                                        |
| `recall_any_flag`     | Expected pull requests that were flagged for any reason, over all expected pull requests                     |
| `flagged_wrong_issue` | Expected pull requests that were flagged, but for a different issue                                          |
| `false_positives`     | Clean pull requests that were flagged                                                                        |
| `failed_runs`         | Pull requests whose check or judge did not finish. Each one counts as a miss                                 |
| `cost_usd`            | Total model spend, including failed runs and judge calls                                                     |

An expected pull request flagged for a different issue is not counted as a false positive,
because the finding may be a real issue that nobody reported. It is reported separately as
`flagged_wrong_issue`, and it lowers `recall`.
