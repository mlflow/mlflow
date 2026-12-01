# Paired PR reviews

`/review` keeps the existing Claude Code review skill, including real server and
browser checks described in `references/servers.md` and `references/browser.md`.
Claude defaults to Sonnet 5.5/high. An independent Codex Sol/high session reviews
an isolated PR-head archive in parallel using read-only code inspection.

Both sessions receive separate copies of the frozen 2025 memory. The bundle and
Codex model catalog remain pinned in the separate internal memory change:
https://github.com/mlflow/internal/pull/198

`run_review.py` starts the sessions and combines their standard GitHub review
payloads. Exact duplicate comments are combined; there is no ten-comment cap.
There is one publishing path. It refreshes dismissals and resolved threads and
applies the existing rate limits, size/opt-out/human-review approval gates, cache
handling, and XL team-review handoff.

Claude uses the action's existing native OpenTelemetry export, configured by
`VERIFY_MLFLOW_TRACE_LOCATION`. Codex model/tool spans are imported from its saved
rollout through the MLflow SDK, using the existing `NAILAOPUS_MLFLOW_*` and
`NAILAOPUS_DATABRICKS_*` settings. Configure both to the intended UC experiment.
CLI streams, individual payloads, and cost metadata remain workflow artifacts.
Large model inputs are shortened in Codex spans; the saved rollout retains the
recorded content, which is not an exact copy of API requests. Costs are list-price
estimates, not Databricks billing. Missing accounting is reported as incomplete.

This preserves the existing runtime-verification behavior. It is a different review
configuration from the static benchmark; the benchmark scores do not establish
its detection quality or cost.
