# Explicit skill links

With a SQL-backed MLflow tracking server, ingested `mlflow.skill.*` attributes
produce durable skill links. The declared skill does not need to exist in the
registry. These examples use the existing tracing APIs.

## MLflow SDK

Set `MLFLOW_TRACKING_URI` to your tracking server and select an experiment:

```python
import mlflow

mlflow.set_experiment("skill-link-example")

with mlflow.start_span("review") as span:
    span.link_skill(name="code-review", version=3, workspace="shared")

mlflow.flush_trace_async_logging()
```

This records an activation of `shared/code-review/3` with an empty organization.
The SDK emits the attributes; the server materializes the link after storing the
trace.

## Plain OpenTelemetry

On a span exported to the tracking server's `/v1/traces` endpoint, set native
OpenTelemetry attributes:

```python
span.set_attribute("mlflow.skill.workspace", "shared")
span.set_attribute("mlflow.skill.organization", "acme")
span.set_attribute("mlflow.skill.name", "code-review")
span.set_attribute("mlflow.skill.version", 3)
span.set_attribute("mlflow.skill.role", "usage")
```

Configure the exporter with `X-MLflow-Experiment-Id` for an existing experiment.
For a server with workspaces enabled, also send `X-MLFLOW-WORKSPACE` for the
experiment's workspace. This request workspace owns the trace and its links;
`mlflow.skill.workspace` identifies the referenced skill's workspace.

For example, save the following OTLP JSON as `skill-span.json`:

```json
{
  "resourceSpans": [
    {
      "scopeSpans": [
        {
          "spans": [
            {
              "traceId": "0123456789abcdef0123456789abcdef",
              "spanId": "0123456789abcdef",
              "name": "review",
              "startTimeUnixNano": "1806537600000000000",
              "endTimeUnixNano": "1806537601000000000",
              "attributes": [
                { "key": "mlflow.skill.workspace", "value": { "stringValue": "shared" } },
                { "key": "mlflow.skill.name", "value": { "stringValue": "code-review" } },
                { "key": "mlflow.skill.version", "value": { "intValue": "3" } }
              ]
            }
          ]
        }
      ]
    }
  ]
}
```

```bash
curl "$MLFLOW_TRACKING_URI/v1/traces" \
  -H 'Content-Type: application/json' \
  -H "X-MLflow-Experiment-Id: $MLFLOW_EXPERIMENT_ID" \
  --data-binary @skill-span.json
```

Add your server's authentication and workspace headers when applicable. If the skill version
arrives as a `stringValue`, MLflow attempts to parse it as an integer.
If parsing fails, MLflow logs a warning, skips the skill link, and keeps the span.
For example, `"3"` and `"+3"` resolve to version 3, and `"3_0"` resolves to version 30.

Workspace, name, and an integer version from 1 through 2147483647 are required.
Names and organizations follow the same syntax rules as `span.link_skill()`, even
for unregistered skills. Names allow up to 64 lowercase ASCII letters and digits,
with single hyphens between alphanumeric groups. Organizations additionally allow
single periods between groups, also up to 64 characters. These checks do not query
the registry.

Organization defaults to `""`, and role defaults to `activation`; `usage` is also
accepted. String coordinates cannot contain NUL characters. Invalid or incomplete
declarations warn and skip the link while the trace and valid links in the same
batch are retained. If storing the links fails, the spans are still stored, and
sending the same spans again retries the links.

Sending the same spans again does not duplicate links: a trace keeps one link per
span and skill version (workspace, organization, name, and version). If a span
reports the same skill version as both `usage` and `activation`, `activation` wins.
Reading or searching a trace returns its skill versions in the `mlflow.linkedSkills`
tag, with their count in `mlflow.linkedSkillsTotal`.
