# Reading linked skills from a trace

`mlflow.get_trace(trace_id).info.linked_skills` returns the skill versions
observed on a trace. Each trace returned by
`mlflow.search_traces(locations=[experiment_id], return_type="list")` exposes
the same field, including when `include_spans=False`.

| REST request                            | Location in the JSON response    |
| --------------------------------------- | -------------------------------- |
| `GET /api/3.0/mlflow/traces/{trace_id}` | `trace.trace_info.linked_skills` |
| `POST /api/3.0/mlflow/traces/search`    | `traces[i].linked_skills`        |

This trace activated version 3 of `code-review`, used it on a second span, and
activated another skill on that same span. Each distinct combination of
workspace, organization, name, and version appears once.

```json
{
  "linked_skills": [
    {
      "workspace": "ai-catalog",
      "organization": "platform",
      "name": "code-review",
      "version": 3,
      "observations": [
        { "span_id": "0000000000000001", "role": "activation" },
        { "span_id": "0000000000000002", "role": "usage" }
      ]
    },
    {
      "workspace": "team-tools",
      "organization": "",
      "name": "format",
      "version": 1,
      "observations": [{ "span_id": "0000000000000002", "role": "activation" }]
    }
  ]
}
```

For a trace with no observations, the SDK returns an empty list and the REST
response omits `linked_skills`. A UI can use `traceInfo.linked_skills ?? []`
for both older and current responses.

Anyone who can read this trace can see the coordinates it recorded, even if
the `format` skill has since moved out of `team-tools` or been deleted. To open its registry
entry, use the registry's own permission-checked lookup. If it is inaccessible
or missing, the recorded coordinates still identify what the trace observed.
