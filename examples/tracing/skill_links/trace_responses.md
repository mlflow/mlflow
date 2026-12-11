# Reading linked skills from a trace

The trace view can show the distinct skill versions observed across the trace.
The selected span can show which skill it activated or used.

## Trace summary

`mlflow.get_trace(trace_id)` and `mlflow.search_traces(return_type="list")`
return the same summary in `trace.info.tags`. Search also returns it with
`include_spans=False`. In REST responses the tags are in `trace.trace_info.tags`
for a get and `traces[i].tags` for a search.

```python
import json

import mlflow

trace = mlflow.get_trace(trace_id)
tags = trace.info.tags
skills = json.loads(tags.get("mlflow.linkedSkills", "[]"))
total = int(tags.get("mlflow.linkedSkillsTotal", "0"))
if len(skills) < total:
    print(f"Showing {len(skills)} of {total} skill versions")
```

Each tag value is a string. For a trace that activated and later used the same
skill, the two values in the REST response look like this:

```json
{
  "mlflow.linkedSkills": "[{\"workspace\":\"ai-catalog\",\"organization\":\"platform\",\"name\":\"code-review\",\"version\":3}]",
  "mlflow.linkedSkillsTotal": "1"
}
```

The summary is sorted by workspace, organization, name, and numeric version.
It includes up to 20 versions and fits within 3,800 characters of JSON,
including the brackets and separators. Both tags are omitted for traces
without recorded links. The total counts every distinct version in
`span_skill_links` even when the summary is truncated. All observations remain
in that table for skill search. These response tags are computed on read.
To search by skill, use `skill = 'code-review/3'` or `skill = 'shared:code-review/3'`
for another workspace. Generic tag filters query only stored tags.

## Selected span

A span with an explicit skill link carries its identity and role in its
existing attributes. For example, when a user selects a span in the trace view:

```python
span = next(span for span in trace.data.spans if span.span_id == selected_span_id)
attributes = span.attributes
if "mlflow.skill.name" in attributes:
    name = attributes["mlflow.skill.name"]
    version = attributes["mlflow.skill.version"]
    role = attributes.get("mlflow.skill.role", "activation")
```

A span without skill attributes has no explicit skill to display. Readers can
see identities recorded on traces they can access. Opening the skill version
uses the registry's own permissions.
