# Bug triage output

## Initial triage

Pick exactly one `verdict` from the selected schema's descriptions and set it to that
exact value. Write `comment` using its report template. Keep the verdict unprefixed
in the comment; the workflow adds `triage: ` to the issue label.
When proposing a PR, still describe the suggested fix in full in the issue comment.

## Maintainer follow-up

Write a concise, free-form `comment` addressing the request without repeating the
original report. Do not include a `verdict`.

## Visual aids

Include an [explanatory diagram](../viz-aid.md) in the issue comment when you reproduce
the bug on the current checkout or confirm that it reproduces only on the reported
version. Create it after verifying the reproduction and any proposed fix.

Skip the diagram if screenshots or recordings already show the symptom. If the initial
triage comment already includes a diagram, you can omit it from the follow-up reply.
The [PR requirements](../output.md#optional-pull-request) still apply.

## Pull request eligibility

Only propose a PR when the bug reproduces at the current checkout and the fix is
verified against the reproduction and relevant tests. Include `pull_request` only
with a verified `fix.patch` that meets the [shared output requirements](../output.md)
and the selected action's eligibility rules.

When several fixes would work, implement the one you recommend, and name the alternatives
and open trade-offs in the PR body. Without a single recommendation that you can implement
in full and verify, describe the options instead.
