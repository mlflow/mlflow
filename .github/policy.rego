# regal ignore:directory-package-mismatch,file-length
package mlflow

import rego.v1

default_pull_request_types := {"opened", "synchronize", "reopened"}

deny_redundant_default_pull_request_types contains msg if {
	some event_name in {"pull_request", "pull_request_target"}
	types := input["true"][event_name].types
	provided_types := {activity_type | some activity_type in types}
	provided_types == default_pull_request_types
	msg := concat("", [
		$"The '{event_name}' trigger lists GitHub's default activity types. ",
		"Remove 'types' to use the defaults implicitly.",
	])
}

deny_redundant_job_permissions contains msg if {
	some job_id, job in input.jobs
	job.permissions == {}
	msg := concat("", [
		$"Job '{job_id}' sets redundant 'permissions: \{}'. ",
		"Omit it to inherit the workflow's empty default permissions.",
	])
}

deny_top_level_permissions contains msg if {
	# Workflow files only (composite actions have 'runs')
	input.jobs
	not input.permissions
	msg := concat("", [
		"Workflow must set top-level 'permissions: {}' to deny all by default. ",
		"Grant least-privilege permissions per job.",
	])
}

deny_top_level_permissions contains msg if {
	input.jobs
	input.permissions != {}
	msg := "Top-level 'permissions' must be empty ({}). Grant least-privilege permissions per job instead."
}

deny_top_level_cache_mode contains msg if {
	# Workflow files only (composite actions have 'runs')
	input.jobs
	not input["cache-mode"]
	msg := concat("", [
		"Workflow must set top-level 'cache-mode: none' to deny cache access by default. ",
		"Grant 'cache-mode: read' (or 'write' for jobs that must populate a cache) per job.",
	])
}

deny_top_level_cache_mode contains msg if {
	input.jobs
	input["cache-mode"] != "none"
	msg := sprintf(
		"Top-level 'cache-mode' must be 'none', not '%s'. Grant cache access per job instead.",
		[input["cache-mode"]],
	)
}

deny_redundant_job_cache_mode contains msg if {
	some job_id, job in input.jobs
	job["cache-mode"] == "none"
	msg := concat("", [
		$"Job '{job_id}' sets redundant 'cache-mode: none'. ",
		"Omit it to inherit the workflow's default-deny cache access.",
	])
}

deny_workflow_without_concurrency contains msg if {
	# Workflow files only (composite actions have 'runs')
	input.jobs
	not input.concurrency
	msg := concat("", [
		"Workflow must declare 'concurrency' explicitly. Without it a new event never ",
		"supersedes runs already in flight, so stale runs keep consuming runners and ",
		"repo-mutating workflows can race. To opt out of concurrency grouping and allow each ",
		"run to proceed independently:\n",
		"concurrency:\n",
		"  group: ${{ github.run_id }}\n",
		"  cancel-in-progress: false",
	])
}

deny_workflow_without_name contains msg if {
	# Workflow files only (composite actions have 'runs')
	input.jobs
	not workflow_has_name
	msg := concat("", [
		"Workflow must set a non-empty top-level 'name'. ",
		"Without it GitHub displays the workflow file path instead.",
	])
}

workflow_has_name if {
	is_string(input.name)
	trim_space(input.name) != ""
}

deny_job_permissions_shorthand contains msg if {
	some job_id, job in input.jobs
	job.permissions in {"read-all", "write-all"}
	msg := sprintf(
		"Job '%s' uses 'permissions: %s'. List the scopes it actually needs instead.",
		[job_id, job.permissions],
	)
}

deny_unsafe_checkout contains msg if {
	# The "on" key gets transformed by conftest into "true" due to some legacy
	# YAML standards, see https://stackoverflow.com/q/42283732/2148786 - so
	# "on.push" becomes "true.push" which is why below statements use "true"
	# instead of "on".
	input["true"].pull_request_target
	not safe_pull_request_target_workflow
	msg := concat("", [
		"Explicit checkout in a pull_request_target workflow is unsafe. ",
		"See https://securitylab.github.com/resources/github-actions-preventing-pwn-requests for more information.",
	])
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/checkout@")
	step["with"].ref
}

# Workflows that are safe to use pull_request_target with explicit checkout
# because they restrict execution to trusted authors via author_association.
safe_pull_request_target_workflow if {
	input.name == "UI Preview"
}

deny_create_app_token_without_permissions contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/create-github-app-token@")
	not step_has_app_token_permissions(step)
	msg := sprintf(
		concat("", [
			"actions/create-github-app-token at %s must explicitly request permissions ",
			"via 'permission-<name>: <level>' inputs (e.g., permission-contents: write) for ",
			"least-privilege access. See ",
			"https://github.com/actions/create-github-app-token#create-a-token-with-specific-permissions",
		]),
		[entry.location],
	)
}

deny_create_app_token_without_repository_scope contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/create-github-app-token@")
	some key in {"owner", "repositories"}
	inputs := object.get(step, "with", {})
	value := object.get(inputs, key, "")
	trim(value, " \t\n") == ""
	msg := sprintf(
		concat("", [
			"actions/create-github-app-token at %s must set a non-empty 'with.%s' ",
			"to explicitly scope the token to its intended repositories.",
		]),
		[entry.location, key],
	)
}

deny_create_app_token_with_app_id contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/create-github-app-token@")
	step["with"]["app-id"]
	msg := sprintf(
		"actions/create-github-app-token at %s uses deprecated 'app-id'. Use 'client-id' instead.",
		[entry.location],
	)
}

step_has_app_token_permissions(step) if {
	some key, _ in step["with"]
	startswith(key, "permission-")
}

deny_unnecessary_github_token contains msg if {
	msg := "Unnecessary use of github-token for actions/github-script."
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/github-script@")
	regex.match(`\$\{\{\s*(secrets\.GITHUB_TOKEN|github\.token)\s*\}\}`, step["with"]["github-token"])
}

deny_github_token_env_var contains msg if {
	msg := "Use GH_TOKEN instead of GITHUB_TOKEN for environment variable names."
	some entry in step_entries(input)
	step := entry.step
	step.env.GITHUB_TOKEN
}

deny_github_token_env_var contains msg if {
	msg := "Use GH_TOKEN instead of GITHUB_TOKEN for environment variable names."
	some job in input.jobs
	job.env.GITHUB_TOKEN
}

deny_github_token_shorthand contains msg if {
	some entry in step_entries(input)
	step := entry.step
	some key, value in step["with"]
	contains_github_token(value)
	msg := $"Use secrets.GITHUB_TOKEN instead of github.token for consistency (found in step with.{key})."
}

deny_github_token_shorthand contains msg if {
	some entry in step_entries(input)
	step := entry.step
	some key, value in step.env
	contains_github_token(value)
	msg := $"Use secrets.GITHUB_TOKEN instead of github.token for consistency (found in step env.{key})."
}

deny_github_token_shorthand contains msg if {
	some job in input.jobs
	some key, value in job.env
	contains_github_token(value)
	msg := $"Use secrets.GITHUB_TOKEN instead of github.token for consistency (found in job env.{key})."
}

deny_github_token_shorthand contains msg if {
	some key, value in input.env
	contains_github_token(value)
	msg := $"Use secrets.GITHUB_TOKEN instead of github.token for consistency (found in top-level env.{key})."
}

deny_jobs_without_timeout contains msg if {
	jobs := jobs_without_timeout(input.jobs)
	count(jobs) > 0
	msg := sprintf(
		"The following jobs are missing timeout-minutes: %s",
		[concat(", ", jobs)],
	)
}

deny_ubuntu_slim_long_timeout contains msg if {
	jobs := ubuntu_slim_jobs_with_long_timeout(input.jobs)
	count(jobs) > 0
	msg := sprintf(
		"The following ubuntu-slim jobs have timeout-minutes > 15: %s. ubuntu-slim has a 15-minute timeout limit.",
		[concat(", ", jobs)],
	)
}

deny_ubuntu_latest contains msg if {
	some job_id, job in input.jobs
	job_uses_ubuntu_latest(job)
	msg := sprintf(
		concat("", [
			"Job '%s' uses 'ubuntu-latest'. Use 'ubuntu-slim' for lightweight jobs or 'ubuntu-24.04' otherwise. ",
			"See https://github.com/mlflow/mlflow/issues/26183 for details.",
		]),
		[job_id],
	)
}

deny_unpinned_actions contains msg if {
	actions := unpinned_actions(input)
	count(actions) > 0
	msg := sprintf(
		concat("", [
			"The following actions are not pinned by full commit SHA: %s. ",
			"Use the full commit SHA instead ",
			"(e.g., actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683).",
		]),
		[concat(", ", actions)],
	)
}

# regal ignore:todo-comment
# TODO: Remove once the fix reaches hosted runners.
deny_parallel_local_actions contains msg if {
	some entry in step_entries(input)
	entry.parallel
	startswith(entry.step.uses, "./")
	msg := sprintf(
		"Run '%s' at %s sequentially (https://github.com/actions/runner/issues/4789).",
		[entry.step.uses, entry.location],
	)
}

deny_self_repo_actions contains msg if {
	actions := self_repo_actions(input)
	count(actions) > 0
	msg := sprintf(
		concat("", [
			"The following actions are referenced with the self-repository '$/' syntax: %s. ",
			"'$/' makes the runner download the whole repository tarball during 'Set up job', ",
			"which costs ~20s per job in this repo. Use the workspace-relative './' syntax ",
			"instead (e.g., ./.github/actions/setup-python), which resolves against the checkout.",
		]),
		[concat(", ", actions)],
	)
}

deny_missing_shell_defaults contains msg if {
	# Only check workflow files (not composite actions)
	# Composite actions have 'runs' instead of 'jobs'
	input.jobs
	not input.defaults.run.shell
	msg := "Workflow must have 'defaults.run.shell: bash' to enable pipefail by default"
}

deny_wrong_shell_defaults contains msg if {
	# Only check workflow files (not composite actions)
	input.jobs
	shell := input.defaults.run.shell
	shell != "bash"
	msg := $"Workflow has 'defaults.run.shell: {shell}' but it must be 'bash' to enable pipefail by default"
}

deny_github_script_without_retries contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/github-script@")
	not step["with"].retries
	msg := sprintf(
		concat("", [
			"actions/github-script at %s must have 'retries' set ",
			"(e.g., retries: 3) for resilience against transient GitHub API failures.",
		]),
		[entry.location],
	)
}

deny_scheduled_workflow_without_repo_check contains msg if {
	input["true"].schedule
	not any_job_has_repo_check(input.jobs)
	msg := "Scheduled workflows must have at least one job with github.repository == 'mlflow/mlflow' in its 'if' condition"
}

deny_schedule_without_timezone contains msg if {
	some entry in input["true"].schedule
	object.get(entry, "timezone", "") != "Asia/Tokyo"
	msg := sprintf(
		concat("", [
			"Schedule '%s' must set 'timezone: \"Asia/Tokyo\"' so every cron in this repo ",
			"reads in the same timezone. Without it GitHub interprets the cron as UTC.",
		]),
		[entry.cron],
	)
}

deny_push_without_branches contains msg if {
	"push" in object.keys(input["true"])
	not is_object(input["true"].push)
	msg := "Push trigger must have a branches filter to avoid running on every branch."
}

deny_push_without_branches contains msg if {
	is_object(input["true"].push)
	not input["true"].push.branches
	msg := "Push trigger must have a branches filter to avoid running on every branch."
}

deny_interpolation_in_run contains msg if {
	some entry in step_entries(input)
	step := entry.step
	regex.match(`\$\{\{`, step.run)
	msg := sprintf(
		concat("", [
			"Direct ${{ }} interpolation in run block at %s. ",
			"Use env: to pass the value and reference it as $VAR in the script.",
		]),
		[entry.location],
	)
}

deny_interpolation_in_github_script contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/github-script@")
	regex.match(`\$\{\{`, step["with"].script)
	msg := sprintf(
		concat("", [
			"Direct ${{ }} interpolation in github-script at %s. ",
			"Use env: to pass the value and reference it as process.env.VAR in the script.",
		]),
		[entry.location],
	)
}

deny_interpolation_in_job_if contains msg if {
	some job_id, job in input.jobs
	is_string(job["if"])
	regex.match(`\$\{\{`, job["if"])
	msg := concat("", [
		$"Unnecessary $\{\{ }} in 'if' of job '{job_id}'. ",
		"Use quotes instead if the expression starts with '!' (e.g., if: \"!expr\").",
	])
}

deny_interpolation_in_step_if contains msg if {
	some entry in step_entries(input)
	step := entry.step
	is_string(step["if"])
	regex.match(`\$\{\{`, step["if"])
	msg := sprintf(
		concat("", [
			"Unnecessary ${{ }} in 'if' at %s. ",
			"Use quotes instead if the expression starts with '!' (e.g., if: \"!expr\").",
		]),
		[entry.location],
	)
}

contains_github_token(value) if {
	is_string(value)
	regex.match(`\$\{\{\s*github\.token\s*\}\}`, value)
}

# Include the position so unnamed steps and parallel children have useful diagnostics.
step_entries(inp) := entries if {
	inp.jobs
	entries := array.concat(
		[{"step": step, "location": sprintf("job '%s', step #%d", [job_id, i + 1])} |
			some job_id, job in inp.jobs
			some i, step in job.steps
		],
		[{
			"step": step,
			"parallel": true,
			"location": sprintf("job '%s', step #%d, parallel step #%d", [job_id, i + 1, j + 1]),
		} |
			some job_id, job in inp.jobs
			some i, group in job.steps
			some j, step in group.parallel
		],
	)
}

step_entries(inp) := entries if {
	not inp.jobs
	entries := [{"step": step, "location": sprintf("composite action step #%d", [i + 1])} |
		some i, step in inp.runs.steps
	]
}

jobs_without_timeout(jobs) := {job_id |
	some job_id, job in jobs

	# Reusable workflow callers cannot set timeout-minutes; check the called jobs instead.
	not job.uses
	not job["timeout-minutes"]
}

ubuntu_slim_jobs_with_long_timeout(jobs) := {job_id |
	some job_id, job in jobs
	job["runs-on"] == "ubuntu-slim"
	job["timeout-minutes"] > 15
}

job_uses_ubuntu_latest(job) if {
	job["runs-on"] == "ubuntu-latest"
}

job_uses_ubuntu_latest(job) if {
	is_array(job["runs-on"])
	some runner in job["runs-on"]
	runner == "ubuntu-latest"
}

is_step_unpinned(step) if {
	# Actions in this repository ('./' or '$/') have no ref to pin. '$/' is
	# reported by deny_self_repo_actions instead, so it is exempt here to keep
	# a single, actionable message per offending step.
	not startswith(step.uses, "./")
	not startswith(step.uses, "$/")
	not regex.match(`^[^@]+@[0-9a-f]{40}$`, step.uses)
}

all_steps(inp) := {entry.step | some entry in step_entries(inp)}

unpinned_actions(inp) := {step.uses |
	some step in all_steps(inp)
	is_step_unpinned(step)
}

self_repo_actions(inp) := {step.uses |
	some step in all_steps(inp)
	startswith(step.uses, "$/")
}

any_job_has_repo_check(jobs) if {
	some job in jobs
	job_has_repo_check(job)
}

job_has_repo_check(job) if {
	regex.match(`github\.repository\s*==\s*'mlflow/mlflow'`, job["if"])
}

deny_secrets_in_top_level_env contains msg if {
	some key, value in input.env
	contains_secret(value)
	msg := $"Secret in top-level env.{key}. Move secrets to step-level env for least-privilege scope."
}

deny_secrets_in_job_level_env contains msg if {
	some job_id, job in input.jobs
	some key, value in job.env
	contains_secret(value)
	msg := $"Secret in job-level env.{key} of job '{job_id}'. Move secrets to step-level env for least-privilege scope."
}

contains_secret(value) if {
	regex.match(`\$\{\{\s*secrets\.`, value)
}

deny_checkout_missing_persist_credentials contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/checkout@")
	not has_explicit_persist_credentials(step)
	msg := sprintf(
		"actions/checkout at %s must set 'persist-credentials' explicitly (false for read-only, true if pushing).",
		[entry.location],
	)
}

has_explicit_persist_credentials(step) if {
	step["with"]["persist-credentials"] == false
}

has_explicit_persist_credentials(step) if {
	step["with"]["persist-credentials"] == true
}

deny_checkout_full_history contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/checkout@")
	step["with"]["fetch-depth"] in {0, "0"}
	msg := sprintf(
		"'fetch-depth: 0' at %s is slow. Use a bounded depth (e.g., fetch-depth: 100).",
		[entry.location],
	)
}

deny_upload_artifact_without_retention contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/upload-artifact@")
	not step["with"]["retention-days"]
	msg := sprintf(
		"actions/upload-artifact at %s must set 'retention-days' explicitly.",
		[entry.location],
	)
}

deny_upload_artifact_without_if_no_files_found contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/upload-artifact@")
	not step["with"]["if-no-files-found"]
	msg := sprintf(
		"actions/upload-artifact at %s must set 'if-no-files-found' explicitly.",
		[entry.location],
	)
}

deny_upload_artifact_without_archive contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/upload-artifact@")
	step["with"].archive in {false, "false", "False", "FALSE"}
	msg := sprintf(
		concat("", [
			"Remove 'archive: false' from actions/upload-artifact at %s. ",
			"'gh run download' requires a ZIP archive. See https://github.com/cli/cli/issues/13012",
		]),
		[entry.location],
	)
}

deny_matrix_without_fail_fast contains msg if {
	some job_id, job in input.jobs
	job.strategy.matrix
	not has_explicit_fail_fast(job.strategy)
	msg := $"strategy.matrix in job '{job_id}' must set 'fail-fast' explicitly (either true or false)."
}

has_explicit_fail_fast(strategy) if {
	strategy["fail-fast"] == false
}

has_explicit_fail_fast(strategy) if {
	strategy["fail-fast"] == true
}

deny_mutable_install contains msg if {
	some entry in step_entries(input)
	step := entry.step
	some line in split(step.run, "\n")
	regex.match(`\bnpm install\b`, line)
	not regex.match(`--package-lock-only\b`, line)
	not regex.match(`^\s*npm install\s+(-g|--global)(\s+[@A-Za-z0-9._/-]+)+\s*$`, line)
	msg := sprintf(
		"'npm install' at %s modifies the lockfile. Use 'npm ci' for reproducible builds.",
		[entry.location],
	)
}

deny_mutable_install contains msg if {
	some entry in step_entries(input)
	step := entry.step
	regex.match(`(?m)^\s*yarn(\s+install)?\s*(?:#.*)?$`, step.run)
	not regex.match(`\byarn install\s+--immutable\b`, step.run)
	msg := sprintf(
		"yarn or yarn install at %s may modify the lockfile. Use 'yarn install --immutable'.",
		[entry.location],
	)
}

deny_sparse_checkout_file_with_cone_mode contains msg if {
	some entry in step_entries(input)
	step := entry.step
	startswith(step.uses, "actions/checkout@")
	sparse := step["with"]["sparse-checkout"]
	some line in split(sparse, "\n")
	trimmed := trim_space(line)
	regex.match(`\.(py|ya?ml|json|toml|md|mdx|sh|txt|cfg|ini|lock|js|ts|tsx|rego)$`, trimmed)
	not sparse_checkout_cone_mode_disabled(step)
	msg := sprintf(
		"actions/checkout at %s lists file '%s' in 'sparse-checkout' without 'sparse-checkout-cone-mode: false'.",
		[entry.location, trimmed],
	)
}

sparse_checkout_cone_mode_disabled(step) if {
	step["with"]["sparse-checkout-cone-mode"] == false
}

sparse_checkout_cone_mode_disabled(step) if {
	step["with"]["sparse-checkout-cone-mode"] == "false"
}

deny_unnamed_multiline_run_step_with_id contains msg if {
	some job_id, job in input.jobs
	some idx, step in job.steps
	step.id
	contains(trim_space(step.run), "\n")
	not step.name
	msg := sprintf(
		"Multi-line 'run:' step with id '%s' at job '%s', step #%d must set 'name:' so the Actions UI shows its purpose.",
		[step.id, job_id, idx + 1],
	)
}

deny_redundant_shell_env_self_assignment contains msg if {
	some entry in step_entries(input)
	step := entry.step
	some env_name, _ in step.env
	not contains(step.run, "<<")
	ref := $`\$(?:\{{env_name}\}|{env_name})`
	pattern := $`(?:^|[;&|]\s*|\bexport\s+)\s*{env_name}=(?:"{ref}"|{ref})(?:[\s;&|]|$)`
	lines := split(step.run, "\n")
	some i, line in lines
	regex.match(pattern, line)
	not continues_previous_line(lines, i)
	msg := sprintf(
		"Step at %s redundantly assigns '%s=\"$%s\"' even though '%s' is already exported in 'env:'.",
		[entry.location, env_name, env_name, env_name],
	)
}

# A `\`-continued line is an argument of the previous command, not a standalone assignment.
continues_previous_line(lines, i) if {
	i > 0
	endswith(trim_space(lines[i - 1]), "\\")
}

deny_failure_without_cancelled contains msg if {
	some job_id, job in input.jobs
	is_string(job["if"])
	regex.match(`(?:^|[^!\w\s])\s*failure\(\)`, job["if"])
	not contains(job["if"], "cancelled()")
	not contains(job["if"], "always()")
	some needed in job_needs_list(job)
	input.jobs[needed]["timeout-minutes"]
	msg := concat("", [
		$"Job '{job_id}' uses 'failure()' without 'cancelled()' ",
		$"while depending on timed job '{needed}' (timeout produces 'cancelled').",
	])
}

job_needs_list(job) := job.needs if {
	is_array(job.needs)
}

job_needs_list(job) := [job.needs] if {
	is_string(job.needs)
}

deny_stop_commands_closed_before_cat contains msg if {
	some entry in step_entries(input)
	step := entry.step
	contains(step.run, "::stop-commands::")
	lines := split(step.run, "\n")
	some close_idx, close_line in lines
	regex.match(`^\s*echo\s+["']?::\$\{?[A-Za-z_][A-Za-z0-9_]*\}?::["']?`, close_line)
	some cat_idx, cat_line in lines
	cat_idx > close_idx
	regex.match(`^\s*cat\s+`, cat_line)
	not regex.match(`(?:^|\s)1?>>?`, cat_line)
	not has_stop_commands_between(lines, close_idx, cat_idx)
	msg := sprintf(
		"Step at %s closes '::stop-commands::' before 'cat'; keep untrusted output inside the stop-commands guard.",
		[entry.location],
	)
}

has_stop_commands_between(lines, start_idx, end_idx) if {
	some i, line in lines
	i > start_idx
	i < end_idx
	contains(line, "::stop-commands::")
}
