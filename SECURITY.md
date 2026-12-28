# Security Policy

MLflow and its community take security bugs seriously. We appreciate efforts to improve the security of MLflow
and follow the [GitHub coordinated disclosure of security vulnerabilities](https://docs.github.com/en/code-security/security-advisories/about-coordinated-disclosure-of-security-vulnerabilities#about-reporting-and-disclosing-vulnerabilities-in-projects-on-github)
for responsible disclosure and prompt mitigation. We are committed to working with security researchers to
resolve the vulnerabilities they discover.

## Supported Versions

The latest version of MLflow has continued support. If a critical vulnerability is found in the current version
of MLflow, we may opt to backport patches to previous versions.

### Unsupported Components

The filesystem backend (`FileStore`, for example `./mlruns`) is in maintenance mode, is disabled by default, and does not
receive security fixes. We close reports that affect only this backend. Do not expose a server that uses it to untrusted
callers, and [migrate to a database backend](https://mlflow.org/docs/latest/self-hosting/migrate-from-file-store/).
Issues that also affect a database backend, artifact handling, or access control remain in scope.

## Bounty Platform Policy

Due to an excessive volume of low-quality, AI-generated reports (including duplicates, low-effort submissions, non-reproducible claims, and spam), **we no longer accept vulnerability reports through bounty platforms such as [Huntr](https://huntr.com/)**. All reports submitted through such platforms will be automatically closed without review.

Please use the reporting process described below instead.

## Threat Model

Use this section to decide whether an issue is a vulnerability before reporting it. A vulnerability lets an attacker
cross one of the boundaries below, in a supported version and a realistic configuration.

### What MLflow Trusts

- **The operator.** Whoever starts the server controls its environment variables, CLI options, configuration files,
  database, artifact store, and installed plugins. Server admins are trusted within MLflow.
- **The Python process that uses MLflow.** Code calling the MLflow APIs already has that process's privileges.
- **Models and artifacts you choose to load.** Loading a model can run code supplied by the model. Only load models
  from sources you trust, or isolate the process that loads them.
- **The network, when authentication is off.** `mlflow server` does not authenticate callers by default. Anyone who can
  reach it can read, change, and delete the data it manages. Enable
  [authentication](https://mlflow.org/docs/latest/self-hosting/security/basic-http-auth/) and restrict
  [network access](https://mlflow.org/docs/latest/self-hosting/security/network/) before sharing a server.

### In Scope

- **Escaping the MLflow API**, even when authentication is off: a remote caller running code on the server host, reading
  or writing files outside the configured storage, obtaining server credentials, or making the server send requests to
  destinations that MLflow is meant to block.
- **Bypassing access control** when authentication is on: accessing a resource or workspace without the required
  permission, or gaining a higher permission.
- **Attacks through the browser**: cross-site scripting, or bypassing the host validation or cross-origin protections in
  their default configuration.
- **Bypassing a documented protection**, such as running model-supplied code despite
  `MLFLOW_ALLOW_MODEL_CODE_EXECUTION=false` in an environment where that setting applies, or escaping the MLflow
  Assistant sandbox.
- **Leaking secrets** that MLflow handles, such as recording API keys in traces or logs without the user providing them
  as data to record.

### Not Vulnerabilities

The following are not handled as vulnerabilities unless they also cross a boundary listed above. Report ordinary bugs
as [GitHub issues](https://github.com/mlflow/mlflow/issues/new/choose).

- Code execution from loading an untrusted model or artifact with the default settings.
- Reading, changing, or deleting MLflow data through the API of a server that has authentication turned off.
- Behavior that requires operator, admin, or local access that already grants the same capability.
- Consequences of turning off a protection, such as `--disable-security-middleware`, `--allowed-hosts "*"`, or
  `--cors-allowed-origins "*"`.
- Unsafe results from passing untrusted input to a Python API that is documented to run code, load models, or access
  files or URLs.
- Denial of service through large inputs, expensive queries, or high request volume. We review case by case reports where
  an unauthenticated caller can take down a server that has authentication on with a small number of requests.
- Prompt injection or unsafe model output by itself, without a resulting bypass of an MLflow permission or sandbox.
- Vulnerabilities in dependencies, without a demonstration that they are exploitable through MLflow. Report these to the
  dependency's maintainers.
- Missing hardening, version disclosure, or scanner output without a demonstrated impact.

If you are unsure whether an issue is in scope, report it privately.

## Reporting a Vulnerability

When finding a security vulnerability in MLflow, please report it through [GitHub's private vulnerability reporting](https://github.com/mlflow/mlflow/security/advisories/new). Include detailed information about the security vulnerability, evidence that supports the relevance of the finding, and any reproducibility instructions for independent confirmation. Do not disclose vulnerability details publicly until coordinated disclosure has been completed.

> [!WARNING]
> Do not open regular GitHub issues for security vulnerabilities. Any security vulnerability reported as a normal issue will be automatically closed.

MLflow maintainers will review and validate your report within the associated [GitHub Security Advisory](https://docs.github.com/en/code-security/security-advisories/creating-a-security-advisory), using it to coordinate private discussion of the vulnerability details, develop a fix, and publicly disclose the issue after the fix has been released.
