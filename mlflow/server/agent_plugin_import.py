"""Artifact preparation for the transactional Agent Plugin import API."""

import json
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from mlflow.exceptions import MlflowException
from mlflow.genai.skill_content.archive import (
    MAX_ARCHIVE_ENTRIES,
    extract_skill_archive,
    get_max_decompressed_size,
)
from mlflow.genai.skill_content.digest import compute_tree_digest
from mlflow.genai.skill_content.paths import (
    assert_regular_tree,
    collect_tree,
    resolve_contained,
    tree_size,
)
from mlflow.genai.skill_content.skill_md import inspect_skill_dir
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.server.skill_registry.artifacts import (
    _repo_and_scoped_path,
    delete_artifact_tree_best_effort,
    require_artifact_serving,
    store_skill_tree,
)
from mlflow.server.skill_registry.registration import (
    _DEFINITE_REJECTIONS,
    _reject_undownloadable_names,
    _spool,
    get_max_upload_size,
)
from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository
from mlflow.store.tracking.agent_plugin_import import validate_member_skills
from mlflow.store.tracking.agent_plugin_validation import (
    _resolve_package_source,
    _validate_manifest,
)
from mlflow.store.tracking.skill_registry.artifact_paths import (
    AGENT_PLUGIN_UPLOAD_ROOT,
    artifact_path_from_uri,
    is_skill_upload_namespace,
    new_agent_plugin_upload_path,
    to_artifact_uri,
    validate_agent_plugin_upload_source,
)
from mlflow.utils.semver_utils import normalize_semver
from mlflow.utils.validation import _validate_skill_artifact_path


def import_plugin(store, metadata, *, content=None, created_by=None):
    """Validate bytes before calling the store; only the store owns registry transactions.

    Existing references are workspace-relative ``mlflow-artifacts:/`` package directories.
    Run/model locators must be resolved by the caller to a scope-valid artifact base first;
    the server never dereferences an arbitrary URL or stores a mutable model alias here.
    """
    fields = metadata.model_dump(exclude={"mcp_servers"})
    fields["name"] = metadata.plugin_json.get("name")
    fields["mcp_servers"] = {key: value.to_entity() for key, value in metadata.mcp_servers.items()}
    fields["created_by"] = created_by
    manifest = _validate_manifest(
        fields["name"],
        fields["plugin_json"],
        fields["version"],
        packaged=True,
        path_name=None,
        path_version=None,
    )
    fields["plugin_json"] = manifest
    fields["member_skills"] = validate_member_skills(fields["member_skills"])
    if content is not None:
        if any(fields.get(key) is not None for key in ("source", "source_type", "ref", "subpath")):
            raise MlflowException.invalid_parameter_value(
                "Uploaded content requires null source, source_type, ref, and subpath."
            )
        require_artifact_serving()
        upload_path = new_agent_plugin_upload_path(fields["name"], fields["organization"])
        fields["source"] = to_artifact_uri(upload_path)
    elif metadata.source is None:
        raise MlflowException.invalid_parameter_value(
            "Import requires a source or uploaded content."
        )
    else:
        upload_path = None

    package = _resolve_package_source(
        fields["source"], fields["source_type"], fields["ref"], fields["subpath"]
    )
    if content is not None:
        with tempfile.TemporaryDirectory(prefix="mlflow-plugin-upload-") as tmp:
            archive = Path(tmp) / "content.tar.gz"
            tree = Path(tmp) / "tree"
            _spool(content, archive, max_bytes=get_max_upload_size())
            extract_skill_archive(archive, tree, max_bytes=get_max_decompressed_size())
            _validate_package_tree(tree, manifest, fields["member_skills"])
            try:
                store_skill_tree(tree, upload_path)
            except Exception:
                delete_artifact_tree_best_effort(upload_path)
                raise
        try:
            import_upload = getattr(
                store, "import_uploaded_agent_plugin", store.import_agent_plugin
            )
            return import_upload(**fields)
        except MlflowException as e:
            if e.error_code in _DEFINITE_REJECTIONS:
                delete_artifact_tree_best_effort(upload_path)
            raise
    if package.source_type == "mlflow":
        require_artifact_serving()
        path = artifact_path_from_uri(package.source)
        if path is None:
            raise MlflowException.invalid_parameter_value(
                "Existing packages require a workspace-relative mlflow-artifacts:/ URI."
            )
        _validate_skill_artifact_path(path)
        if (
            package.source != to_artifact_uri(path)
            or "%" in path
            or "%" in (package.subpath or "")
            or path.split("/", 1)[0].lower() == "workspaces"
        ):
            raise MlflowException.invalid_parameter_value(
                "Existing package source and subpath must form a canonical "
                "workspace-relative artifact URI."
            )
        # Skill-owned uploads have their own cleanup lifecycle; they are not plugin packages.
        if is_skill_upload_namespace(path):
            raise MlflowException.invalid_parameter_value(
                "A standalone Skill upload cannot be imported as a plugin package."
            )
        if path.split("/", 1)[0].lower() == AGENT_PLUGIN_UPLOAD_ROOT:
            validate_agent_plugin_upload_source(package.source)
        with tempfile.TemporaryDirectory(prefix="mlflow-plugin-reference-") as tmp:
            # Only fetch the selected package, retaining its base pointer for lifecycle cleanup.
            selected_path = f"{path}/{package.subpath}" if package.subpath else path
            tree = _download_existing_package(selected_path, Path(tmp))
            _validate_package_tree(tree, manifest, fields["member_skills"])
    return store.import_agent_plugin(**fields)


def _download_existing_package(path, destination):
    repo, scoped = _repo_and_scoped_path(path)
    if isinstance(repo, LocalArtifactRepository):
        # Local repository copying follows symlinks; reject them before any bytes are read.
        local = resolve_contained(Path(repo.artifact_dir), scoped)
        assert_regular_tree(local)
        collect_tree(local)
    pending = [scoped]
    size = count = 0
    limit = get_max_decompressed_size()
    while pending:
        directory = pending.pop()
        for entry in repo.list_artifacts(directory):
            _validate_skill_artifact_path(entry.path)
            if not entry.path.startswith(directory.rstrip("/") + "/"):
                raise MlflowException.invalid_parameter_value("Invalid artifact package listing.")
            count += 1
            size += entry.file_size or 0
            if count > MAX_ARCHIVE_ENTRIES or size > limit:
                raise MlflowException.invalid_parameter_value(
                    "Artifact package exceeds size limits."
                )
            if entry.is_dir:
                pending.append(entry.path)
    if not count:
        raise MlflowException("Artifact package is missing or empty.", RESOURCE_DOES_NOT_EXIST)
    downloaded = Path(repo.download_artifacts(scoped, str(destination)))
    assert_regular_tree(downloaded)
    collect_tree(downloaded)
    if tree_size(downloaded) > limit:
        raise MlflowException.invalid_parameter_value("Artifact package exceeds size limits.")
    return downloaded


def _validate_package_tree(tree, manifest, members):
    if not collect_tree(tree):
        raise MlflowException.invalid_parameter_value("The package contains no files.")
    _reject_undownloadable_names(tree)
    manifest_file = tree / "plugin.json"
    if manifest_file.is_file():
        try:
            stored = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError):
            raise MlflowException.invalid_parameter_value("Invalid package plugin.json.") from None
        if not isinstance(stored, dict):
            raise MlflowException.invalid_parameter_value("Package plugin.json must be an object.")
        schema = stored.get("$schema")
        if "$schema" in stored and (not isinstance(schema, str) or not schema.strip()):
            raise MlflowException.invalid_parameter_value(
                "Package plugin.json requires a non-empty '$schema' string."
            )
        try:
            schema_url = urlsplit(schema) if schema is not None else None
        except ValueError:
            raise MlflowException.invalid_parameter_value(
                "Package plugin.json contains an invalid schema URL."
            ) from None
        if (
            schema_url is not None
            and schema_url.scheme in {"http", "https"}
            and schema_url.hostname == "agent-plugins.org"
            and re.fullmatch(r"/schemas/[^/]+/plugin\.schema\.json", schema_url.path)
        ):
            if schema_url.fragment:
                raise MlflowException.invalid_parameter_value(
                    "Package plugin.json must identify the root Agent Plugins schema "
                    "without a nonempty fragment."
                )
            canonical = _validate_manifest(
                manifest["name"],
                stored,
                manifest["version"],
                packaged=True,
                path_name=None,
                path_version=None,
            )
            if canonical != manifest:
                raise MlflowException.invalid_parameter_value(
                    "Submitted manifest does not match package plugin.json."
                )
        elif "$schema" not in stored:
            # Adapters may synthesize canonical metadata, but declared package identity
            # must still agree with the version whose content will be pulled later.
            if "name" in stored and stored["name"] != manifest["name"]:
                raise MlflowException.invalid_parameter_value(
                    "Submitted plugin name does not match package plugin.json."
                )
            if (
                "version" in stored
                and normalize_semver(stored["version"], param_name="package plugin.json.version")
                != manifest["version"]
            ):
                raise MlflowException.invalid_parameter_value(
                    "Submitted plugin version does not match package plugin.json."
                )
    for member in members:
        directory = resolve_contained(tree, member["subpath"])
        try:
            inspected = inspect_skill_dir(directory, fallback_name=member["name"])
        except MlflowException as e:
            raise MlflowException(
                f"Member Skill at subpath {member['subpath']!r} must contain a readable, "
                "valid SKILL.md.",
                ErrorCode.Value(e.error_code),
            ) from None
        if inspected.name != member["name"] or (
            member["description"] is not None and inspected.description != member["description"]
        ):
            raise MlflowException.invalid_parameter_value(
                "Member metadata does not match SKILL.md."
            )
        digest = compute_tree_digest(directory)
        if member["digest"] is not None and digest != member["digest"]:
            raise MlflowException.invalid_parameter_value(
                "Member digest does not match package content."
            )
        member["digest"] = digest
