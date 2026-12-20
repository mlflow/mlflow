"""
JSONPath utilities for navigating and manipulating nested JSON structures.

This module provides a simplified JSONPath-like implementation without adding
external dependencies to MLflow. Instead of using a full JSONPath library,
we implement a lightweight subset focused on trace data navigation using
dot notation with wildcard support.

The implementation supports:
- Dot notation path traversal (e.g., "info.trace_id")
- Wildcard expansion (e.g., "info.assessments.*")
- Backtick quoting for literal keys containing dots or named `*`
- Array/list navigation with numeric indices
- Structure-preserving filtering
- Path validation with helpful error messages

This approach keeps MLflow dependencies minimal while providing the essential
functionality needed for trace field selection and data manipulation.

Note: This is NOT a complete JSONPath implementation. It's a custom solution
tailored specifically for MLflow trace data structures.
"""

from collections.abc import Sequence
from copy import deepcopy
from typing import Any


def split_path_respecting_backticks(path: str) -> list[str]:
    """
    Split path on dots, but keep backticked segments intact.

    Args:
        path: Path string like 'info.tags.`mlflow.traceName`'

    Returns:
        List of path segments, e.g., ['info', 'tags', 'mlflow.traceName']
    """
    return ["*" if part is None else part for part in _parse_path(path)]


def _parse_path(path: str) -> list[str | None]:
    """Represent an unquoted wildcard as None, distinct from the literal key '*'."""
    parts = []
    current = ""
    in_quotes = quoted = False
    for char in path:
        if char == "`":
            in_quotes = not in_quotes
            quoted = True
        elif char == "." and not in_quotes:
            if current:
                parts.append(None if current == "*" and not quoted else current)
            current = ""
            quoted = False
        else:
            current += char

    if current:
        parts.append(None if current == "*" and not quoted else current)
    return parts


def has_wildcard(path: str) -> bool:
    """Check for an unquoted wildcard segment, excluding literal or partial keys."""
    return None in _parse_path(path)


def jsonpath_extract_values(obj: dict[str, Any], path: str) -> list[Any]:
    """
    Extract values from nested dict using JSONPath-like dot notation with * wildcard support.

    Supports backtick escaping for field names containing dots:
        'info.tags.`mlflow.traceName`' - treats 'mlflow.traceName' as a single field

    Args:
        obj: The dictionary/object to traverse
        path: Dot-separated path like 'info.trace_id' or 'data.spans.*.name'
              Can use backticks for fields with dots: 'info.tags.`mlflow.traceName`'

    Returns:
        List of values found at the path. Returns empty list if path not found.

    Examples:
        >>> data = {"info": {"trace_id": "tr-123", "status": "OK"}}
        >>> jsonpath_extract_values(data, "info.trace_id")
        ['tr-123']
        >>> jsonpath_extract_values(data, "info.*")
        ['tr-123', 'OK']
        >>> data = {"tags": {"mlflow.traceName": "test"}}
        >>> jsonpath_extract_values(data, "tags.`mlflow.traceName`")
        ['test']
    """
    return [value for _, value in _find_matches(obj, _parse_path(path))]


def filter_json_by_fields(data: dict[str, Any], field_paths: list[str]) -> dict[str, Any]:
    """
    Filter a JSON dict to only include fields specified by the field paths.
    Expands wildcards but preserves original JSON structure.

    Args:
        data: Original JSON dictionary
        field_paths: List of dot-notation paths like ['info.trace_id', 'info.assessments.*']

    Returns:
        Filtered dictionary with original structure preserved
    """
    result = {}

    # Keep path segments separate: a wildcard can match a key that contains a literal dot.
    expanded_paths = {
        parts
        for field in field_paths
        for parts, _ in _find_matches(data, _parse_path(field))
        if parts
    }
    for parts in sorted(expanded_paths):
        # A selected parent already includes all its children.
        if not any(parts[:i] in expanded_paths for i in range(1, len(parts))):
            _copy_selected_path(data, result, parts)

    return result


def _find_matches(data, parts, path=()):
    if not parts:
        yield path, data
        return
    part, *rest = parts
    if part is None and isinstance(data, (dict, list)):
        items = data.items() if isinstance(data, dict) else enumerate(data)
        for key, value in items:
            yield from _find_matches(value, rest, (*path, str(key)))
    elif isinstance(data, dict) and part in data:
        yield from _find_matches(data[part], rest, (*path, part))
    elif isinstance(data, list) and part is not None and part.isdecimal():
        if (index := int(part)) < len(data):
            yield from _find_matches(data[index], rest, (*path, str(index)))


def get_nested_value_safe(data: dict[str, Any], parts: Sequence[str], default: Any = None) -> Any:
    """Safely get nested value, returning `default` if path doesn't exist."""
    current = data
    for part in parts:
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return default
    return current


def _copy_selected_path(source, target, parts: Sequence[str]) -> None:
    """Copy an existing path, preserving the source containers even for numeric object keys."""
    for i, part in enumerate(parts):
        if isinstance(source, list):
            key = int(part)
            if key >= len(target):
                target.extend([None] * (key + 1 - len(target)))
        else:
            key = part
        source = source[key]
        if i == len(parts) - 1:
            target[key] = deepcopy(source)
        else:
            if (isinstance(target, dict) and key not in target) or target[key] is None:
                target[key] = [] if isinstance(source, list) else {}
            target = target[key]


def validate_field_paths(
    field_paths: list[str],
    sample_data: dict[str, Any] | list[dict[str, Any]],
    verbose: bool = False,
) -> None:
    """Validate that field paths exist in the data structure.

    Args:
        field_paths: List of field paths to validate
        sample_data: One record or a page of records. A path may be present on only some records.
        verbose: If True, show all available fields instead of truncated list
    """
    samples = sample_data if isinstance(sample_data, list) else [sample_data]
    invalid_paths = []

    for path in field_paths:
        # Skip validation for paths with wildcards - they'll be expanded later
        if has_wildcard(path):
            continue
        parts = _parse_path(path)

        if not any(next(_find_matches(sample, parts), None) is not None for sample in samples):
            invalid_paths.append(path)

    if invalid_paths:
        available_fields = sorted({
            field for sample in samples for field in get_available_field_suggestions(sample)
        })

        # Create a nice error message
        error_msg = "❌ Invalid field path(s):\n"
        for path in invalid_paths:
            error_msg += f"   • {path}\n"

        error_msg += "\n💡 Use dot notation to specify nested fields:"
        error_msg += "\n   Examples: info.trace_id, info.state, info.assessments.*"

        if available_fields:
            error_msg += "\n\n📋 Available fields in this data:\n"

            if verbose:
                # In verbose mode, show ALL available fields organized by category
                info_fields = [f for f in available_fields if f.startswith("info.")]
                data_fields = [f for f in available_fields if f.startswith("data.")]

                if info_fields:
                    error_msg += "   Info fields:\n"
                    for field in sorted(info_fields):
                        error_msg += f"     • {field}\n"

                if data_fields:
                    error_msg += "   Data fields:\n"
                    for field in sorted(data_fields):
                        error_msg += f"     • {field}\n"
            else:
                # Non-verbose mode: show truncated list
                # Group by top-level key for better readability
                info_fields = [f for f in available_fields if f.startswith("info.")]
                data_fields = [f for f in available_fields if f.startswith("data.")]

                if info_fields:
                    error_msg += f"   info.*: {', '.join(info_fields[:8])}"
                    if len(info_fields) > 8:
                        error_msg += f", ... (+{len(info_fields) - 8} more)"
                    error_msg += "\n"

                if data_fields:
                    error_msg += f"   data.*: {', '.join(data_fields[:5])}"
                    if len(data_fields) > 5:
                        error_msg += f", ... (+{len(data_fields) - 5} more)"
                    error_msg += "\n"

                error_msg += "\n💡 Set verbose to true (--verbose on the CLI) for all suggestions."

        raise ValueError(error_msg)


def get_available_field_suggestions(data: dict[str, Any], prefix: str = "") -> list[str]:
    """Get a list of available field paths for suggestions."""
    paths = []

    def collect_paths(obj, current_path=""):
        if isinstance(obj, dict):
            for key, value in obj.items():
                path = f"{current_path}.{key}" if current_path else key
                paths.append(path)
                # Only go 2 levels deep for suggestions to keep it manageable
                if current_path.count(".") < 2:
                    collect_paths(value, path)
        elif isinstance(obj, list) and obj:
            # Show array notation but don't expand all indices
            path = f"{current_path}.*" if current_path else "*"
            if path not in paths:
                paths.append(path)
            # Sample first item if it's an object
            if isinstance(obj[0], dict):
                collect_paths(obj[0], f"{current_path}.*" if current_path else "*")

    collect_paths(data, prefix)
    return sorted(set(paths))
