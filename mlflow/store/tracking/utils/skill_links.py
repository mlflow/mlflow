import logging

from mlflow.entities.span import Span
from mlflow.exceptions import MlflowException
from mlflow.store.entities.span_skill_link import (
    SkillLinkRole,
    SpanSkillLink,
    _validate_span_skill_links,
)
from mlflow.store.workspace.abstract_store import WorkspaceNameValidator
from mlflow.tracing.constant import SpanAttributeKey
from mlflow.tracing.otel.translation import _parse_int_attribute
from mlflow.utils.validation import _validate_organization_name, _validate_skill_name

_logger = logging.getLogger(__name__)

_SKILL_ATTRIBUTES = (
    SpanAttributeKey.SKILL_WORKSPACE,
    SpanAttributeKey.SKILL_ORGANIZATION,
    SpanAttributeKey.SKILL_NAME,
    SpanAttributeKey.SKILL_VERSION,
    SpanAttributeKey.SKILL_ROLE,
)


def extract_span_skill_links(span: Span) -> list[SpanSkillLink]:
    """Extract declared skill observations without querying the registry."""
    # Check keys without deserializing unrelated attributes such as captured model inputs.
    attributes = span._span.attributes
    if not any(key in attributes for key in _SKILL_ATTRIBUTES):
        return []

    try:
        version = span.get_attribute(SpanAttributeKey.SKILL_VERSION)
        if isinstance(version, str):
            parsed = _parse_int_attribute(attributes[SpanAttributeKey.SKILL_VERSION])
            if parsed is not None:
                version = parsed
        link = SpanSkillLink(
            span_id=span.span_id,
            skill_workspace=span.get_attribute(SpanAttributeKey.SKILL_WORKSPACE),
            skill_organization=(
                span.get_attribute(SpanAttributeKey.SKILL_ORGANIZATION)
                if SpanAttributeKey.SKILL_ORGANIZATION in attributes
                else ""
            ),
            skill_name=span.get_attribute(SpanAttributeKey.SKILL_NAME),
            skill_version=version,
            role=SkillLinkRole(
                span.get_attribute(SpanAttributeKey.SKILL_ROLE)
                if SpanAttributeKey.SKILL_ROLE in attributes
                else SkillLinkRole.ACTIVATION
            ),
        )
        _validate_span_skill_links(span.trace_id, [link])
        _validate_skill_name(link.skill_name)
        _validate_organization_name(link.skill_organization)
        WorkspaceNameValidator.validate(link.skill_workspace)
    except (MlflowException, TypeError, ValueError) as e:
        _logger.warning(
            "Ignoring invalid skill attributes on span %s of trace %s: %s",
            span.span_id,
            span.trace_id,
            e,
        )
        return []

    return [link]
