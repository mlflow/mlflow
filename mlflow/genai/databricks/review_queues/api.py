"""Review queues on Databricks.

A Databricks-native client for review queues. Unlike :mod:`mlflow.genai.review_queues`
(which targets the MLflow tracking server), the functions here follow the Databricks
review queue REST API: questions, queues, members, and items are separate resources
nested under an experiment, and every function takes the ``experiment_id`` explicitly.
They require a Databricks tracking URI.

The member functions, :py:func:`add_review_queue_items`, :py:func:`sync_review_queue_to_dataset`
and :py:func:`delete_review_queue` also accept a :py:class:`mlflow.genai.LabelingSession` in
place of ``experiment_id`` and ``queue_id``, and :py:func:`get_review_queue` finds a session by
its MLflow run, so code written for labeling sessions can use them too.
"""

import functools
import json
import logging
import sys
import time
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, ParamSpec, TypeVar, overload
from urllib.parse import quote

from mlflow.entities import Trace
from mlflow.entities.trace_location import TraceLocationType
from mlflow.exceptions import MlflowException
from mlflow.genai.databricks.review_queues import _client, _grants
from mlflow.genai.databricks.review_queues.entities import (
    ItemKind,
    LabelingSessionMigrationResult,
    QuestionInput,
    QuestionType,
    ReviewQuestion,
    ReviewQueue,
    ReviewQueueItem,
    ReviewQueueMember,
    ReviewQueueType,
    ReviewStatus,
)
from mlflow.genai.datasets import get_dataset
from mlflow.genai.labeling import delete_labeling_session
from mlflow.genai.labeling import stores as labeling_stores
from mlflow.genai.labeling.labeling import LabelingSession
from mlflow.protos.databricks_pb2 import (
    ABORTED,
    INVALID_STATE,
    NOT_FOUND,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
)
from mlflow.store.entities.paged_list import PagedList
from mlflow.tracing.client import TracingClient
from mlflow.tracing.utils import construct_trace_id_v4, parse_trace_id_v4
from mlflow.utils.annotations import experimental
from mlflow.utils.mlflow_tags import (
    MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH,
    MLFLOW_USER,
)

if TYPE_CHECKING:
    import pandas as pd

_logger = logging.getLogger(__name__)


def _experiment(experiment_id: str) -> str:
    return f"experiments/{experiment_id}"


def _question(experiment_id: str, question_id: str) -> str:
    return f"{_experiment(experiment_id)}/reviewQuestions/{question_id}"


def _queue(experiment_id: str, queue_id: str) -> str:
    return f"{_experiment(experiment_id)}/reviewQueues/{queue_id}"


def _set_if_not_none(body: dict[str, Any], mask: list[str], key: str, value: Any) -> None:
    if value is not None:
        body[key] = value
        mask.append(key)


def _require_update(mask: list[str]) -> None:
    if not mask:
        raise MlflowException.invalid_parameter_value("Specify at least one field to update.")


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _queues_only(function: Callable[_P, _R]) -> Callable[_P, _R]:
    # Checks the first argument before Python binds the rest, so a session gets this error
    # rather than one about a missing `queue_id`, and the signature stays as it is.
    @functools.wraps(function)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        target = args[0] if args else kwargs.get("experiment_id")
        if isinstance(target, LabelingSession):
            raise MlflowException.invalid_parameter_value(
                f"`{function.__name__}` works on review queues only: labeling sessions have no "
                "equivalent. Migrate the session to a review queue with "
                "`migrate_labeling_session`, then pass the queue's `experiment_id` and `queue_id`."
            )
        return function(*args, **kwargs)

    return wrapper


# ---- Review questions ----


def _question_titled(experiment_id: str, title: str, instead: str) -> ReviewQuestion | None:
    # The server doesn't filter questions by title, and titles aren't unique, so match every
    # page. Answers are saved under the exact title, so the match is exact and case-sensitive.
    matches: list[ReviewQuestion] = []
    page_token = None
    while True:
        page = list_review_questions(experiment_id, page_token=page_token)
        matches += [q for q in page if q.title == title]
        if not (page_token := page.token):
            break
    if len(matches) > 1:
        ids = ", ".join(repr(q.question_id) for q in matches)
        raise MlflowException.invalid_parameter_value(
            f"{len(matches)} review questions in experiment {experiment_id!r} have the title "
            f"{title!r}: {ids}. {instead}"
        )
    return matches[0] if matches else None


@experimental(version="3.17.1")
def create_review_question(
    experiment_id: str,
    *,
    title: str,
    type: QuestionType | Literal["FEEDBACK", "EXPECTATION"],
    input: QuestionInput,
    instruction: str | None = None,
    enable_comment: bool | None = None,
    is_default: bool | None = None,
    overwrite: bool = False,
) -> ReviewQuestion:
    """
    Create a review question in an experiment.

    Question titles aren't unique, so by default this always creates a new question. With
    ``overwrite=True``, as with :py:func:`mlflow.genai.label_schemas.create_label_schema`, a
    question with exactly this title is updated instead, and a new one is created only if there
    is none. The question keeps its ID, its position and the queues it's pinned to, and ends up
    as this call would create it: ``instruction`` and ``enable_comment`` are reset when they
    aren't passed. Its ``type`` can't change. If several questions have the title, this raises
    and lists them; update the one you mean with :py:func:`update_review_question`.

    .. code-block:: python

        from mlflow.genai.databricks.review_queues import InputText, create_review_question

        create_review_question(
            "123", title="Expected answer", type="EXPECTATION", input=InputText(), overwrite=True
        )

    Args:
        experiment_id: The experiment that owns the question.
        title: Short prompt shown to reviewers.
        type: ``"FEEDBACK"`` or ``"EXPECTATION"``.
        input: The answer input, e.g. ``InputCategorical(options=["yes", "no"])``.
        instruction: Longer guidance shown alongside the question.
        enable_comment: Whether reviewers may add a free-text comment.
        is_default: Whether this is the experiment's default question. The server picks the
            experiment's default question itself, so it ignores this when creating a question,
            and an update with ``overwrite=True`` doesn't send it.
        overwrite: Whether to update the question with exactly this title, if there is one,
            instead of creating another. Defaults to ``False``.

    Returns:
        The created or updated :py:class:`ReviewQuestion`.
    """
    question_type = QuestionType(type)
    if overwrite and (
        existing := _question_titled(
            experiment_id,
            title,
            "Update the one you mean with `update_review_question`.",
        )
    ):
        if existing.type is not None and existing.type != question_type:
            raise MlflowException.invalid_parameter_value(
                f"Review question {existing.question_id!r}, titled {title!r}, has type "
                f"{existing.type.value}, and a question's type can't change. Delete it with "
                "`delete_review_question` and create it again, or use another title."
            )
        return update_review_question(
            experiment_id,
            existing.question_id,
            instruction=instruction or "",
            input=input,
            enable_comment=bool(enable_comment),
        )
    body = {
        "title": title,
        "type": question_type.value,
        input._FIELD: input.to_dict(),
    }
    for key, value in {
        "instruction": instruction,
        "enable_comment": enable_comment,
        "is_default": is_default,
    }.items():
        if value is not None:
            body[key] = value
    resp = _client.call("POST", f"{_experiment(experiment_id)}/reviewQuestions", json=body)
    return ReviewQuestion.from_dict(resp)


@overload
def get_review_question(experiment_id: str, question_id: str) -> ReviewQuestion: ...


@overload
def get_review_question(experiment_id: str, *, title: str) -> ReviewQuestion: ...


@experimental(version="3.17.1")
def get_review_question(
    experiment_id: str, question_id: str | None = None, *, title: str | None = None
) -> ReviewQuestion:
    """
    Get a review question by ID, or by its title, as
    :py:func:`mlflow.genai.label_schemas.get_label_schema` gets a label schema by name.

    Question titles aren't unique, so ``title`` must match exactly one question's title. The
    match is case-sensitive, because answers are saved under the exact title. To delete a
    question by title, pass the ID this returns to :py:func:`delete_review_question`.

    .. code-block:: python

        from mlflow.genai.databricks.review_queues import get_review_question

        question = get_review_question("123", title="Expected answer")

    Args:
        experiment_id: The experiment that owns the question.
        question_id: The question to get.
        title: The title of the question to get, in place of ``question_id``.

    Returns:
        The :py:class:`ReviewQuestion`.
    """
    if question_id is not None and title is not None:
        raise MlflowException.invalid_parameter_value("Pass `question_id` or `title`, not both.")
    if title is not None:
        if question := _question_titled(experiment_id, title, "Pass its `question_id` instead."):
            return question
        raise MlflowException(
            f"No review question titled {title!r} was found in experiment {experiment_id!r}.",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
    if question_id is None:
        raise MlflowException.invalid_parameter_value("Pass `question_id` or `title`.")
    return ReviewQuestion.from_dict(_client.call("GET", _question(experiment_id, question_id)))


@experimental(version="3.17.1")
def list_review_questions(
    experiment_id: str,
    *,
    max_results: int | None = None,
    page_token: str | None = None,
) -> PagedList[ReviewQuestion]:
    """
    List an experiment's review questions.

    Args:
        experiment_id: The experiment to list.
        max_results: Page size.
        page_token: Continuation token from a previous call.

    Returns:
        A :py:class:`PagedList` of :py:class:`ReviewQuestion`.
    """
    resp = _client.call(
        "GET",
        f"{_experiment(experiment_id)}/reviewQuestions",
        params={"page_size": max_results, "page_token": page_token},
    )
    return PagedList(
        [ReviewQuestion.from_dict(q) for q in resp.get("review_questions", [])],
        resp.get("next_page_token"),
    )


@experimental(version="3.17.1")
def update_review_question(
    experiment_id: str,
    question_id: str,
    *,
    title: str | None = None,
    instruction: str | None = None,
    input: QuestionInput | None = None,
    enable_comment: bool | None = None,
    is_default: bool | None = None,
) -> ReviewQuestion:
    """
    Update a review question. Only the fields that are passed are changed.

    Args:
        experiment_id: The experiment that owns the question.
        question_id: The question to update.
        title: New short prompt shown to reviewers.
        instruction: New guidance shown alongside the question.
        input: New answer input. Replaces the existing input.
        enable_comment: Whether reviewers may add a free-text comment.
        is_default: Whether this is the experiment's default question.

    Returns:
        The updated :py:class:`ReviewQuestion`.
    """
    name = _question(experiment_id, question_id)
    body: dict[str, Any] = {"name": name}
    mask: list[str] = []
    _set_if_not_none(body, mask, "title", title)
    _set_if_not_none(body, mask, "instruction", instruction)
    if input is not None:
        _set_if_not_none(body, mask, input._FIELD, input.to_dict())
    _set_if_not_none(body, mask, "enable_comment", enable_comment)
    _set_if_not_none(body, mask, "is_default", is_default)
    _require_update(mask)
    resp = _client.call("PATCH", name, json=body, params={"update_mask": ",".join(mask)})
    return ReviewQuestion.from_dict(resp)


@experimental(version="3.17.1")
def delete_review_question(experiment_id: str, question_id: str) -> None:
    """
    Delete a review question.

    Args:
        experiment_id: The experiment that owns the question.
        question_id: The question to delete.
    """
    _client.call("DELETE", _question(experiment_id, question_id))


# ---- Review queues ----


@experimental(version="3.17.1")
def create_review_queue(
    experiment_id: str,
    display_name: str,
    *,
    queue_type: ReviewQueueType | Literal["USER", "CUSTOM"] = ReviewQueueType.CUSTOM,
    question_ids: list[str] | None = None,
    members: list[str] | None = None,
    grant_access: bool = True,
) -> ReviewQueue:
    """
    Create a review queue in an experiment.

    Creating a ``USER`` queue is idempotent: if the user's queue already exists, it is
    returned.

    Args:
        experiment_id: The experiment that owns the queue.
        display_name: Human-readable name. For a ``USER`` queue, the reviewer.
        queue_type: ``"USER"`` or ``"CUSTOM"`` (default).
        question_ids: For a ``CUSTOM`` queue, the questions to pin. A ``USER`` queue
            uses all of the experiment's questions.
        members: Reviewers to assign once the queue is created, e.g. email addresses.
            They're added one at a time after the queue is created, so if one can't be
            added, the queue still exists and the error names it. They're also granted
            access, as described in :py:func:`add_review_queue_member`.
        grant_access: Whether to grant ``members`` the access they need to review the
            queue. Defaults to ``True``.

    Returns:
        The created :py:class:`ReviewQueue`.
    """
    member_users = _unique_users(members) if members is not None else []
    queue_type = ReviewQueueType(queue_type)
    body: dict[str, Any] = {"display_name": display_name, "queue_type": queue_type.value}
    if queue_type == ReviewQueueType.USER:
        # The server takes a USER queue's reviewer from `owner` and ignores
        # `display_name`; without `owner` it creates the caller's own queue.
        body["owner"] = display_name
    if question_ids:
        body["question_names"] = [_question(experiment_id, q) for q in question_ids]
    resp = _client.call("POST", f"{_experiment(experiment_id)}/reviewQueues", json=body)
    queue = ReviewQueue.from_dict(resp)
    if member_users:
        try:
            # A new CUSTOM queue has no items yet, so there are no dataset tables to grant. A USER
            # queue that already exists is returned as it is, and may hold dataset records.
            _add_queue_members(
                experiment_id,
                queue.queue_id,
                member_users,
                grant_access=grant_access,
                new_queue=queue_type == ReviewQueueType.CUSTOM,
            )
        except MlflowException as e:
            raise MlflowException(
                f"Created review queue {queue.queue_id!r}, but couldn't add all its members. "
                f"{e.message}",
                error_code=ErrorCode.Value(e.error_code),
            ) from e
    return queue


@overload
def get_review_queue(experiment_id: str, queue_id: str) -> ReviewQueue: ...


@overload
def get_review_queue(experiment_id: str, *, run_id: str) -> LabelingSession: ...


@experimental(version="3.17.1")
def get_review_queue(
    experiment_id: str, queue_id: str | None = None, *, run_id: str | None = None
) -> ReviewQueue | LabelingSession:
    """
    Get a review queue by ID, or a labeling session by its MLflow run.

    Pass ``run_id`` to get the :py:class:`mlflow.genai.LabelingSession` for that run, as
    :py:func:`mlflow.genai.get_labeling_session` does, but searched in ``experiment_id``
    rather than the active experiment.

    .. code-block:: python

        from mlflow.genai.databricks.review_queues import get_review_queue

        queue = get_review_queue("123", "rq-1")
        session = get_review_queue("123", run_id="<run-id>")

    Args:
        experiment_id: The experiment that owns the queue or the labeling session.
        queue_id: The queue to get.
        run_id: The MLflow run of the labeling session to get, in place of ``queue_id``.

    Returns:
        The :py:class:`ReviewQueue`, or the :py:class:`mlflow.genai.LabelingSession` for
        ``run_id``.
    """
    if run_id is not None:
        if queue_id is not None:
            raise MlflowException.invalid_parameter_value("Pass `queue_id` or `run_id`, not both.")
        for session in labeling_stores._get_labeling_store().get_labeling_sessions(experiment_id):
            if session.mlflow_run_id == run_id:
                return session
        raise MlflowException(
            f"No labeling session for run {run_id!r} was found in experiment {experiment_id!r}.",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
    if queue_id is None:
        raise MlflowException.invalid_parameter_value(
            "Pass `queue_id`, or `run_id` for a labeling session."
        )
    return ReviewQueue.from_dict(_client.call("GET", _queue(experiment_id, queue_id)))


@experimental(version="3.17.1")
def list_review_queues(
    experiment_id: str,
    *,
    filter_string: str | None = None,
    max_results: int | None = None,
    page_token: str | None = None,
) -> PagedList[ReviewQueue]:
    """
    List an experiment's review queues.

    Args:
        experiment_id: The experiment to list.
        filter_string: Optional filter, e.g. ``"queue_type=USER"``.
        max_results: Page size.
        page_token: Continuation token from a previous call.

    Returns:
        A :py:class:`PagedList` of :py:class:`ReviewQueue`.
    """
    resp = _client.call(
        "GET",
        f"{_experiment(experiment_id)}/reviewQueues",
        params={"filter": filter_string, "page_size": max_results, "page_token": page_token},
    )
    return PagedList(
        [ReviewQueue.from_dict(q) for q in resp.get("review_queues", [])],
        resp.get("next_page_token"),
    )


@experimental(version="3.17.1")
@_queues_only
def update_review_queue(
    experiment_id: str,
    queue_id: str,
    *,
    display_name: str | None = None,
    owner: str | None = None,
    question_ids: list[str] | None = None,
) -> ReviewQueue:
    """
    Update a review queue. Only the fields that are passed are changed.

    Labeling sessions can't be renamed or edited this way, so passing a
    :py:class:`mlflow.genai.LabelingSession` raises an error. Migrate it to a review queue
    with :py:func:`migrate_labeling_session` first.

    Args:
        experiment_id: The experiment that owns the queue.
        queue_id: The queue to update.
        display_name: New human-readable name.
        owner: New owner. Requires MANAGE permission on the experiment.
        question_ids: For a ``CUSTOM`` queue, the questions to pin. Replaces the
            current set.

    Returns:
        The updated :py:class:`ReviewQueue`.
    """
    name = _queue(experiment_id, queue_id)
    body: dict[str, Any] = {"name": name}
    mask: list[str] = []
    _set_if_not_none(body, mask, "display_name", display_name)
    _set_if_not_none(body, mask, "owner", owner)
    if question_ids is not None:
        _set_if_not_none(
            body,
            mask,
            "question_names",
            [_question(experiment_id, q) for q in question_ids],
        )
    _require_update(mask)
    resp = _client.call("PATCH", name, json=body, params={"update_mask": ",".join(mask)})
    return ReviewQueue.from_dict(resp)


@overload
def delete_review_queue(experiment_id: str, queue_id: str) -> None: ...


@overload
def delete_review_queue(labeling_session: LabelingSession, /) -> None: ...


@experimental(version="3.17.1")
def delete_review_queue(experiment_id: str | LabelingSession, queue_id: str | None = None) -> None:
    """
    Delete a review queue or a labeling session. Answers already recorded on its items are
    unaffected.

    To delete a :py:class:`mlflow.genai.LabelingSession`, pass the session in place of
    ``experiment_id`` and ``queue_id``. It's deleted with
    :py:func:`mlflow.genai.delete_labeling_session`, as it is today; a review queue it was
    migrated to is left alone.

    Args:
        experiment_id: The experiment that owns the queue, or a labeling session.
        queue_id: The queue to delete. Omit it for a labeling session.
    """
    if isinstance(experiment_id, LabelingSession):
        _reject_queue_id_for_labeling_session("delete_review_queue", queue_id, None)
        delete_labeling_session(experiment_id)
        return
    queue_id = _require(queue_id, "queue_id")
    _client.call("DELETE", _queue(experiment_id, queue_id))


# ---- Members ----
#
# Each member function also accepts a `LabelingSession` in place of `experiment_id` and
# `queue_id`. For a session, it reads and writes the session's assigned users through the
# labeling session SDK, so the session keeps behaving as it does today, including the access
# that SDK grants to assigned users. It never changes the queue a session was migrated to.
# For a queue, reviewers who are added are also granted access, as the review queue UI does,
# unless `grant_access=False`.


def _require(value: Any, name: str) -> Any:
    if value is None:
        raise MlflowException.invalid_parameter_value(f"`{name}` is required.")
    return value


def _unique_users(users: list[str], name: str = "users") -> list[str]:
    if isinstance(users, str):
        raise MlflowException.invalid_parameter_value(
            f"`{name}` must be a list of users, not a string: {users!r}."
        )
    return list(dict.fromkeys(users))


def _reject_queue_id_for_labeling_session(
    function: str, queue_id: Any, keyword: str | None
) -> None:
    # A session has no `queue_id`, so a second positional argument is a misplaced keyword,
    # e.g. `add_review_queue_member(session, "alice@example.com")`.
    if queue_id is not None:
        hint = (
            f" Pass `{keyword}` by keyword: `{function}(session, {keyword}=...)`."
            if keyword
            else ""
        )
        raise MlflowException.invalid_parameter_value(
            f"`{function}` takes no `queue_id` when given a `LabelingSession`.{hint}"
        )


def _current_labeling_session(session: LabelingSession) -> LabelingSession:
    # The caller's object can be out of date, so read the session again before using its users.
    store = labeling_stores._get_labeling_store()
    for current in store.get_labeling_sessions(session.experiment_id):
        if current.labeling_session_id == session.labeling_session_id:
            return current
    raise MlflowException(
        f"Labeling session {session.labeling_session_id!r} was not found in experiment "
        f"{session.experiment_id!r}.",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )


def _add_labeling_session_members(session: LabelingSession, users: list[str]) -> None:
    current = _current_labeling_session(session)
    if new_users := [u for u in users if u not in current.assigned_users]:
        current.set_assigned_users(current.assigned_users + new_users)


def _reject_grant_access_for_labeling_session(function: str, grant_access: bool) -> None:
    if not grant_access:
        raise MlflowException.invalid_parameter_value(
            f"`{function}` can't take `grant_access=False` with a `LabelingSession`: the labeling "
            "session SDK always grants its assigned users access."
        )


def _grant_queue_members(
    experiment_id: str, queue_id: str, users: list[str], *, new_queue: bool = False
) -> None:
    if users:
        _grants.grant_reviewer_access(
            experiment_id, users, queue_id=None if new_queue else queue_id
        )


def _add_queue_member(experiment_id: str, queue_id: str, user: str) -> ReviewQueueMember:
    resp = _client.call("POST", f"{_queue(experiment_id, queue_id)}/members", json={"user": user})
    return ReviewQueueMember.from_dict(resp)


def _add_queue_members(
    experiment_id: str,
    queue_id: str,
    users: list[str],
    *,
    grant_access: bool,
    new_queue: bool = False,
) -> list[ReviewQueueMember]:
    added: list[ReviewQueueMember] = []
    added_users: list[str] = []
    try:
        for user in users:
            try:
                added.append(_add_queue_member(experiment_id, queue_id, user))
            except MlflowException as e:
                raise MlflowException(
                    f"Couldn't add {user!r} to review queue {queue_id!r}. Members added before "
                    f"this one: {added_users}. Error: {e.message}",
                    error_code=ErrorCode.Value(e.error_code),
                ) from e
            added_users.append(user)
    finally:
        # Reviewers who were added get access even if a later one couldn't be added.
        if grant_access:
            _grant_queue_members(experiment_id, queue_id, added_users, new_queue=new_queue)
    return added


def _remove_queue_member(experiment_id: str, queue_id: str, user: str) -> None:
    _client.call(
        "DELETE",
        f"{_queue(experiment_id, queue_id)}/members/{quote(user, safe='@')}",
        params={"parent": _queue(experiment_id, queue_id)},
    )


def _list_queue_members(
    experiment_id: str, queue_id: str, max_results: int | None, page_token: str | None
) -> PagedList[ReviewQueueMember]:
    resp = _client.call(
        "GET",
        f"{_queue(experiment_id, queue_id)}/members",
        params={"page_size": max_results, "page_token": page_token},
    )
    return PagedList(
        [ReviewQueueMember.from_dict(m) for m in resp.get("review_queue_members", [])],
        resp.get("next_page_token"),
    )


def _list_all_queue_members(experiment_id: str, queue_id: str) -> list[ReviewQueueMember]:
    members: list[ReviewQueueMember] = []
    page_token = None
    while True:
        page = _list_queue_members(experiment_id, queue_id, None, page_token)
        members.extend(page)
        if not page.token:
            return members
        page_token = page.token


@overload
def add_review_queue_member(
    experiment_id: str, queue_id: str, user: str, *, grant_access: bool = True
) -> ReviewQueueMember: ...


@overload
def add_review_queue_member(
    labeling_session: LabelingSession, /, *, user: str
) -> ReviewQueueMember: ...


@experimental(version="3.17.1")
def add_review_queue_member(
    experiment_id: str | LabelingSession,
    queue_id: str | None = None,
    user: str | None = None,
    *,
    grant_access: bool = True,
) -> ReviewQueueMember:
    """
    Assign a reviewer to a queue or a labeling session.

    Assigning a reviewer who is already assigned changes nothing.

    Unless ``grant_access=False``, the reviewer is also granted the access they need to review
    the queue, as the review queue UI does:

    - ``CAN_READ`` on the experiment when its traces are stored in Unity Catalog, otherwise
      ``CAN_EDIT``. A reviewer who already has that level or higher is left alone.
    - In Unity Catalog, ``SELECT`` on the experiment's trace spans and logs tables, ``SELECT``
      and ``MODIFY`` on its trace annotation table and on the tables of datasets whose records
      are in the queue, and ``USE CATALOG`` and ``USE SCHEMA`` on the objects above them.

    Grants are made as the caller, so they need ``CAN_MANAGE`` on the experiment and
    ``MANAGE`` on those Unity Catalog objects. A grant that fails is logged as a warning and
    never fails the call. The caller isn't granted anything, and if they can't be identified,
    nobody is.

    To assign a reviewer to a :py:class:`mlflow.genai.LabelingSession`, pass the session in
    place of ``experiment_id`` and ``queue_id``, and pass ``user`` by keyword. The reviewer is
    added to the session's assigned users with
    :py:meth:`mlflow.genai.LabelingSession.set_assigned_users`, which also grants them access
    as it does today. That reads the session's users and then writes them back, so a change
    someone else makes to them at the same moment can be lost.

    .. code-block:: python

        import mlflow
        from mlflow.genai.databricks.review_queues import add_review_queue_member

        add_review_queue_member("123", "rq-1", "alice@example.com")

        session = mlflow.genai.get_labeling_session(run_id="<run-id>")
        add_review_queue_member(session, user="alice@example.com")

    Args:
        experiment_id: The experiment that owns the queue, or a labeling session.
        queue_id: The queue to assign the reviewer to. Omit it for a labeling session.
        user: The reviewer, e.g. an email address.
        grant_access: Whether to grant the reviewer the access they need to review the queue.
            Defaults to ``True``. A labeling session always grants its assigned users access,
            so it can't be ``False`` for one.

    Returns:
        The added :py:class:`ReviewQueueMember`. For a labeling session, only ``user`` is set.
    """
    if isinstance(experiment_id, LabelingSession):
        _reject_queue_id_for_labeling_session("add_review_queue_member", queue_id, "user")
        _reject_grant_access_for_labeling_session("add_review_queue_member", grant_access)
        user = _require(user, "user")
        _add_labeling_session_members(experiment_id, [user])
        return ReviewQueueMember(user=user)
    queue_id = _require(queue_id, "queue_id")
    user = _require(user, "user")
    member = _add_queue_member(experiment_id, queue_id, user)
    if grant_access:
        _grant_queue_members(experiment_id, queue_id, [user])
    return member


@overload
def remove_review_queue_member(experiment_id: str, queue_id: str, user: str) -> None: ...


@overload
def remove_review_queue_member(labeling_session: LabelingSession, /, *, user: str) -> None: ...


@experimental(version="3.17.1")
def remove_review_queue_member(
    experiment_id: str | LabelingSession,
    queue_id: str | None = None,
    user: str | None = None,
) -> None:
    """
    Unassign a reviewer from a queue or a labeling session.

    Unassigning a reviewer who isn't assigned changes nothing. For a queue, this also removes
    the reviewer from the assignees of every item in the queue; items left with no assignees
    go back to the pool.

    To unassign a reviewer from a :py:class:`mlflow.genai.LabelingSession`, pass the session
    in place of ``experiment_id`` and ``queue_id``, and pass ``user`` by keyword. The reviewer
    is removed from the session's assigned users with
    :py:meth:`mlflow.genai.LabelingSession.set_assigned_users`. That reads the session's users
    and then writes them back, so a change someone else makes to them at the same moment can
    be lost.

    Args:
        experiment_id: The experiment that owns the queue, or a labeling session.
        queue_id: The queue to unassign the reviewer from. Omit it for a labeling session.
        user: The reviewer to unassign.
    """
    if isinstance(experiment_id, LabelingSession):
        _reject_queue_id_for_labeling_session("remove_review_queue_member", queue_id, "user")
        user = _require(user, "user")
        current = _current_labeling_session(experiment_id)
        if user in current.assigned_users:
            current.set_assigned_users([u for u in current.assigned_users if u != user])
        return
    _remove_queue_member(experiment_id, _require(queue_id, "queue_id"), _require(user, "user"))


@overload
def list_review_queue_members(
    experiment_id: str,
    queue_id: str,
    *,
    max_results: int | None = None,
    page_token: str | None = None,
) -> PagedList[ReviewQueueMember]: ...


@overload
def list_review_queue_members(
    labeling_session: LabelingSession, /
) -> PagedList[ReviewQueueMember]: ...


@experimental(version="3.17.1")
def list_review_queue_members(
    experiment_id: str | LabelingSession,
    queue_id: str | None = None,
    *,
    max_results: int | None = None,
    page_token: str | None = None,
) -> PagedList[ReviewQueueMember]:
    """
    List the reviewers assigned to a queue or a labeling session.

    To list the reviewers of a :py:class:`mlflow.genai.LabelingSession`, pass the session in
    place of ``experiment_id`` and ``queue_id``. Its assigned users are read again, so the
    result is current even if the session object is not, and they all come back in one page.

    Args:
        experiment_id: The experiment that owns the queue, or a labeling session.
        queue_id: The queue to list. Omit it for a labeling session.
        max_results: Page size. Not used for a labeling session.
        page_token: Continuation token from a previous call. Not used for a labeling session.

    Returns:
        A :py:class:`PagedList` of :py:class:`ReviewQueueMember`. For a labeling session, only
        ``user`` is set.
    """
    if isinstance(experiment_id, LabelingSession):
        _reject_queue_id_for_labeling_session("list_review_queue_members", queue_id, None)
        if max_results is not None or page_token is not None:
            raise MlflowException.invalid_parameter_value(
                "`max_results` and `page_token` apply only to review queues. A labeling "
                "session's members come back in one page."
            )
        current = _current_labeling_session(experiment_id)
        return PagedList([ReviewQueueMember(user=u) for u in current.assigned_users], None)
    return _list_queue_members(
        experiment_id, _require(queue_id, "queue_id"), max_results, page_token
    )


@overload
def add_review_queue_members(
    experiment_id: str, queue_id: str, users: list[str], *, grant_access: bool = True
) -> list[ReviewQueueMember]: ...


@overload
def add_review_queue_members(
    labeling_session: LabelingSession, /, *, users: list[str]
) -> list[ReviewQueueMember]: ...


@experimental(version="3.19.0")
def add_review_queue_members(
    experiment_id: str | LabelingSession,
    queue_id: str | None = None,
    users: list[str] | None = None,
    *,
    grant_access: bool = True,
) -> list[ReviewQueueMember]:
    """
    Assign several reviewers to a queue or a labeling session.

    Reviewers who are already assigned are left as they are. On a queue, reviewers are
    added one at a time, so if one can't be added, the ones before it stay added, and the
    error names them. Unless ``grant_access=False``, the reviewers who were added are also
    granted the access they need to review the queue, as described in
    :py:func:`add_review_queue_member`.

    To assign reviewers to a :py:class:`mlflow.genai.LabelingSession`, pass the session in
    place of ``experiment_id`` and ``queue_id``, and pass ``users`` by keyword. The reviewers
    are added to the session's assigned users in one
    :py:meth:`mlflow.genai.LabelingSession.set_assigned_users` call, which also grants them
    access as it does today. That reads the session's users and then writes them back, so a
    change someone else makes to them at the same moment can be lost.

    .. code-block:: python

        import mlflow
        from mlflow.genai.databricks.review_queues import add_review_queue_members

        add_review_queue_members("123", "rq-1", ["alice@example.com", "bob@example.com"])

        session = mlflow.genai.get_labeling_session(run_id="<run-id>")
        add_review_queue_members(session, users=["alice@example.com", "bob@example.com"])

    Args:
        experiment_id: The experiment that owns the queue, or a labeling session.
        queue_id: The queue to assign the reviewers to. Omit it for a labeling session.
        users: The reviewers, e.g. email addresses.
        grant_access: Whether to grant the reviewers the access they need to review the
            queue, as described in :py:func:`add_review_queue_member`. Defaults to ``True``.
            A labeling session always grants its assigned users access, so it can't be
            ``False`` for one.

    Returns:
        One :py:class:`ReviewQueueMember` per reviewer in ``users``. For a labeling session,
        only ``user`` is set.
    """
    if isinstance(experiment_id, LabelingSession):
        _reject_queue_id_for_labeling_session("add_review_queue_members", queue_id, "users")
        _reject_grant_access_for_labeling_session("add_review_queue_members", grant_access)
        unique_users = _unique_users(_require(users, "users"))
        _add_labeling_session_members(experiment_id, unique_users)
        return [ReviewQueueMember(user=u) for u in unique_users]
    return _add_queue_members(
        experiment_id,
        _require(queue_id, "queue_id"),
        _unique_users(_require(users, "users")),
        grant_access=grant_access,
    )


@overload
def set_review_queue_members(
    experiment_id: str, queue_id: str, users: list[str], *, grant_access: bool = True
) -> list[ReviewQueueMember]: ...


@overload
def set_review_queue_members(
    labeling_session: LabelingSession, /, *, users: list[str]
) -> list[ReviewQueueMember]: ...


@experimental(version="3.19.0")
def set_review_queue_members(
    experiment_id: str | LabelingSession,
    queue_id: str | None = None,
    users: list[str] | None = None,
    *,
    grant_access: bool = True,
) -> list[ReviewQueueMember]:
    """
    Replace the reviewers assigned to a queue or a labeling session.

    On a queue, the current reviewers are listed, those not in ``users`` are unassigned, and
    then the missing ones are assigned. Unassigning first means a full replacement never goes
    over the queue's reviewer limit. The steps aren't atomic: if one fails, the earlier ones
    stay done, and the error names them. Unless ``grant_access=False``, the newly assigned
    reviewers are also granted the access they need to review the queue, as described in
    :py:func:`add_review_queue_member`. Unassigning a reviewer doesn't revoke any access.

    To set the reviewers of a :py:class:`mlflow.genai.LabelingSession`, pass the session in
    place of ``experiment_id`` and ``queue_id``, and pass ``users`` by keyword. This makes one
    :py:meth:`mlflow.genai.LabelingSession.set_assigned_users` call, which also grants the
    reviewers access as it does today.

    .. code-block:: python

        import mlflow
        from mlflow.genai.databricks.review_queues import set_review_queue_members

        set_review_queue_members("123", "rq-1", ["alice@example.com", "bob@example.com"])

        session = mlflow.genai.get_labeling_session(run_id="<run-id>")
        set_review_queue_members(session, users=["alice@example.com", "bob@example.com"])

    Args:
        experiment_id: The experiment that owns the queue, or a labeling session.
        queue_id: The queue whose reviewers to replace. Omit it for a labeling session.
        users: The reviewers the queue or session should have, e.g. email addresses.
        grant_access: Whether to grant the reviewers the access they need to review the
            queue, as described in :py:func:`add_review_queue_member`. Defaults to ``True``.
            A labeling session always grants its assigned users access, so it can't be
            ``False`` for one.

    Returns:
        The reviewers now assigned, as :py:class:`ReviewQueueMember` objects. For a labeling
        session, only ``user`` is set.
    """
    if isinstance(experiment_id, LabelingSession):
        _reject_queue_id_for_labeling_session("set_review_queue_members", queue_id, "users")
        _reject_grant_access_for_labeling_session("set_review_queue_members", grant_access)
        updated = experiment_id.set_assigned_users(_unique_users(_require(users, "users")))
        return [ReviewQueueMember(user=u) for u in updated.assigned_users]

    queue_id = _require(queue_id, "queue_id")
    wanted = _unique_users(_require(users, "users"))
    current = {m.user: m for m in _list_all_queue_members(experiment_id, queue_id)}
    removed: list[str] = []
    added: dict[str, ReviewQueueMember] = {}
    try:
        for user in [u for u in current if u not in wanted]:
            _remove_queue_member(experiment_id, queue_id, user)
            removed.append(user)
        for user in [u for u in wanted if u not in current]:
            added[user] = _add_queue_member(experiment_id, queue_id, user)
    except MlflowException as e:
        raise MlflowException(
            f"Setting the members of review queue {queue_id!r} stopped partway. Removed so far: "
            f"{removed}. Added so far: {list(added)}. Error: {e.message}",
            error_code=ErrorCode.Value(e.error_code),
        ) from e
    finally:
        # Reviewers who were added get access even if a later step failed.
        if grant_access:
            _grant_queue_members(experiment_id, queue_id, list(added))
    return [current[u] if u in current else added[u] for u in wanted]


# ---- Items ----


def _trace_item(trace_id: str) -> dict[str, Any]:
    # Send only the bare trace ID: the server resolves the trace location from the
    # experiment, and including it would make the item distinct from the same trace
    # attached without one (e.g. from the UI).
    _, tid = parse_trace_id_v4(trace_id)
    return {"kind": ItemKind.V4_TRACE.value, "v4_trace": {"trace_id": tid}}


# The server rejects a batch of more items than this.
_MAX_ITEMS_PER_REQUEST = 100


def _to_trace(trace: Any) -> Trace:
    if isinstance(trace, Trace):
        return trace
    if isinstance(trace, str):
        try:
            return Trace.from_json(trace)
        except (MlflowException, ValueError, KeyError, TypeError) as e:
            raise MlflowException.invalid_parameter_value(
                f"Couldn't read a trace from {trace[:80]!r}. `traces` takes `Trace` objects or "
                "their JSON; pass trace IDs with `trace_ids`."
            ) from e
    raise MlflowException.invalid_parameter_value(
        f"`traces` takes `Trace` objects or their JSON, got {type(trace).__name__}."
    )


def _trace_ids_from(
    experiment_id: str, traces: "Iterable[Trace] | Iterable[str] | pd.DataFrame"
) -> list[str]:
    # The inputs `LabelingSession.add_traces` takes. A caller passing a DataFrame has
    # already imported pandas, so there's no need to import it (or require it) here.
    if (pandas := sys.modules.get("pandas")) and isinstance(traces, pandas.DataFrame):
        if "trace" not in traces.columns:
            raise MlflowException.invalid_parameter_value(
                "`traces` must have a 'trace' column, like the result of `mlflow.search_traces()`."
            )
        traces = traces["trace"].to_list()
    parsed = [_to_trace(t) for t in traces]
    _check_trace_experiments(experiment_id, parsed)
    return [t.info.trace_id for t in parsed]


def _check_trace_experiments(experiment_id: str, traces: list[Trace]) -> None:
    # Items carry only the bare trace ID, which the server looks up in the queue's experiment,
    # so a trace from anywhere else would become an item with no trace behind it.
    in_uc = []
    for trace in traces:
        match trace.info.trace_location.type:
            case TraceLocationType.MLFLOW_EXPERIMENT:
                if str(trace.info.experiment_id) != str(experiment_id):
                    raise MlflowException.invalid_parameter_value(
                        f"Trace {trace.info.trace_id!r} is in experiment "
                        f"{trace.info.experiment_id!r}, but a review queue can only hold traces "
                        f"from its own experiment, {experiment_id!r}."
                    )
            case TraceLocationType.UC_SCHEMA | TraceLocationType.UC_TABLE_PREFIX:
                in_uc.append(trace)
            case location_type:
                # Such as an inference table: not where the server looks for the trace.
                raise MlflowException.invalid_parameter_value(
                    f"Trace {trace.info.trace_id!r} isn't stored in an experiment or in Unity "
                    f"Catalog (its location type is {location_type.value}), but a review queue "
                    f"can only hold traces from its own experiment, {experiment_id!r}."
                )
    if not in_uc:
        return
    experiment_location = _experiment_trace_location(experiment_id)
    for trace in in_uc:
        location, _ = parse_trace_id_v4(trace.info.trace_id)
        if location != experiment_location:
            stores = (
                f"which stores its traces in {experiment_location!r}"
                if experiment_location
                else "which doesn't store traces in Unity Catalog"
            )
            raise MlflowException.invalid_parameter_value(
                f"Trace {trace.info.trace_id!r} is stored in {location!r}, but a review queue "
                f"can only hold traces from its own experiment, {experiment_id!r}, {stores}."
            )


def _experiment_trace_location(experiment_id: str) -> str | None:
    """Where the experiment stores its traces in Unity Catalog, if it does."""
    experiment = _client.call_api(
        "GET", "/api/2.0/mlflow/experiments/get", params={"experiment_id": experiment_id}
    ).get("experiment", {})
    tags = {tag.get("key"): tag.get("value") for tag in experiment.get("tags", [])}
    return tags.get(MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH)


def _fetch_trace(trace_id: str) -> Trace | None:
    # Fetch by the ID as given: `mlflow.get_trace` would give a plain ID the Unity Catalog
    # location of the active experiment, which needn't be the experiment the trace is in.
    try:
        return TracingClient().get_trace(trace_id)
    except MlflowException as e:
        if e.error_code in (ErrorCode.Name(NOT_FOUND), ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)):
            return None
        raise


def _dataset_id_from_name(name: str) -> str:
    # A dataset's ID is the ID of its Unity Catalog table, as in `databricks-agents`.
    table = quote(name.replace("`", ""), safe=".")
    return _client.call_api("GET", f"/api/2.1/unity-catalog/tables/{table}")["table_id"]


def _dataset_record_ids(dataset_id: str) -> list[str]:
    record_ids: list[str] = []
    page_token = None
    while True:
        resp = _client.call(
            "GET",
            f"datasets/{quote(dataset_id, safe='')}/records",
            params={"page_token": page_token},
        )
        record_ids += [r["dataset_record_id"] for r in resp.get("dataset_records", [])]
        if not (page_token := resp.get("next_page_token")):
            return record_ids


def _add_labeling_session_items(
    session: LabelingSession,
    trace_ids: list[str] | None,
    traces: "Iterable[Trace] | Iterable[str] | pd.DataFrame | None",
    dataset: str | None,
    dataset_record_ids: list[str] | None,
) -> None:
    if trace_ids:
        # The labeling SDK takes traces, not IDs, so fetch them all before adding any. A plain
        # ID of a trace stored in Unity Catalog is looked up where the session's experiment
        # stores its traces, as a queue's server does.
        plain = {t for t in trace_ids if not t.startswith("tr-") and not parse_trace_id_v4(t)[0]}
        location = _experiment_trace_location(session.experiment_id) if plain else None
        fetched = []
        for trace_id in trace_ids:
            full_id = (
                construct_trace_id_v4(location, trace_id)
                if location and trace_id in plain
                else trace_id
            )
            if (trace := _fetch_trace(full_id)) is None:
                raise MlflowException(
                    f"Trace {trace_id!r} was not found.", error_code=RESOURCE_DOES_NOT_EXIST
                )
            fetched.append(trace)
        session.add_traces(fetched)
    if traces is not None:
        session.add_traces(traces)
    if dataset is not None:
        session.add_dataset(dataset, record_ids=dataset_record_ids)


@overload
def add_review_queue_items(
    experiment_id: str,
    queue_id: str,
    *,
    trace_ids: list[str] | None = None,
    dataset_id: str | None = None,
    dataset_record_ids: list[str] | None = None,
    traces: "Iterable[Trace] | Iterable[str] | pd.DataFrame | None" = None,
    dataset: str | None = None,
    grant_access: bool = True,
    assignees: list[str] | None = None,
) -> list[ReviewQueueItem]: ...


@overload
def add_review_queue_items(
    labeling_session: LabelingSession,
    /,
    *,
    trace_ids: list[str] | None = None,
    traces: "Iterable[Trace] | Iterable[str] | pd.DataFrame | None" = None,
    dataset: str | None = None,
    dataset_record_ids: list[str] | None = None,
) -> None: ...


@experimental(version="3.17.1")
def add_review_queue_items(
    experiment_id: str | LabelingSession,
    queue_id: str | None = None,
    *,
    trace_ids: list[str] | None = None,
    dataset_id: str | None = None,
    dataset_record_ids: list[str] | None = None,
    traces: "Iterable[Trace] | Iterable[str] | pd.DataFrame | None" = None,
    dataset: str | None = None,
    grant_access: bool = True,
    assignees: list[str] | None = None,
) -> list[ReviewQueueItem] | None:
    """
    Attach traces and/or dataset records to a queue or a labeling session.

    Idempotent per item: re-attaching an item keeps its existing status, and adds
    ``assignees`` to the ones it already has.

    Items are sent in batches of 100, the most the server accepts at once. For each batch,
    the server checks that every assignee is a member of the queue and that the batch's items
    stay within their assignee limit, but a later batch, or a re-attached item whose existing
    and new assignees together go over the limit, can still fail after earlier items are
    attached. Other failures, such as a concurrent change or a transient error, can also
    leave some items attached; attaching the same items again is safe. The server caps how
    many items a queue holds.

    Unless ``grant_access=False``, the queue's reviewers are also granted the access they need
    to review the new items, as the review queue UI does:

    - Traces added to a ``USER`` queue: its owner gets ``CAN_EDIT`` on the experiment, or
      ``CAN_READ`` when the traces are stored in Unity Catalog. They also get ``SELECT`` on the
      trace spans and logs tables and ``SELECT`` and ``MODIFY`` on the trace annotation table,
      unless the server reports they can already write their answers. A ``CUSTOM`` queue's
      members got the trace tables when they joined, so its traces need no grant.
    - Dataset records: the ``USER`` queue's owner, or every member of a ``CUSTOM`` queue, gets
      ``CAN_READ`` on the experiment and ``SELECT`` and ``MODIFY`` on the dataset's table.

    Grants are made as the caller and are best-effort, as described in
    :py:func:`add_review_queue_member`: a grant that fails is logged as a warning and never
    fails the call.

    To add items to a :py:class:`mlflow.genai.LabelingSession`, pass the session in place of
    ``experiment_id`` and ``queue_id``, with the other arguments by keyword. They're added
    with the session's own methods, as they are today:
    :py:meth:`mlflow.genai.LabelingSession.add_traces` for ``traces``, which also copies
    traces from other experiments into the session's experiment, and for ``trace_ids``, whose
    traces are fetched first; and :py:meth:`mlflow.genai.LabelingSession.add_dataset` for
    ``dataset``, which also grants the session's assigned users ``SELECT`` on it. A session
    takes datasets by name only, not ``dataset_id``. The labeling backend doesn't return the
    items it adds, so for a session this returns ``None``. A session grants access its own
    way, so ``grant_access=False`` can't be passed with one.

    .. code-block:: python

        import mlflow
        from mlflow.genai.databricks.review_queues import add_review_queue_items

        add_review_queue_items("123", "rq-1", traces=mlflow.search_traces(max_results=10))
        add_review_queue_items("123", "rq-1", dataset="catalog.schema.eval_set")

        session = mlflow.genai.get_labeling_session(run_id="<run-id>")
        add_review_queue_items(session, dataset="catalog.schema.eval_set")

    Args:
        experiment_id: The experiment that owns the queue, or a labeling session.
        queue_id: The queue to attach to. Omit it for a labeling session.
        trace_ids: Trace IDs to attach, either ``tr-<id>`` or, for traces stored in
            Unity Catalog, ``trace:/<location>/<id>``. Combines with ``traces`` and with
            dataset records.
        dataset_id: Unity Catalog table ID of the dataset that owns ``dataset_record_ids``.
            It only says which dataset the records are in: without ``dataset_record_ids`` it
            attaches nothing. To attach every record in a dataset, pass its name with
            ``dataset`` instead. Can't be combined with ``dataset``, and a labeling session
            doesn't take it.
        dataset_record_ids: Dataset record IDs to attach. Requires ``dataset_id`` or
            ``dataset``.
        traces: Traces to attach, as :py:class:`mlflow.entities.Trace` objects, their JSON,
            or a pandas DataFrame with a ``trace`` column such as the result of
            :py:func:`mlflow.search_traces`. The same inputs as
            :py:meth:`mlflow.genai.LabelingSession.add_traces`. Each must be from the queue's
            experiment. Combines with ``trace_ids`` and with dataset records.
        dataset: The name of a dataset, i.e. its Unity Catalog table, in place of
            ``dataset_id``. Without ``dataset_record_ids``, every record in it is attached,
            as :py:meth:`mlflow.genai.LabelingSession.add_dataset` does. Can't be combined
            with ``dataset_id``.
        grant_access: Whether to grant the queue's reviewers the access they need to review
            the new items. Defaults to ``True``.
        assignees: Queue members to assign every attached item to, e.g.
            ``["alice@example.com"]``. Each must already be a member of the queue. An item
            can have up to 5 assignees by default; the limit is configurable per workspace,
            up to 8. Only ``CUSTOM`` queues take assignees, and a labeling session can't.
            Without them, new items are pool items that any member can review.

    Returns:
        The resulting list of :py:class:`ReviewQueueItem`, or ``None`` for a labeling
        session.
    """
    if isinstance(experiment_id, LabelingSession):
        _reject_queue_id_for_labeling_session("add_review_queue_items", queue_id, None)
        _reject_grant_access_for_labeling_session("add_review_queue_items", grant_access)
        if assignees is not None and _unique_users(assignees, "assignees"):
            raise MlflowException.invalid_parameter_value(
                "A `LabelingSession` can't take `assignees`: only review queues have per-item "
                "assignees."
            )
        if dataset_id is not None:
            raise MlflowException.invalid_parameter_value(
                "A `LabelingSession` takes datasets by name: pass `dataset` instead of "
                "`dataset_id`."
            )
        if dataset_record_ids and dataset is None:
            raise MlflowException.invalid_parameter_value(
                "`dataset` is required when `dataset_record_ids` is set."
            )
        if not trace_ids and traces is None and dataset is None:
            raise MlflowException.invalid_parameter_value(
                "Specify `trace_ids`, `traces` or `dataset`."
            )
        _add_labeling_session_items(experiment_id, trace_ids, traces, dataset, dataset_record_ids)
        return None
    queue_id = _require(queue_id, "queue_id")
    if dataset is not None and dataset_id is not None:
        raise MlflowException.invalid_parameter_value(
            "Pass the dataset by `dataset_id` or by name with `dataset`, not both."
        )
    if dataset_record_ids and dataset_id is None and dataset is None:
        raise MlflowException.invalid_parameter_value(
            "`dataset_id` is required when `dataset_record_ids` is set. Pass the dataset's "
            "table ID, or its name with `dataset`."
        )
    items = [_trace_item(t) for t in trace_ids or []]
    if traces is not None:
        items += [_trace_item(t) for t in _trace_ids_from(experiment_id, traces)]
    if dataset is not None:
        dataset_id = _dataset_id_from_name(dataset)
        if dataset_record_ids is None:
            dataset_record_ids = _dataset_record_ids(dataset_id)
    items += [
        {
            "kind": ItemKind.DATASET_RECORD.value,
            "dataset_record": {"dataset_id": dataset_id, "dataset_record_id": r},
        }
        for r in dataset_record_ids or []
    ]
    # The same item twice would count twice against the queue's item cap.
    items = list({json.dumps(i, sort_keys=True): i for i in items}.values())
    if not items:
        if dataset is not None:
            raise MlflowException.invalid_parameter_value(f"Dataset {dataset!r} has no records.")
        raise MlflowException.invalid_parameter_value(
            "Specify `trace_ids` and/or `dataset_record_ids`, or `traces` or `dataset`."
        )
    if assignees is not None and (unique_assignees := _unique_users(assignees, "assignees")):
        items = [{**i, "assignees": unique_assignees} for i in items]
    parent = _queue(experiment_id, queue_id)
    added: list[ReviewQueueItem] = []
    attached: list[dict[str, Any]] = []
    access: list[str | None] = []
    try:
        for start in range(0, len(items), _MAX_ITEMS_PER_REQUEST):
            batch = items[start : start + _MAX_ITEMS_PER_REQUEST]
            try:
                resp = _client.call(
                    "POST",
                    f"{parent}/items:batchCreate",
                    json={"requests": [{"parent": parent, "review_queue_item": i} for i in batch]},
                )
            except MlflowException as e:
                if len(items) == 1:
                    raise
                # A failure inside a batch can come after some of its items, as well as every
                # earlier batch's, are attached.
                raise MlflowException(
                    f"Couldn't attach all {len(items)} items to review queue {queue_id!r}; some "
                    f"may already be attached. Attaching the same items again is safe. "
                    f"Error: {e.message}",
                    error_code=ErrorCode.Value(e.error_code),
                ) from e
            attached += batch
            access.append(resp.get("assignee_asset_access"))
            added += [ReviewQueueItem.from_dict(i) for i in resp.get("review_queue_items", [])]
    finally:
        # Reviewers get access to the items that were attached, even if a later batch failed.
        if grant_access and attached:
            _grant_item_access(experiment_id, queue_id, attached, access)
    return added


def _grant_item_access(
    experiment_id: str, queue_id: str, items: list[dict[str, Any]], access: list[str | None]
) -> None:
    _grants.grant_item_access(
        experiment_id,
        queue_id,
        trace_ids=[
            i["v4_trace"]["trace_id"] for i in items if i["kind"] == ItemKind.V4_TRACE.value
        ],
        dataset_ids=list(
            dict.fromkeys(
                i["dataset_record"]["dataset_id"]
                for i in items
                if i["kind"] == ItemKind.DATASET_RECORD.value
            )
        ),
        # The server reports, per batch, whether the reviewers can already write answers to
        # everything in it.
        trace_tables_held=all(a == "ASSIGNEE_ASSET_ACCESS_HAS_ACCESS" for a in access),
    )


@experimental(version="3.17.1")
@_queues_only
def remove_review_queue_items(experiment_id: str, queue_id: str, item_ids: list[str]) -> None:
    """
    Detach items from a queue. Items that are not attached are ignored.

    Labeling sessions have no equivalent, so passing a
    :py:class:`mlflow.genai.LabelingSession` raises an error. Migrate it to a review queue
    with :py:func:`migrate_labeling_session` first.

    Args:
        experiment_id: The experiment that owns the queue.
        queue_id: The queue to detach from.
        item_ids: The item IDs (``ReviewQueueItem.item_id``) to detach.
    """
    parent = _queue(experiment_id, queue_id)
    _client.call(
        "POST",
        f"{parent}/items:batchDelete",
        json={"names": [f"{parent}/items/{i}" for i in item_ids]},
    )


@experimental(version="3.17.1")
@_queues_only
def list_review_queue_items(
    experiment_id: str,
    queue_id: str,
    *,
    status: ReviewStatus | Literal["PENDING", "COMPLETE", "DECLINED"] | None = None,
    max_results: int | None = None,
    page_token: str | None = None,
    assignee: str | None = None,
    unassigned: bool | None = None,
) -> PagedList[ReviewQueueItem]:
    """
    List a queue's items.

    ``status``, ``assignee`` and ``unassigned`` are separate filters; pass at most one.

    Labeling sessions have no equivalent, so passing a
    :py:class:`mlflow.genai.LabelingSession` raises an error. Migrate it to a review queue
    with :py:func:`migrate_labeling_session` first.

    Args:
        experiment_id: The experiment that owns the queue.
        queue_id: The queue to list.
        status: Optional status filter.
        max_results: Page size.
        page_token: Continuation token from a previous call. Reuse the same filter.
        assignee: List only the items assigned to this user, e.g. ``"alice@example.com"``.
        unassigned: If ``True``, list only pool items, which have no assignees.

    Returns:
        A :py:class:`PagedList` of :py:class:`ReviewQueueItem`.
    """
    if unassigned is False:
        raise MlflowException.invalid_parameter_value(
            "`unassigned=False` isn't supported. Pass `unassigned=True` to list pool items, or "
            "`assignee` to list one user's items."
        )
    filters = []
    if status is not None:
        filters.append(f"status={ReviewStatus(status).value}")
    if assignee is not None:
        if not assignee:
            raise MlflowException.invalid_parameter_value(
                "`assignee` can't be empty. Pass `unassigned=True` to list pool items."
            )
        if '"' in assignee:
            raise MlflowException.invalid_parameter_value(
                f"`assignee` can't contain a double quote: {assignee!r}."
            )
        filters.append(f'assignee="{assignee}"')
    if unassigned:
        filters.append("unassigned=true")
    if len(filters) > 1:
        raise MlflowException.invalid_parameter_value(
            "Pass at most one of `status`, `assignee` and `unassigned`: the server takes one "
            "filter at a time. To combine them, filter the results, e.g. by `item.status`."
        )
    resp = _client.call(
        "GET",
        f"{_queue(experiment_id, queue_id)}/items",
        params={
            "filter": filters[0] if filters else None,
            "page_size": max_results,
            "page_token": page_token,
        },
    )
    return PagedList(
        [ReviewQueueItem.from_dict(i) for i in resp.get("review_queue_items", [])],
        resp.get("next_page_token"),
    )


@experimental(version="3.17.1")
@_queues_only
def set_review_queue_item_status(
    experiment_id: str,
    queue_id: str,
    item_id: str,
    status: ReviewStatus | Literal["PENDING", "COMPLETE", "DECLINED"],
) -> ReviewQueueItem:
    """
    Set an item's review status.

    Labeling sessions have no equivalent, so passing a
    :py:class:`mlflow.genai.LabelingSession` raises an error. Migrate it to a review queue
    with :py:func:`migrate_labeling_session` first.

    ``completed_by`` is recorded by the server from the caller when moving to
    ``COMPLETE`` or ``DECLINED``, and cleared when moving back to ``PENDING``.

    If the item has assignees, only they and users with ``CAN_EDIT`` on the experiment can
    set its status; anyone else gets ``PERMISSION_DENIED``. Any member can set the status of
    a pool item, which has no assignees.

    Args:
        experiment_id: The experiment that owns the queue.
        queue_id: The queue that contains the item.
        item_id: The item to update.
        status: ``"PENDING"``, ``"COMPLETE"``, or ``"DECLINED"``.

    Returns:
        The updated :py:class:`ReviewQueueItem`.
    """
    name = f"{_queue(experiment_id, queue_id)}/items/{item_id}"
    resp = _client.call(
        "PATCH",
        name,
        json={"name": name, "status": ReviewStatus(status).value},
        params={"update_mask": "status"},
    )
    return ReviewQueueItem.from_dict(resp)


# ---- Item assignees ----

# The server rejects a batch-modify call whose distinct item names plus distinct added
# assignees exceed this; removing assignees counts only the item names.
_MAX_ASSIGNEE_BATCH_ENTRIES = 100
# The server already retries assignee writes that conflict with a concurrent write, such as a
# reviewer setting an item's status, so an ABORTED that reaches the client is rare. The REST
# client doesn't retry it, and every assignee call can be repeated safely, so retry a few times.
_ABORTED_RETRIES = 3
_ABORTED_BACKOFF_SECONDS = 1.0


def _call_retrying_aborted(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    for attempt in range(_ABORTED_RETRIES + 1):
        try:
            return _client.call(method, path, **kwargs)
        except MlflowException as e:
            if e.error_code != ErrorCode.Name(ABORTED) or attempt == _ABORTED_RETRIES:
                raise
            time.sleep(_ABORTED_BACKOFF_SECONDS * 2**attempt)


def _unique_item_ids(item_ids: list[str]) -> list[str]:
    if isinstance(item_ids, str):
        raise MlflowException.invalid_parameter_value(
            f"`item_ids` must be a list of item IDs, not a string: {item_ids!r}."
        )
    return list(dict.fromkeys(item_ids))


def _modify_item_assignees(
    experiment_id: str,
    queue_id: str,
    item_ids: list[str],
    assignees: list[str],
    *,
    add: bool,
) -> list[ReviewQueueItem]:
    item_ids = _unique_item_ids(item_ids)
    assignees = _unique_users(assignees, "assignees")
    if not assignees:
        raise MlflowException.invalid_parameter_value("`assignees` must not be empty.")
    if not item_ids:
        return []
    if add:
        if len(assignees) >= _MAX_ASSIGNEE_BATCH_ENTRIES:
            raise MlflowException.invalid_parameter_value(
                f"Can't add {len(assignees)} assignees at once: an item can have 5 by default "
                f"and never more than 8, and a call can add fewer than "
                f"{_MAX_ASSIGNEE_BATCH_ENTRIES}."
            )
        batch_size = _MAX_ASSIGNEE_BATCH_ENTRIES - len(assignees)
    else:
        batch_size = _MAX_ASSIGNEE_BATCH_ENTRIES
    parent = _queue(experiment_id, queue_id)
    field = "add_assignees" if add else "remove_assignees"
    updated: list[ReviewQueueItem] = []
    for start in range(0, len(item_ids), batch_size):
        batch = item_ids[start : start + batch_size]
        try:
            resp = _call_retrying_aborted(
                "POST",
                f"{parent}/items:batchModifyAssignees",
                json={"names": [f"{parent}/items/{i}" for i in batch], field: assignees},
            )
        except MlflowException as e:
            if start == 0:
                raise
            # The earlier batches are confirmed. This batch may still have been applied if the
            # error came after the server committed it, for example a lost response.
            verb = "Added assignees to" if add else "Removed assignees from"
            raise MlflowException(
                f"{verb} {start} of {len(item_ids)} items in review queue {queue_id!r} before "
                f"a request failed; the failed request may also have been applied. Repeating "
                f"the call is safe. Error: {e.message}",
                error_code=ErrorCode.Value(e.error_code),
            ) from e
        updated += [ReviewQueueItem.from_dict(i) for i in resp.get("review_queue_items", [])]
    return updated


@experimental(version="3.19.0")
@_queues_only
def set_review_queue_item_assignees(
    experiment_id: str, queue_id: str, item_id: str, assignees: list[str]
) -> ReviewQueueItem:
    """
    Replace the assignees of one item in a ``CUSTOM`` queue.

    An empty list returns the item to the pool, where any member of the queue can review it.
    Requires ``CAN_EDIT`` on the experiment.

    Labeling sessions have no equivalent, so passing a
    :py:class:`mlflow.genai.LabelingSession` raises an error. Migrate it to a review queue
    with :py:func:`migrate_labeling_session` first.

    Setting the same assignees again changes nothing, so repeating the call is safe. If
    someone else changes the item's assignees at the same time, the last change wins; use
    :py:func:`add_review_queue_item_assignees` and
    :py:func:`remove_review_queue_item_assignees` to change them without replacing them.

    Args:
        experiment_id: The experiment that owns the queue.
        queue_id: The queue that contains the item.
        item_id: The item to update.
        assignees: The item's new assignees, e.g. ``["alice@example.com"]``. Each must be a
            member of the queue. An item can have up to 5 assignees by default; the limit
            is configurable per workspace, up to 8.

    Returns:
        The updated :py:class:`ReviewQueueItem`.
    """
    name = f"{_queue(experiment_id, queue_id)}/items/{item_id}"
    resp = _call_retrying_aborted(
        "PATCH",
        name,
        json={"name": name, "assignees": _unique_users(assignees, "assignees")},
        params={"update_mask": "assignees"},
    )
    return ReviewQueueItem.from_dict(resp)


@experimental(version="3.19.0")
@_queues_only
def add_review_queue_item_assignees(
    experiment_id: str, queue_id: str, item_ids: list[str], assignees: list[str]
) -> list[ReviewQueueItem]:
    """
    Assign items in a ``CUSTOM`` queue to more reviewers, keeping their other assignees.

    Assigning an item to someone it's already assigned to changes nothing, so repeating the
    call is safe. Requires ``CAN_EDIT`` on the experiment.

    Labeling sessions have no equivalent, so passing a
    :py:class:`mlflow.genai.LabelingSession` raises an error. Migrate it to a review queue
    with :py:func:`migrate_labeling_session` first.

    Each call to the server updates up to 100 items and assignees together, all or nothing,
    so items are sent in batches of 100 minus the number of assignees. If a later batch fails,
    the error says how many items were confirmed as updated.

    .. code-block:: python

        from mlflow.genai.databricks.review_queues import (
            add_review_queue_item_assignees,
            list_review_queue_items,
        )

        pool = list_review_queue_items("123", "rq-1", unassigned=True)
        add_review_queue_item_assignees(
            "123", "rq-1", [i.item_id for i in pool], ["alice@example.com"]
        )

    Args:
        experiment_id: The experiment that owns the queue.
        queue_id: The queue that contains the items.
        item_ids: The items (``ReviewQueueItem.item_id``) to assign.
        assignees: The reviewers to assign them to. Each must be a member of the queue. An
            item can have up to 5 assignees by default; the limit is configurable per
            workspace, up to 8.

    Returns:
        The updated list of :py:class:`ReviewQueueItem`.
    """
    return _modify_item_assignees(experiment_id, queue_id, item_ids, assignees, add=True)


@experimental(version="3.19.0")
@_queues_only
def remove_review_queue_item_assignees(
    experiment_id: str, queue_id: str, item_ids: list[str], assignees: list[str]
) -> list[ReviewQueueItem]:
    """
    Unassign reviewers from items in a ``CUSTOM`` queue, keeping the items' other assignees.

    Items left with no assignees go back to the pool, where any member of the queue can
    review them. Removing an assignee an item doesn't have changes nothing, so repeating the
    call is safe. Requires ``CAN_EDIT`` on the experiment.

    Labeling sessions have no equivalent, so passing a
    :py:class:`mlflow.genai.LabelingSession` raises an error. Migrate it to a review queue
    with :py:func:`migrate_labeling_session` first.

    Items are sent in batches of 100, each updated all or nothing. If a later batch fails,
    the error says how many items were confirmed as updated.

    Args:
        experiment_id: The experiment that owns the queue.
        queue_id: The queue that contains the items.
        item_ids: The items (``ReviewQueueItem.item_id``) to unassign.
        assignees: The reviewers to unassign from them.

    Returns:
        The updated list of :py:class:`ReviewQueueItem`.
    """
    return _modify_item_assignees(experiment_id, queue_id, item_ids, assignees, add=False)


_ASSIGNMENT_STRATEGIES = ("ROUND_ROBIN", "LEAST_ASSIGNED")


@experimental(version="3.19.0")
@_queues_only
def assign_review_queue_items(
    experiment_id: str,
    queue_id: str,
    *,
    strategy: Literal["ROUND_ROBIN", "LEAST_ASSIGNED"],
    assignees_per_item: int,
    candidates: list[str] | None = None,
    item_ids: list[str] | None = None,
    validate_only: bool = False,
) -> list[ReviewQueueItem]:
    """
    Assign the unassigned items of a ``CUSTOM`` queue to reviewers picked by a strategy.

    The server picks the reviewers. It considers only ``PENDING`` items with no assignees and
    never removes an assignee; named items that are assigned or not ``PENDING`` are skipped.
    If no items are eligible, the call returns an empty list.

    - ``ROUND_ROBIN`` splits the items evenly across the candidates: each gets an even share
      whatever their load, and the extra items in an uneven split go to the candidates with
      the fewest pending items (ties go by user ID).
    - ``LEAST_ASSIGNED`` assigns each item to the ``assignees_per_item`` candidates who have
      the fewest pending items.

    Labeling sessions have no equivalent, so passing a
    :py:class:`mlflow.genai.LabelingSession` raises an error. Migrate it to a review queue
    with :py:func:`migrate_labeling_session` first.

    The server writes the picks in transactions of up to about 95 items, so a failure can
    leave earlier items assigned. Repeating the call is safe: it assigns only the items that
    are still unassigned. For the same reason, if a request is retried after a conflicting
    concurrent write, the returned list can leave out items the first attempt assigned; use
    :py:func:`list_review_queue_items` with ``assignee`` for the queue's current
    assignments. Requires ``CAN_EDIT`` on the experiment.

    With ``validate_only=True``, the picks are returned without being written. Picks are
    deterministic, so a real call on an unchanged queue makes the same picks; if the queue
    changed in between, the server picks again. Each request is previewed on its own, so
    with more than 100 ``item_ids``, the preview of each batch of 100 doesn't account for the
    picks in the other batches.

    .. code-block:: python

        from mlflow.genai.databricks.review_queues import assign_review_queue_items

        preview = assign_review_queue_items(
            "123", "rq-1", strategy="LEAST_ASSIGNED", assignees_per_item=2, validate_only=True
        )
        for item in preview:
            print(item.item_id, item.assignees)

        assign_review_queue_items("123", "rq-1", strategy="LEAST_ASSIGNED", assignees_per_item=2)

    Args:
        experiment_id: The experiment that owns the queue.
        queue_id: The queue that contains the items.
        strategy: How to pick reviewers: ``"ROUND_ROBIN"`` or ``"LEAST_ASSIGNED"``.
        assignees_per_item: How many reviewers to assign to each item. Must be at least 1
            and at most the number of candidates and the queue's limit per item, which is 5
            by default and configurable per workspace, up to 8.
        candidates: The reviewers to pick from, e.g. ``["alice@example.com"]``, sent as
            given. Each must be a member of the queue. Omit to pick from every member of the
            queue.
        item_ids: The items (``ReviewQueueItem.item_id``) to consider, sent in batches of
            100. Omit to consider every unassigned ``PENDING`` item in the queue.
        validate_only: If ``True``, return the picks without assigning anything.

    Returns:
        The assigned items, or with ``validate_only=True`` the items that would be assigned,
        as a list of :py:class:`ReviewQueueItem` in the order they were assigned.
    """
    if strategy not in _ASSIGNMENT_STRATEGIES:
        raise MlflowException.invalid_parameter_value(
            f"`strategy` must be one of {list(_ASSIGNMENT_STRATEGIES)}, got {strategy!r}."
        )
    if assignees_per_item < 1:
        raise MlflowException.invalid_parameter_value(
            f"`assignees_per_item` must be at least 1, got {assignees_per_item}."
        )
    body: dict[str, Any] = {
        "strategy": {"type": strategy, "assignees_per_item": assignees_per_item}
    }
    if candidates is not None:
        if not (candidates := _unique_users(candidates, "candidates")):
            raise MlflowException.invalid_parameter_value(
                "`candidates` must not be empty. Omit it to pick from every member of the queue."
            )
        body["strategy"]["candidates"] = candidates
    if validate_only:
        body["validate_only"] = True
    parent = _queue(experiment_id, queue_id)
    path = f"{parent}/items:assign"
    if item_ids is None:
        resp = _call_retrying_aborted("POST", path, json=body)
        return [ReviewQueueItem.from_dict(i) for i in resp.get("review_queue_items", [])]

    item_ids = _unique_item_ids(item_ids)
    assigned: list[ReviewQueueItem] = []
    for start in range(0, len(item_ids), _MAX_ITEMS_PER_REQUEST):
        batch = item_ids[start : start + _MAX_ITEMS_PER_REQUEST]
        try:
            resp = _call_retrying_aborted(
                "POST", path, json={**body, "names": [f"{parent}/items/{i}" for i in batch]}
            )
        except MlflowException as e:
            if start == 0:
                raise
            progress = (
                f"Previewed {len(assigned)} of {len(item_ids)} items in review queue "
                f"{queue_id!r} before a request failed; nothing was assigned"
                if validate_only
                else f"Assigned {len(assigned)} of {len(item_ids)} items in review queue "
                f"{queue_id!r} before a request failed, which may also have assigned some"
            )
            raise MlflowException(
                f"{progress}; repeating the call is safe. Error: {e.message}",
                error_code=ErrorCode.Value(e.error_code),
            ) from e
        assigned += [ReviewQueueItem.from_dict(i) for i in resp.get("review_queue_items", [])]
    return assigned


@experimental(version="3.17.1")
@_queues_only
def resolve_effective_review_questions(
    experiment_id: str,
    queue_id: str,
    *,
    item_kind: ItemKind | Literal["V4_TRACE", "DATASET_RECORD"] | None = None,
) -> list[ReviewQuestion]:
    """
    Return the questions reviewers answer in a queue.

    A labeling session refers to its label schemas by name, in
    :py:attr:`mlflow.genai.LabelingSession.label_schemas`, so passing a session raises an
    error. Migrate it to a review queue with :py:func:`migrate_labeling_session` first.

    A ``USER`` queue uses all of the experiment's questions; a ``CUSTOM`` queue uses its
    pinned questions.

    Args:
        experiment_id: The experiment that owns the queue.
        queue_id: The queue to resolve.
        item_kind: Optional item kind. Narrows the result to questions that apply to
            that kind of item.

    Returns:
        A list of :py:class:`ReviewQuestion`.
    """
    resp = _client.call(
        "GET",
        f"{_queue(experiment_id, queue_id)}/effectiveQuestions:resolve",
        params={"item_kind": ItemKind(item_kind).value if item_kind is not None else None},
    )
    return [ReviewQuestion.from_dict(q) for q in resp.get("review_questions", [])]


# ---- Syncing to a dataset ----


def _queue_trace_ids(experiment_id: str, queue_id: str) -> tuple[list[str], int]:
    """The full IDs of the queue's traces, and how many dataset records it holds."""
    trace_ids: list[str] = []
    record_count = 0
    page_token = None
    while True:
        page = list_review_queue_items(experiment_id, queue_id, page_token=page_token)
        for item in page:
            if item.kind == ItemKind.DATASET_RECORD:
                record_count += 1
            elif item.trace_id:
                trace_ids.append(item.trace_id)
        if not (page_token := page.token):
            break
    # Items hold bare trace IDs; a trace stored in Unity Catalog is fetched by its full ID.
    if any(not t.startswith("tr-") for t in trace_ids):
        if location := _experiment_trace_location(experiment_id):
            trace_ids = [t if t.startswith("tr-") else f"trace:/{location}/{t}" for t in trace_ids]
    return trace_ids, record_count


def _trace_inputs(trace: Trace) -> Any:
    request = trace.data.request or "{}"
    try:
        inputs = json.loads(request)
    except ValueError:
        # Keep the raw request rather than fail the whole sync over one trace.
        return request
    # A trace stored in Unity Catalog comes back with its inputs JSON-encoded twice. Elsewhere,
    # a string is the trace's real input, even when it looks like JSON.
    if isinstance(inputs, str) and trace.info.trace_location.type in (
        TraceLocationType.UC_SCHEMA,
        TraceLocationType.UC_TABLE_PREFIX,
    ):
        try:
            inputs = json.loads(inputs)
        except ValueError:
            pass
    return inputs


def _dataset_record(trace: Trace) -> dict[str, Any]:
    # The trace's request as the inputs and its creator as the source, as `LabelingSession.sync`
    # does. Its tags, and the newest expectation of each name, as the review queue UI's "Add to
    # evaluation dataset" does.
    record: dict[str, Any] = {"inputs": _trace_inputs(trace), "trace": trace}
    user = trace.info.trace_metadata.get("reviewApp.userName") or trace.info.tags.get(MLFLOW_USER)
    if user:
        record["source_id"] = user
        record["source_type"] = "HUMAN"
    if trace.info.tags:
        record["tags"] = dict(trace.info.tags)
    expectations: dict[str, Any] = {}
    newest_first = sorted(
        (a for a in trace.info.assessments if a.expectation),
        key=lambda a: a.last_update_time_ms or 0,
        reverse=True,
    )
    for assessment in newest_first:
        expectations.setdefault(assessment.name, assessment.expectation.value)
    if expectations:
        record["expectations"] = expectations
    return record


@overload
def sync_review_queue_to_dataset(experiment_id: str, queue_id: str, dataset_name: str) -> None: ...


@overload
def sync_review_queue_to_dataset(
    labeling_session: LabelingSession, /, *, dataset_name: str
) -> None: ...


@experimental(version="3.19.0")
def sync_review_queue_to_dataset(
    experiment_id: str | LabelingSession,
    queue_id: str | None = None,
    dataset_name: str | None = None,
) -> None:
    """
    Copy every trace in a queue, with the expectations reviewers recorded on it, into an
    evaluation dataset.

    Every trace in the queue becomes a record, whatever its review status: its request as the
    inputs, the expectations on the trace, if any, its tags, and the trace's creator as the
    source. If a trace has more than one expectation with the same name, the most recently
    updated one is used. A trace nobody has reviewed yet becomes a record without expectations.
    The dataset merges records with the same inputs. Dataset records in the queue are skipped,
    since reviewers' answers on them are already saved in their dataset; the review queue UI's
    "Add to evaluation dataset" skips them too.

    To sync a :py:class:`mlflow.genai.LabelingSession`, pass the session in place of
    ``experiment_id`` and ``queue_id``, and pass ``dataset_name`` by keyword. It's synced with
    :py:meth:`mlflow.genai.LabelingSession.sync`, as it is today, which copies only the traces
    the Review App recorded on the session's items, so it can copy fewer items than a queue
    sync does.

    .. code-block:: python

        import mlflow
        from mlflow.genai.databricks.review_queues import sync_review_queue_to_dataset

        sync_review_queue_to_dataset("123", "rq-1", "catalog.schema.eval_set")

        session = mlflow.genai.get_labeling_session(run_id="<run-id>")
        sync_review_queue_to_dataset(session, dataset_name="catalog.schema.eval_set")

    Args:
        experiment_id: The experiment that owns the queue, or a labeling session.
        queue_id: The queue to sync. Omit it for a labeling session.
        dataset_name: The name of the evaluation dataset, i.e. its Unity Catalog table.
    """
    if isinstance(experiment_id, LabelingSession):
        _reject_queue_id_for_labeling_session(
            "sync_review_queue_to_dataset", queue_id, "dataset_name"
        )
        experiment_id.sync(_require(dataset_name, "dataset_name"))
        return
    queue_id = _require(queue_id, "queue_id")
    dataset_name = _require(dataset_name, "dataset_name")
    trace_ids, record_count = _queue_trace_ids(experiment_id, queue_id)
    if record_count:
        _logger.info(
            "Skipped %d dataset records in review queue %r: reviewers' answers on them are "
            "already saved in their dataset.",
            record_count,
            queue_id,
        )
    records = []
    for trace_id in trace_ids:
        if (trace := _fetch_trace(trace_id)) is None:
            _logger.warning("Trace %r in review queue %r wasn't found.", trace_id, queue_id)
            continue
        records.append(_dataset_record(trace))
    if not records:
        _logger.info("Review queue %r has no traces to sync to %r.", queue_id, dataset_name)
        return
    get_dataset(name=dataset_name).merge_records(records)


# ---- Labeling session migration ----


def _call_migrate_labeling_session(
    experiment_id: str, labeling_session_id: str, *, dry_run: bool, plan_token: str | None
) -> LabelingSessionMigrationResult:
    body: dict[str, Any] = {"labeling_session_id": labeling_session_id, "dry_run": dry_run}
    if plan_token is not None:
        body["plan_token"] = plan_token
    resp = _client.call(
        "POST",
        f"{_experiment(experiment_id)}/reviewQueues:migrateLabelingSession",
        json=body,
    )
    return LabelingSessionMigrationResult.from_dict(resp)


@experimental(version="3.19.0")
def migrate_labeling_session(
    experiment_id: str,
    labeling_session_id: str,
    *,
    dry_run: bool = False,
    plan_token: str | None = None,
) -> LabelingSessionMigrationResult:
    """
    Migrate a labeling session to a ``CUSTOM`` review queue in the same experiment.

    The session's questions, assigned users and items are copied to the queue, and the
    session itself is left in place. Some parts of a session have no review queue
    equivalent, such as text-list questions or the session's agent; they are left out and
    reported as ``WARNING`` issues. Migrating the same session again targets the same queue
    and adds only what changed. The caller needs CAN_MANAGE on the experiment.

    There are three ways to call it:

    - With ``dry_run=True``: return the plan and its issues without writing anything. Unless
      an issue is ``BLOCKING``, the result includes a ``plan_token``.
    - With ``plan_token`` from a dry run: migrate, if the session still matches that plan.
      If it changed, the call raises an ``MlflowException`` with error code ``ABORTED``, and
      you can run the dry run again.
    - With neither: run a dry run, then migrate with its token. If an issue is
      ``BLOCKING``, the call raises an ``MlflowException`` with error code
      ``INVALID_STATE``, listing the issues, and writes nothing. If the session changes
      between the two steps, it raises ``ABORTED``, and you can call it again.

    This feature is rolling out gradually and may not be available in every workspace yet.
    If it isn't, the call raises an ``MlflowException`` with error code ``FEATURE_DISABLED``.

    .. code-block:: python

        from mlflow.genai.databricks.review_queues import migrate_labeling_session

        # Preview the migration, then confirm that exact preview.
        preview = migrate_labeling_session("123", "<labeling-session-id>", dry_run=True)
        for issue in preview.issues:
            print(issue.severity, issue.message)
        # There's no token when an issue blocks the migration.
        if preview.plan_token is not None:
            result = migrate_labeling_session(
                "123", "<labeling-session-id>", plan_token=preview.plan_token
            )
            print(result.review_queue.queue_id)

    To preview and migrate in one call:

    .. code-block:: python

        from mlflow.genai.databricks.review_queues import migrate_labeling_session

        result = migrate_labeling_session("123", "<labeling-session-id>")
        print(result.review_queue.queue_id)

    Args:
        experiment_id: The experiment that owns the labeling session.
        labeling_session_id: The labeling session to migrate. It's the ``labeling_session_id``
            of a :py:class:`mlflow.genai.LabelingSession`, such as one returned by
            :py:func:`mlflow.genai.get_labeling_sessions`.
        dry_run: If ``True``, return the plan without writing anything.
        plan_token: The ``plan_token`` from a dry run, to migrate that plan. Can't be combined
            with ``dry_run=True``.

    Returns:
        A :py:class:`LabelingSessionMigrationResult`. After a migration, its ``review_queue``
        is the queue the session was migrated to.
    """
    if dry_run and plan_token is not None:
        raise MlflowException.invalid_parameter_value(
            "`plan_token` confirms a dry run's plan, so it can't be combined with `dry_run=True`."
        )
    if dry_run or plan_token is not None:
        return _call_migrate_labeling_session(
            experiment_id, labeling_session_id, dry_run=dry_run, plan_token=plan_token
        )

    preview = _call_migrate_labeling_session(
        experiment_id, labeling_session_id, dry_run=True, plan_token=None
    )
    if blocking := preview.blocking_issues:
        reasons = "; ".join(i.message or i.code for i in blocking)
        raise MlflowException(
            f"Labeling session {labeling_session_id!r} can't be migrated: {reasons}",
            error_code=INVALID_STATE,
        )
    return _call_migrate_labeling_session(
        experiment_id, labeling_session_id, dry_run=False, plan_token=preview.plan_token
    )
