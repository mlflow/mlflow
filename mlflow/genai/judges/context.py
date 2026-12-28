"""Per-call instructions for memory-augmented built-in judges."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_ADDITIONAL_JUDGE_INSTRUCTIONS: ContextVar[str] = ContextVar(
    "additional_judge_instructions", default=""
)


@contextmanager
def _additional_judge_instructions(instructions: str) -> Iterator[None]:
    token = _ADDITIONAL_JUDGE_INSTRUCTIONS.set(instructions)
    try:
        yield
    finally:
        _ADDITIONAL_JUDGE_INSTRUCTIONS.reset(token)


def _get_additional_judge_instructions() -> str:
    return _ADDITIONAL_JUDGE_INSTRUCTIONS.get()


def _append_additional_judge_instructions(instructions: str) -> str:
    if additional := _get_additional_judge_instructions():
        return f"{instructions}\n\n{additional}"
    return instructions
