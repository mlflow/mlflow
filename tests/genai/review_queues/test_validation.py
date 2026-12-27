import re
from pathlib import Path

from mlflow.genai.review_queues.validation import MAX_ASSIGNED_USERS

_REVIEWER_COMBOBOX = (
    Path(__file__).parents[3]
    / "mlflow/server/js/src/experiment-tracking/pages/experiment-review-queue"
    / "ReviewerChecklistCombobox.tsx"
)


def test_reviewer_cap_matches_reviewer_picker():
    match = re.search(r"export const MAX_ASSIGNED_USERS = (\d+);", _REVIEWER_COMBOBOX.read_text())
    assert match is not None
    assert MAX_ASSIGNED_USERS == int(match.group(1)) == 16
