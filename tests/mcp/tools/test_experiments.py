import json

import pytest

from mlflow.exceptions import MlflowException
from mlflow.mcp.tools.experiments import (
    TraceArchivalUpdate,
    create_experiment,
    get_experiment,
    update_experiment,
)
from mlflow.tracing.constant import TraceExperimentTagKey


def test_create_and_get_experiment_by_id_and_name(ctx):
    created = create_experiment(ctx, "exp-a", trace_archival_retention="30d")
    by_id = get_experiment(ctx, experiment_id=created.experiment_id)
    by_name = get_experiment(ctx, experiment_name="exp-a")
    assert by_id == by_name
    assert by_id.experiment.name == "exp-a"
    assert by_id.experiment.lifecycle_stage == "active"
    tags = {tag.key: tag.value for tag in by_id.experiment.tags}
    assert json.loads(tags[TraceExperimentTagKey.ARCHIVAL_RETENTION]) == {
        "type": "duration",
        "value": "30d",
    }


def test_update_experiment_sets_and_clears_archival_controls(ctx):
    experiment_id = create_experiment(ctx, "exp-a").experiment_id

    result = update_experiment(
        ctx, experiment_id, TraceArchivalUpdate(retention="12h", archive_now=True)
    )
    assert result.changes == [
        "set trace archival retention to 12h",
        "requested archive-now on the next scheduler pass",
    ]
    tags = {tag.key for tag in get_experiment(ctx, experiment_id=experiment_id).experiment.tags}
    assert TraceExperimentTagKey.ARCHIVE_NOW in tags

    result = update_experiment(
        ctx, experiment_id, TraceArchivalUpdate(retention=None, archive_now=False)
    )
    assert result.changes == [
        "cleared trace archival retention override",
        "cleared pending archive-now request",
    ]
    tags = {tag.key for tag in get_experiment(ctx, experiment_id=experiment_id).experiment.tags}
    assert TraceExperimentTagKey.ARCHIVAL_RETENTION not in tags
    assert TraceExperimentTagKey.ARCHIVE_NOW not in tags


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "at least one update option"),
        ({"archive_now": "soon"}, "retention"),
    ],
)
def test_update_experiment_rejects_invalid_combinations(ctx, kwargs, match):
    experiment_id = create_experiment(ctx, "exp-a").experiment_id
    with pytest.raises(MlflowException, match=match):
        update_experiment(ctx, experiment_id, TraceArchivalUpdate(**kwargs))
