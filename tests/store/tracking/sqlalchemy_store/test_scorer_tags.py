import pytest

from mlflow.exceptions import MlflowException
from mlflow.store.tracking.dbmodels.models import SqlScorerTag

pytestmark = pytest.mark.notrackingurimock


def test_scorer_tag_lifecycle(store):
    experiment_id = store.create_experiment("tags")
    scorer = store.register_scorer(experiment_id, "judge", "{}")
    assert scorer.tags == {}

    store.update_scorer_tags(experiment_id, "judge", {"team": "support", "obsolete": ""}, [])
    store.register_scorer(experiment_id, "judge", "{}")
    for _ in range(2):
        store.update_scorer_tags(
            experiment_id, "judge", {"team": "operations", "env": ""}, ["obsolete", "missing"]
        )

    tags = {"team": "operations", "env": ""}
    assert store.get_scorer(experiment_id, "judge", version=1).tags == tags
    assert [s.tags for s in store.list_scorer_versions(experiment_id, "judge")] == [tags, tags]
    assert [s.tags for s in store.list_scorers(experiment_id)] == [tags]

    store.delete_scorer(experiment_id, "judge", version=1)
    assert store.get_scorer(experiment_id, "judge", version=2).tags == tags
    store.delete_scorer(experiment_id, "judge")
    with store.ManagedSessionMaker() as session:
        assert not session.query(SqlScorerTag).filter_by(scorer_id=scorer.scorer_id).count()


def test_invalid_scorer_tag_update_leaves_tags_intact(store):
    experiment_id = store.create_experiment("invalid tags")
    store.register_scorer(experiment_id, "judge", "{}")
    store.update_scorer_tags(experiment_id, "judge", {"team": "support"}, [])
    with pytest.raises(MlflowException, match="set and deleted"):
        store.update_scorer_tags(experiment_id, "judge", {"team": "other"}, ["team"])
    with pytest.raises(MlflowException, match="Invalid value"):
        store.update_scorer_tags(experiment_id, "judge", {"invalid?": ""}, ["team"])
    with pytest.raises(MlflowException, match="not found"):
        store.update_scorer_tags(experiment_id, "JUDGE", {"team": "other"}, [])
    assert store.get_scorer(experiment_id, "judge").tags == {"team": "support"}


def test_deleting_last_scorer_version_discards_tags(store):
    experiment_id = store.create_experiment("tag-cleanup")
    store.register_scorer(experiment_id, "judge", "{}")
    store.update_scorer_tags(experiment_id, "judge", {"Team": "support", "team": "quality"}, [])
    assert store.get_scorer(experiment_id, "judge").tags == {"Team": "support", "team": "quality"}

    store.delete_scorer(experiment_id, "judge", version=1)
    with pytest.raises(MlflowException, match="not found"):
        store.update_scorer_tags(experiment_id, "judge", {"stale": "yes"}, [])
    assert store.register_scorer(experiment_id, "judge", "{}").tags == {}
