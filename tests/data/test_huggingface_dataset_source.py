import json

import datasets
import pytest

import mlflow.data
from mlflow.data.huggingface_dataset_source import HuggingFaceDatasetSource


@pytest.mark.parametrize("split", [None, "train", datasets.Split.TRAIN])
def test_dataset_source_round_trip_preserves_split(tmp_path, split):
    data = {"value": [3, 4, 5], "target": [0, 1, 1]}
    csv_path = tmp_path / "records.csv"
    csv_path.write_text("value,target\n3,0\n4,1\n5,1\n")
    dataset = mlflow.data.from_huggingface(
        datasets.Dataset.from_dict(data, split=split),
        path="csv",
        data_files={"train": str(csv_path)},
        targets="target",
    )
    source = mlflow.data.get_source(dataset)
    original_data = source.load(cache_dir=str(tmp_path / "cache"))
    entity = dataset._to_mlflow_entity()
    restored_source = mlflow.data.get_source(entity)
    restored_data = restored_source.load(cache_dir=str(tmp_path / "cache"))

    assert isinstance(restored_source, HuggingFaceDatasetSource)
    assert json.loads(entity.source)["split"] == split
    assert restored_source.split == split
    if split is None:
        assert isinstance(original_data, datasets.DatasetDict)
        assert isinstance(restored_data, datasets.DatasetDict)
        assert list(restored_data) == ["train"]
        assert original_data["train"].to_dict() == data
        assert restored_data["train"].to_dict() == data
    else:
        assert isinstance(original_data, datasets.Dataset)
        assert isinstance(restored_data, datasets.Dataset)
        assert original_data.to_dict() == data
        assert restored_data.to_dict() == data
