import datasets

from mlflow.data.huggingface_dataset import from_huggingface


def test_digest_distinguishes_different_lengths_with_identical_first_batch():
    ds = datasets.Dataset.from_dict({"a": range(11_000)})
    digests = {
        from_huggingface(ds.select(range(size)), name="data").digest
        for size in (10_100, 10_200, 10_300)
    }
    assert len(digests) == 3
