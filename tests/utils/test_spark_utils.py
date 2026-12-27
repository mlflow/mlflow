import sys
import types
from unittest import mock

import pytest

from mlflow.utils._spark_utils import _is_in_spark_python_worker


def test_is_in_spark_python_worker_without_pyspark_imported(monkeypatch):
    monkeypatch.delitem(sys.modules, "pyspark", raising=False)
    assert not _is_in_spark_python_worker()


@pytest.mark.parametrize(
    ("task_context", "expected"),
    [
        (None, False),
        (object(), True),
    ],
    ids=["driver", "worker"],
)
def test_is_in_spark_python_worker(monkeypatch, task_context, expected):
    fake_pyspark = types.ModuleType("pyspark")
    fake_pyspark.TaskContext = mock.Mock(get=mock.Mock(return_value=task_context))
    monkeypatch.setitem(sys.modules, "pyspark", fake_pyspark)

    assert _is_in_spark_python_worker() is expected
    fake_pyspark.TaskContext.get.assert_called_once_with()
