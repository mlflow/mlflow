import json
import os
from unittest import mock

import numpy as np
import pandas as pd
import pyspark
import pytest
from packaging.version import Version

if Version(pyspark.__version__) < Version("3.5"):
    pytest.skip("Spark Connect ML requires PySpark 3.5 or later", allow_module_level=True)

from pyspark.ml.connect.feature import MaxAbsScaler, MaxAbsScalerModel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import LongType
from sklearn import datasets

import mlflow
import mlflow.pyfunc.scoring_server as pyfunc_scoring_server
from mlflow import pyfunc
from mlflow.exceptions import MlflowException
from mlflow.pyfunc import spark_udf

from tests.helper_functions import pyfunc_serve_and_score_model
from tests.pyfunc.test_spark import score_model_as_udf
from tests.spark.test_spark_model_export import SparkModelWithData

PYSPARK_VERSION = Version(pyspark.__version__)


def _get_spark_connect_session():
    builder = SparkSession.builder.remote("local[2]").config(
        "spark.connect.copyFromLocalToFs.allowDestLocal", "true"
    )
    if not PYSPARK_VERSION.is_devrelease and PYSPARK_VERSION.major < 4:
        builder.config(
            "spark.jars.packages", f"org.apache.spark:spark-connect_2.12:{pyspark.__version__}"
        )
    return builder.getOrCreate()


@pytest.fixture
def model_path(tmp_path):
    return os.path.join(tmp_path, "model")


def score_model_as_udf(model_uri, pandas_df, result_type):
    spark = SparkSession.getActiveSession()
    spark_df = spark.createDataFrame(pandas_df).coalesce(1)
    pyfunc_udf = spark_udf(
        spark=spark, model_uri=model_uri, result_type=result_type, env_manager="local"
    )
    new_df = spark_df.withColumn("prediction", pyfunc_udf(F.struct(F.col("features"))))
    return new_df.toPandas()["prediction"]


@pytest.fixture(scope="module")
def spark():
    spark = _get_spark_connect_session()
    yield spark
    spark.stop()


@pytest.fixture(scope="module")
def iris_df(spark):
    X, y = datasets.load_iris(return_X_y=True)
    spark_df = spark.createDataFrame(zip(X, y), schema="features: array<double>, label: long")
    return spark_df.toPandas(), spark_df


@pytest.fixture(scope="module")
def spark_model(iris_df):
    from pyspark.ml.connect.classification import LogisticRegression
    from pyspark.ml.connect.feature import StandardScaler
    from pyspark.ml.connect.pipeline import Pipeline

    iris_pandas_df, iris_spark_df = iris_df
    scaler = StandardScaler(inputCol="features", outputCol="scaled_features")
    lr = LogisticRegression(maxIter=10, numTrainWorkers=2, learningRate=0.001)
    pipeline = Pipeline(stages=[scaler, lr])
    # Fit the model
    model = pipeline.fit(iris_spark_df)
    preds_pandas_df = model.transform(iris_pandas_df.copy(deep=False))
    return SparkModelWithData(
        model=model,
        spark_df=None,
        pandas_df=iris_pandas_df,
        predictions=preds_pandas_df,
    )


@pytest.fixture
def model_path(tmp_path):
    return os.path.join(tmp_path, "model")


def test_model_export(spark_model, model_path):
    mlflow.spark.save_model(spark_model.model, path=model_path)
    # 1. score and compare reloaded sparkml model
    reloaded_model = mlflow.spark.load_model(model_uri=model_path)
    preds_df = reloaded_model.transform(spark_model.pandas_df.copy(deep=False))
    pd.testing.assert_frame_equal(spark_model.predictions, preds_df, check_dtype=False)

    m = pyfunc.load_model(model_path)
    # 2. score and compare reloaded pyfunc
    preds2 = m.predict(spark_model.pandas_df.copy(deep=False))
    pd.testing.assert_series_equal(spark_model.predictions["prediction"], preds2, check_dtype=False)

    # 3. score and compare reloaded pyfunc Spark udf
    preds3 = score_model_as_udf(
        model_uri=model_path, pandas_df=spark_model.pandas_df, result_type=LongType()
    )
    pd.testing.assert_series_equal(spark_model.predictions["prediction"], preds3, check_dtype=False)


def test_sparkml_model_log(spark_model):
    with mlflow.start_run():
        model_info = mlflow.spark.log_model(
            spark_model.model,
            artifact_path="model",
        )
    model_uri = model_info.model_uri

    reloaded_model = mlflow.spark.load_model(model_uri=model_uri)
    preds_df = reloaded_model.transform(spark_model.pandas_df.copy(deep=False))
    pd.testing.assert_frame_equal(spark_model.predictions, preds_df, check_dtype=False)


def test_pyfunc_serve_and_score(spark_model):
    artifact_path = "model"
    with mlflow.start_run():
        model_info = mlflow.spark.log_model(spark_model.model, artifact_path=artifact_path)

    input_data = pd.DataFrame({"features": spark_model.pandas_df["features"].map(list)})
    resp = pyfunc_serve_and_score_model(
        model_info.model_uri,
        data=input_data,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        extra_args=["--env-manager", "local"],
    )
    scores = pd.DataFrame(
        data=json.loads(resp.content.decode("utf-8"))["predictions"]
    ).values.squeeze()
    np.testing.assert_array_almost_equal(
        scores, spark_model.model.transform(spark_model.pandas_df)["prediction"].values
    )


def test_databricks_serverless_model_save_load(spark_model):
    with (
        mock.patch("mlflow.utils.databricks_utils.is_in_databricks_runtime", return_value=True),
        mock.patch("mlflow.spark._is_uc_volume_uri", return_value=True),
    ):
        for mock_fun in [
            "is_in_databricks_serverless_runtime",
            "is_in_databricks_shared_cluster_runtime",
        ]:
            with mock.patch(f"mlflow.utils.databricks_utils.{mock_fun}", return_value=True):
                artifact_path = "model"
                with mlflow.start_run():
                    model_info = mlflow.spark.log_model(
                        spark_model.model, artifact_path=artifact_path
                    )

                mlflow.spark.load_model(model_info.model_uri)


def _write_spark_connect_model(model_dir):
    model_class = "pyspark.ml.connect.feature.MaxAbsScalerModel"
    data_dir = model_dir / "sparkml"
    data_dir.mkdir(parents=True)
    (model_dir / "MLmodel").write_text(
        "flavors:\n"
        "  python_function:\n"
        "    loader_module: mlflow.spark\n"
        "    data: sparkml\n"
        "  spark:\n"
        f"    pyspark_version: {pyspark.__version__}\n"
        "    model_data: sparkml\n"
        f"    model_class: {model_class}\n"
    )
    metadata = {
        "type": "spark_connect",
        "class": model_class,
        "uid": "test",
        "paramMap": {},
        "defaultParamMap": {},
        "core_model_path": "core",
    }
    (data_dir / "metadata.json").write_text(json.dumps(metadata))


# `pyfunc.load_model` refuses every model under `MLFLOW_ALLOW_MODEL_CODE_EXECUTION=false` before
# reaching the spark flavor, so that combination doesn't exercise the Spark Connect check.
@pytest.mark.parametrize(
    ("env_var", "load_fn"),
    [
        ("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", mlflow.spark.load_model),
        ("MLFLOW_ALLOW_PICKLE_DESERIALIZATION", mlflow.spark.load_model),
        ("MLFLOW_ALLOW_PICKLE_DESERIALIZATION", pyfunc.load_model),
    ],
)
def test_load_spark_connect_model_disallowed_when_pickle_loading_disallowed(
    tmp_path, monkeypatch, env_var, load_fn
):
    model_dir = tmp_path / "model"
    _write_spark_connect_model(model_dir)

    monkeypatch.setenv(env_var, "false")
    with (
        mock.patch("mlflow.spark._add_code_from_conf_to_system_path") as mock_add_code,
        mock.patch("mlflow.spark._get_class_from_string") as mock_get_class,
        pytest.raises(MlflowException, match="Spark Connect ML model is disallowed"),
    ):
        load_fn(str(model_dir))
    mock_add_code.assert_not_called()
    mock_get_class.assert_not_called()


def _save_max_abs_scaler_model(path):
    model = MaxAbsScaler(inputCol="features", outputCol="scaled").fit(
        pd.DataFrame({"features": [[1.0, -2.0], [3.0, 4.0]]})
    )
    mlflow.spark.save_model(model, path, pip_requirements=["pyspark"])


def test_load_spark_connect_model_allowed_by_default(model_path):
    _save_max_abs_scaler_model(model_path)

    assert isinstance(mlflow.spark.load_model(model_path), MaxAbsScalerModel)


def test_load_spark_connect_model_allowed_in_databricks_runtime(model_path, monkeypatch):
    _save_max_abs_scaler_model(model_path)

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with mock.patch(
        "mlflow.utils.model_utils.is_in_databricks_runtime", return_value=True
    ) as mock_is_in_databricks_runtime:
        assert isinstance(mlflow.spark.load_model(model_path), MaxAbsScalerModel)
    mock_is_in_databricks_runtime.assert_called()
    with pytest.raises(MlflowException, match="Spark Connect ML model is disallowed"):
        mlflow.spark.load_model(model_path)
