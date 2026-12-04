import os
from unittest import mock

import pytest

from mlflow.exceptions import MlflowException
from mlflow.rfunc.backend import RFuncBackend, _r_quote


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("localhost", "'localhost'"),
        ("0.0.0.0", "'0.0.0.0'"),
        ("foo bar", "'foo bar'"),
        ("it's", "'it\\'s'"),
        ("back\\slash", "'back\\\\slash'"),
        (
            "localhost'); file.create('/tmp/pwned'); cat('",
            "'localhost\\'); file.create(\\'/tmp/pwned\\'); cat(\\''",
        ),
    ],
)
def test_r_quote_escapes_single_quotes_and_backslashes(value, expected):
    assert _r_quote(value) == expected


def test_serve_escapes_malicious_host():
    backend = RFuncBackend(config={})
    malicious_host = "localhost'); file.create('/tmp/pwned'); cat('"

    with (
        mock.patch(
            "mlflow.rfunc.backend._download_artifact_from_uri",
            return_value="/tmp/model",
        ) as mock_download,
        mock.patch("mlflow.rfunc.backend._execute") as mock_execute,
    ):
        backend.serve(
            model_uri="models:/foo/1",
            port=5000,
            host=malicious_host,
            timeout=None,
        )

    mock_download.assert_called_once_with("models:/foo/1")
    mock_execute.assert_called_once()
    (command,) = mock_execute.call_args.args

    # The injected payload must not appear as a separate top-level R statement;
    # the single quotes that would close the host argument must be escaped.
    assert "file.create('/tmp/pwned')" not in command
    assert "\\'); file.create(\\'/tmp/pwned\\'); cat(\\'" in command
    # The full host value is contained as a single R single-quoted string literal.
    assert "host = 'localhost\\'); file.create(\\'/tmp/pwned\\'); cat(\\''" in command
    # The model path is also passed as an R string literal (no surrounding `'{}'`
    # template anymore - `_r_quote` adds its own quotes).
    assert "mlflow::mlflow_rfunc_serve('/tmp/model', port = 5000, host = " in command


def test_serve_benign_host():
    backend = RFuncBackend(config={})

    with (
        mock.patch(
            "mlflow.rfunc.backend._download_artifact_from_uri",
            return_value="/tmp/model",
        ),
        mock.patch("mlflow.rfunc.backend._execute") as mock_execute,
    ):
        backend.serve(
            model_uri="models:/foo/1",
            port=5000,
            host="127.0.0.1",
            timeout=None,
        )

    mock_execute.assert_called_once_with(
        "mlflow::mlflow_rfunc_serve('/tmp/model', port = 5000, host = '127.0.0.1')"
    )


@pytest.fixture
def crate_model(tmp_path):
    model_dir = tmp_path / "crate_model"
    model_dir.mkdir()
    (model_dir / "MLmodel").write_text(
        "flavors:\n  crate:\n    version: 0.1.0\n    model: crate.bin\n"
    )
    (model_dir / "crate.bin").write_bytes(b"\x00")
    return model_dir


def test_generate_dockerfile_for_crate_model(crate_model, tmp_path):
    output_dir = tmp_path / "out"
    RFuncBackend(config={}).generate_dockerfile(str(crate_model), str(output_dir))

    dockerfile = (output_dir / "Dockerfile").read_text()
    assert "FROM rocker/r-ver:" in dockerfile
    assert "install.packages(c('mlflow', 'carrier'))" in dockerfile
    assert "ENV MLFLOW_BIN=/opt/venv/bin/mlflow" in dockerfile
    assert "ENV MLFLOW_ALLOW_FILE_STORE=true" in dockerfile
    assert "COPY model_dir/crate_model /opt/ml/model" in dockerfile
    assert "mlflow_rfunc_serve('/opt/ml/model', host = '0.0.0.0', port = 8080" in dockerfile
    assert (output_dir / "model_dir" / "crate_model" / "MLmodel").exists()


def test_generate_dockerfile_custom_base_image(crate_model, tmp_path):
    output_dir = tmp_path / "out"
    RFuncBackend(config={}).generate_dockerfile(
        str(crate_model), str(output_dir), base_image="my-registry/r-with-deps:1.0"
    )
    assert "FROM my-registry/r-with-deps:1.0" in (output_dir / "Dockerfile").read_text()


def test_generate_dockerfile_with_mlflow_home(crate_model, tmp_path):
    output_dir = tmp_path / "out"
    with mock.patch(
        "mlflow.models.docker_utils._copy_project", return_value="mlflow-project"
    ) as mock_copy:
        RFuncBackend(config={}).generate_dockerfile(
            str(crate_model), str(output_dir), mlflow_home="/path/to/mlflow"
        )
    mock_copy.assert_called_once()
    dockerfile = (output_dir / "Dockerfile").read_text()
    assert "COPY mlflow-project /opt/mlflow" in dockerfile
    assert "remotes::install_local('/opt/mlflow/mlflow/R/mlflow'" in dockerfile


def test_generate_dockerfile_requires_model_uri(tmp_path):
    with pytest.raises(MlflowException, match="requires a model URI"):
        RFuncBackend(config={}).generate_dockerfile(None, str(tmp_path / "out"))


def test_build_image_builds_from_generated_context(crate_model):
    def check_context(context_dir, image_name):
        assert os.path.exists(os.path.join(context_dir, "Dockerfile"))
        assert image_name == "my-r-image"

    with mock.patch(
        "mlflow.models.docker_utils.build_image_from_context", side_effect=check_context
    ) as mock_build:
        RFuncBackend(config={}).build_image(str(crate_model), "my-r-image")
    mock_build.assert_called_once()


def test_cli_generate_dockerfile_writes_dockerfile_for_crate_model(crate_model, tmp_path):
    from click.testing import CliRunner

    from mlflow.models import cli as models_cli

    output_dir = tmp_path / "out"
    result = CliRunner().invoke(
        models_cli.generate_dockerfile, ["-m", str(crate_model), "-d", str(output_dir)]
    )
    assert result.exit_code == 0, result.output
    assert (output_dir / "Dockerfile").exists()
