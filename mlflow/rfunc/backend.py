import logging
import os
import re
import subprocess
import sys
from pathlib import Path

from mlflow.exceptions import MlflowException
from mlflow.models import FlavorBackend, docker_utils
from mlflow.tracking.artifact_utils import _download_artifact_from_uri
from mlflow.utils.file_utils import TempDir

_logger = logging.getLogger(__name__)

_R_BASE_IMAGE = "rocker/r-ver:4.4.2"
_MODEL_DIR_NAME = "model_dir"

# The R `mlflow_rfunc_serve` resolves the model path through the Python MLflow CLI
# (`mlflow artifacts download`), so the image needs both R and Python MLflow.
_R_DOCKERFILE_TEMPLATE = """# Build an image that can serve MLflow R (crate) models.
FROM {base_image}

{setup_apt_timeouts}
RUN apt-get -y update && DEBIAN_FRONTEND=noninteractive apt-get install -y \\
    --no-install-recommends python3 python3-venv python3-pip \\
    && rm -rf /var/lib/apt/lists/*

# Python MLflow lives in a virtualenv to avoid clashing with the system Python
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV MLFLOW_PYTHON_BIN=/opt/venv/bin/python
ENV MLFLOW_BIN=/opt/venv/bin/mlflow

WORKDIR /opt/mlflow

{install_mlflow}

{install_r_packages}

COPY {model_dir} /opt/ml/model

# The R client defaults to a file:// tracking URI and starts a local tracking server for it,
# which Python MLflow refuses unless the file store is explicitly allowed.
ENV MLFLOW_ALLOW_FILE_STORE=true

RUN chmod o+rwX /opt/mlflow/

EXPOSE 8080

ENTRYPOINT ["Rscript", "-e", \\
    "mlflow::mlflow_rfunc_serve('/opt/ml/model', host = '0.0.0.0', port = 8080, browse = FALSE)"]
"""

_R_PACKAGES = "c('mlflow', 'carrier')"


class RFuncBackend(FlavorBackend):
    """
    Flavor backend implementation for the generic R models.
    Predict and serve locally models with 'crate' flavor.
    """

    def build_image(
        self,
        model_uri,
        image_name,
        install_java=False,
        install_mlflow=False,
        mlflow_home=None,
        base_image=None,
    ):
        with TempDir() as tmp:
            cwd = tmp.path()
            self.generate_dockerfile(
                model_uri=model_uri,
                output_dir=cwd,
                install_java=install_java,
                install_mlflow=install_mlflow,
                mlflow_home=mlflow_home,
                base_image=base_image,
            )
            _logger.info("Building docker image with name %s", image_name)
            docker_utils.build_image_from_context(context_dir=cwd, image_name=image_name)

    def generate_dockerfile(
        self,
        model_uri,
        output_dir,
        install_java=False,
        install_mlflow=False,
        mlflow_home=None,
        base_image=None,
    ):
        """
        Generate a Dockerfile (plus build context) that serves an R ``crate`` model on port 8080
        through ``mlflow::mlflow_rfunc_serve``.

        R package dependencies of the model itself are not recorded by the ``crate`` flavor, so
        they are not installed automatically. Use ``base_image`` to provide an image that already
        has them (it must be Debian/Ubuntu based and have R installed).
        """
        if not model_uri:
            raise MlflowException.invalid_parameter_value(
                "Building a Docker image for R models requires a model URI."
            )
        if install_java:
            _logger.warning("`install_java` is not supported for R models and will be ignored.")
        # Python MLflow is always installed (the R server calls its CLI), so `install_mlflow`
        # has no extra effect here.

        model_cwd = os.path.join(output_dir, _MODEL_DIR_NAME)
        os.makedirs(model_cwd, exist_ok=True)
        model_path = _download_artifact_from_uri(model_uri, output_path=model_cwd)

        if mlflow_home:
            install_r_packages = (
                "# Install the MLflow R package from local source\n"
                "RUN Rscript -e \"install.packages(c('carrier', 'remotes')); "
                "remotes::install_local('/opt/mlflow/mlflow/R/mlflow', upgrade = 'never')\""
            )
        else:
            install_r_packages = (
                f'# Install R packages\nRUN Rscript -e "install.packages({_R_PACKAGES})"'
            )

        dockerfile = _R_DOCKERFILE_TEMPLATE.format(
            base_image=base_image or _R_BASE_IMAGE,
            setup_apt_timeouts=docker_utils.SETUP_APT_TIMEOUTS,
            install_mlflow=docker_utils._pip_mlflow_install_step(output_dir, mlflow_home),
            install_r_packages=install_r_packages,
            # Dockerfile instructions always run inside the Linux container, regardless of the
            # host OS that generates them, so the path must use forward slashes even on Windows.
            model_dir=Path(os.path.relpath(model_path, start=output_dir)).as_posix(),
        )
        with open(os.path.join(output_dir, "Dockerfile"), "w") as f:
            f.write(dockerfile)
        _logger.debug("generated dockerfile at %s", output_dir)

    version_pattern = re.compile(r"version ([0-9]+\.[0-9]+\.[0-9]+)")

    def predict(
        self,
        model_uri,
        input_path,
        output_path,
        content_type,
        pip_requirements_override=None,
        extra_envs=None,
    ):
        """
        Generate predictions using R model saved with MLflow.
        Return the prediction results as a JSON.
        """
        if pip_requirements_override is not None:
            raise MlflowException("pip_requirements_override is not supported in the R backend.")
        model_path = _download_artifact_from_uri(model_uri)
        str_cmd = (
            "mlflow:::mlflow_rfunc_predict(model_path = {0}, input_path = {1}, "
            "output_path = {2}, content_type = {3})"
        )
        command = str_cmd.format(
            _r_quote(model_path),
            _str_optional(input_path),
            _str_optional(output_path),
            _str_optional(content_type),
        )
        _execute(command, extra_envs=extra_envs)

    def serve(
        self,
        model_uri,
        port,
        host,
        timeout,
        synchronous=True,
        stdout=None,
        stderr=None,
    ):
        """
        Generate R model locally.
        """
        if timeout:
            _logger.warning("Timeout is not yet supported in the R backend.")

        if not synchronous:
            raise Exception("RBackend does not support call with synchronous=False")

        if stdout is not None or stderr is not None:
            raise Exception("RBackend does not support redirect stdout/stderr.")

        model_path = _download_artifact_from_uri(model_uri)
        command = "mlflow::mlflow_rfunc_serve({}, port = {}, host = {})".format(
            _r_quote(model_path), port, _r_quote(host)
        )
        _execute(command)

    def can_score_model(self):
        # `Rscript --version` writes to stderr in R < 4.2.0 but stdout in R >= 4.2.0.
        process = subprocess.Popen(
            ["Rscript", "--version"],
            close_fds=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        stdout, _ = process.communicate()
        if process.wait() != 0:
            return False

        version = self.version_pattern.search(stdout.decode("utf-8"))
        if not version:
            return False
        version = [int(x) for x in version.group(1).split(".")]
        return version[0] > 3 or version[0] == 3 and version[1] >= 3


def _execute(command, extra_envs=None):
    env = os.environ.copy()
    if extra_envs:
        env.update(extra_envs)

    process = subprocess.Popen(
        ["Rscript", "-e", command],
        env=env,
        close_fds=False,
        stdin=sys.stdin,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    if process.wait() != 0:
        raise Exception("Command returned non zero exit code.")


def _str_optional(s):
    return "NULL" if s is None else _r_quote(str(s))


def _r_quote(s: str) -> str:
    # The `command` is passed directly as an argv element to `Rscript -e`, so
    # the string is parsed by R, not the shell. Escape backslashes and single
    # quotes so the result is a safe R single-quoted string literal.
    escaped = s.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"
