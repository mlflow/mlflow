import transformers
from packaging.version import Version

transformers_version = Version(transformers.__version__)
IS_TRANSFORMERS_V5_OR_LATER = transformers_version.major >= 5
