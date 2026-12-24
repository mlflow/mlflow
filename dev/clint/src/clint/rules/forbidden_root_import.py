from clint.rules.base import Rule


class ForbiddenRootImport(Rule):
    def _message(self) -> str:
        return (
            "Importing the `mlflow` root package at the top level of a module inside "
            "`mlflow/` creates an import cycle through `mlflow/__init__.py`, which "
            "re-exports every submodule. Import the specific submodule instead "
            "(e.g., `from mlflow.tracking import ...`), or move the import into the "
            "function that uses it."
        )
