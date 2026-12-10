import ast

from clint.rules.base import Rule

TopLevelImport = tuple[str, str, str | None]


class RedundantLazyImport(Rule):
    def _message(self) -> str:
        return "This symbol is already imported at the top level of this module."

    @staticmethod
    def collect_top_level_imports(module: ast.Module) -> set[TopLevelImport]:
        """Collect unconditional top-level imports (excluding `if TYPE_CHECKING:` and `try:`)."""
        imports: set[TopLevelImport] = set()
        for stmt in module.body:
            if isinstance(stmt, ast.Import):
                imports.update(("import", alias.name, alias.asname) for alias in stmt.names)
            elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
                imports.update(
                    (f"from:{stmt.module}", alias.name, alias.asname) for alias in stmt.names
                )
        return imports

    @staticmethod
    def check_import(alias: ast.alias, top_level: set[TopLevelImport]) -> bool:
        return ("import", alias.name, alias.asname) in top_level

    @staticmethod
    def check_import_from(node: ast.ImportFrom, top_level: set[TopLevelImport]) -> bool:
        if node.level != 0 or not node.module:
            return False
        return any(
            (f"from:{node.module}", alias.name, alias.asname) in top_level for alias in node.names
        )
