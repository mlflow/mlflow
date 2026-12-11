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
    def _enclosing_bound_names(
        stack: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef],
        exclude_node: ast.AST,
    ) -> set[str]:
        names: set[str] = set()
        for scope in stack:
            if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = scope.args
            names.update(a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs))
            if args.vararg:
                names.add(args.vararg.arg)
            if args.kwarg:
                names.add(args.kwarg.arg)
            RedundantLazyImport._collect_local_bindings(scope.body, exclude_node, names)
        return names

    @staticmethod
    def _collect_local_bindings(
        stmts: list[ast.stmt], exclude_node: ast.AST, out: set[str]
    ) -> None:
        def _walk(node: ast.AST) -> None:
            if node is exclude_node:
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(node.name)
                return
            if isinstance(node, ast.Lambda):
                return
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                out.add(node.id)
            elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
                out.add(node.name)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                out.add(node.rest)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                out.add(node.name)
            elif isinstance(node, ast.Import):
                out.update(a.asname or a.name.split(".", 1)[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                out.update(a.asname or a.name for a in node.names)
            for child in ast.iter_child_nodes(node):
                _walk(child)

        for stmt in stmts:
            _walk(stmt)

    @staticmethod
    def check_import(
        node: ast.Import,
        alias: ast.alias,
        top_level: set[TopLevelImport],
        stack: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef],
    ) -> bool:
        bound_name = alias.asname or alias.name.split(".", 1)[0]
        if bound_name in RedundantLazyImport._enclosing_bound_names(stack, node):
            return False
        return ("import", alias.name, alias.asname) in top_level

    @staticmethod
    def check_import_from(
        node: ast.ImportFrom,
        top_level: set[TopLevelImport],
        stack: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef],
    ) -> bool:
        if node.level != 0 or not node.module:
            return False
        shadowed = RedundantLazyImport._enclosing_bound_names(stack, node)
        return any(
            (f"from:{node.module}", alias.name, alias.asname) in top_level
            and (alias.asname or alias.name) not in shadowed
            for alias in node.names
        )
