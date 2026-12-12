import ast

from clint.rules.base import Rule

TopLevelImport = tuple[str, str, str | None]
# Maps each top-level import to the line of its first occurrence.
TopLevelImports = dict[TopLevelImport, int]


class RedundantLazyImport(Rule):
    def _message(self) -> str:
        return "This symbol is already imported at the top level of this module."

    @staticmethod
    def collect_top_level_imports(module: ast.Module) -> TopLevelImports:
        """Collect unconditional top-level imports (excluding `if TYPE_CHECKING:` and `try:`)."""
        imports: TopLevelImports = {}
        for stmt in module.body:
            if isinstance(stmt, ast.Import):
                keys = [("import", alias.name, alias.asname) for alias in stmt.names]
            elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
                keys = [(f"from:{stmt.module}", a.name, a.asname) for a in stmt.names]
            else:
                continue
            for key in keys:
                imports.setdefault(key, stmt.lineno)
        return imports

    @staticmethod
    def _is_covered(
        key: TopLevelImport,
        top_level: TopLevelImports,
        stack: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef],
    ) -> bool:
        # A function that runs at import time, before a later top-level import, still needs its own.
        line = top_level.get(key)
        return line is not None and line < stack[0].lineno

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
                # `nonlocal x` in a nested scope makes `x` a binding of this function.
                out.update(
                    name
                    for sub in ast.walk(node)
                    if isinstance(sub, (ast.Nonlocal, ast.Global))
                    for name in sub.names
                )
                return
            if isinstance(node, (ast.Nonlocal, ast.Global)):
                out.update(node.names)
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
        top_level: TopLevelImports,
        stack: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef],
    ) -> bool:
        bound_name = alias.asname or alias.name.split(".", 1)[0]
        if bound_name in RedundantLazyImport._enclosing_bound_names(stack, node):
            return False
        key = ("import", alias.name, alias.asname)
        return RedundantLazyImport._is_covered(key, top_level, stack)

    @staticmethod
    def check_import_from(
        node: ast.ImportFrom,
        top_level: TopLevelImports,
        stack: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef],
    ) -> bool:
        if node.level != 0 or not node.module:
            return False
        shadowed = RedundantLazyImport._enclosing_bound_names(stack, node)
        return any(
            RedundantLazyImport._is_covered(
                (f"from:{node.module}", alias.name, alias.asname), top_level, stack
            )
            and (alias.asname or alias.name) not in shadowed
            for alias in node.names
        )
