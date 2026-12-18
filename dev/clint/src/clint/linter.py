import ast
import fnmatch
import json
import re
import textwrap
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Self, TypeAlias

from clint import rules
from clint.comments import Noqa, iter_comments
from clint.config import Config
from clint.index import SymbolIndex
from clint.resolver import Resolver
from clint.utils import get_ignored_rules_for_file

PARAM_REGEX = re.compile(r"\s+:param\s+\w+:", re.MULTILINE)
RETURN_REGEX = re.compile(r"\s+:returns?:", re.MULTILINE)
DISABLE_COMMENT_REGEX = re.compile(r"clint:\s*disable(-next)?=([a-z0-9-]+(?:\s*,\s*[a-z0-9-]+)*)")
MARKDOWN_LINK_RE = re.compile(r"\[.+\]\(.+\)")
# Pre-screen used to skip Python tokenization when no suppression markers are present anywhere in
# the source. False positives (matches inside string literals) are acceptable because they only
# cause a fallthrough to the accurate tokenizer-based path.
_COMMENT_MARKER_PRESCREEN = re.compile(r"clint:\s*disable|noqa\s*:", re.IGNORECASE)


@dataclass
class DisableComment:
    rule: str
    line: int
    column: int
    comment_line: int

    @classmethod
    def from_token(cls, token: tokenize.TokenInfo) -> list[Self]:
        if not (m := DISABLE_COMMENT_REGEX.search(token.string)):
            return []
        is_next = m.group(1) is not None
        comment_line = token.start[0] - 1
        target_line = comment_line + 1 if is_next else comment_line
        col = token.start[1] + m.start()
        return [
            cls(rule=rule.strip(), line=target_line, column=col, comment_line=comment_line)
            for rule in m.group(2).split(",")
        ]


def parse_comments(code: str) -> tuple[list[DisableComment], list[Noqa]]:
    disables: list[DisableComment] = []
    noqas: list[Noqa] = []
    # Fast path: most files contain no suppression markers. A cheap regex scan over the raw source
    # avoids the expensive Python tokenizer in that common case.
    if not _COMMENT_MARKER_PRESCREEN.search(code):
        return disables, noqas
    for token in iter_comments(code):
        disables.extend(DisableComment.from_token(token))
        if noqa := Noqa.from_token(token):
            noqas.append(noqa)
    return disables, noqas


HasLocation: TypeAlias = (
    ast.expr | ast.stmt | ast.alias | ast.arg | ast.keyword | ast.excepthandler | ast.pattern
)


@dataclass
class Position:
    """Represents a position in source code with line and column."""

    line: int
    column: int

    def __add__(self, other: "Position") -> "Position":
        return Position(self.line + other.line, self.column + other.column)


class Range:
    """Represents a range in source code with start and end positions."""

    def __init__(self, start: Position, end: Position | None = None):
        self.start = start
        self.end = end if end is not None else start

    def __str__(self) -> str:
        return f"{self.start.line}:{self.start.column}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Range):
            return False
        return self.start == other.start

    @classmethod
    def from_node(cls, node: HasLocation) -> Self:
        start = Position(node.lineno - 1, node.col_offset)
        end = None
        if node.end_lineno is not None and node.end_col_offset is not None:
            end = Position(node.end_lineno - 1, node.end_col_offset)
        return cls(start, end)

    @classmethod
    def from_noqa(cls, noqa: Noqa) -> Self:
        start = Position(noqa.start.line - 1, noqa.start.column)
        end = Position(noqa.end.line - 1, noqa.end.column)
        return cls(start, end)

    def shift(self, offset: Position) -> "Range":
        """Shift this range by the given position offset."""
        new_start = self.start + offset
        new_end = self.end + offset
        return Range(new_start, new_end)


@dataclass
class Violation:
    rule: rules.Rule
    path: Path
    range: Range
    cell: int | None = None

    def __str__(self) -> str:
        # Use the same format as ruff
        cell_loc = f"cell {self.cell}:" if self.cell is not None else ""
        return (
            # Since `Range` is 0-indexed, lineno and col_offset are incremented by 1
            f"{self.path}:{cell_loc}{self.range.shift(Position(1, 1))}: "
            f"{self.rule.name}: {self.rule.message}"
        )

    def json(self) -> dict[str, str | int | None]:
        return {
            "type": "error",
            "module": None,
            "obj": None,
            "line": self.range.start.line,
            "column": self.range.start.column,
            "endLine": self.range.end.line,
            "endColumn": self.range.end.column,
            "path": str(self.path),
            "symbol": self.rule.name,
            "message": self.rule.message,
            "message-id": self.rule.id,
        }


@dataclass
class CodeBlock:
    code: str
    range: Range


def _get_indent(s: str) -> int:
    return len(s) - len(s.lstrip())


_CODE_BLOCK_HEADER_REGEX = re.compile(r"^\.\.\s+code-block::\s*py(thon)?")
_CODE_BLOCK_OPTION_REGEX = re.compile(r"^:\w+:")


def _get_header_indent(s: str) -> int | None:
    if _CODE_BLOCK_HEADER_REGEX.match(s.lstrip()):
        return _get_indent(s)
    return None


def _iter_code_blocks(s: str) -> Iterator[CodeBlock]:
    code_block_range: Range | None = None
    header_indent: int | None = None
    code_lines: list[str] = []
    line_iter = enumerate(s.splitlines())
    while t := next(line_iter, None):
        idx, line = t
        if code_block_range:
            indent = _get_indent(line)
            # If we encounter a non-blank line with an indent less than the code block header
            # we are done parsing the code block. Here's an example:
            #
            # .. code-block:: python
            #
            #     print("hello")     # indent > header_indent
            #                        # blank
            # <non-blank>            # non-blank and indent <= header_indent
            if line.strip() and (header_indent is not None) and indent <= header_indent:
                code = textwrap.dedent("\n".join(code_lines))
                yield CodeBlock(code=code, range=code_block_range)

                code_block_range = None
                code_lines.clear()
                # It's possible that another code block follows the current one
                header_indent = _get_header_indent(line)
                continue

            code_lines.append(line)

        elif header_indent is not None:
            # Advance the iterator to the code body
            #
            # .. code-block:: python
            #     :option:            # we're here
            #     :another-option:    # skip
            #                         # skip
            #     import mlflow       # stop here
            #     ...
            while True:
                if line.strip() and not _CODE_BLOCK_OPTION_REGEX.match(line.lstrip()):
                    # We are at the first line of the code block
                    code_lines.append(line)
                    break
                if next_line := next(line_iter, None):
                    idx, line = next_line

            code_block_range = Range(Position(idx, _get_indent(line)))
        else:
            header_indent = _get_header_indent(line)

    # The docstring ends with a code block
    if code_lines and code_block_range:
        code = textwrap.dedent("\n".join(code_lines))
        yield CodeBlock(code=code, range=code_block_range)


_MD_OPENING_FENCE_REGEX = re.compile(r"^(`{3,})\s*python\s*$")


def _iter_md_code_blocks(s: str) -> Iterator[CodeBlock]:
    """
    Iterates over code blocks in a Markdown string.
    """
    code_block_range: Range | None = None
    code_lines: list[str] = []
    closing_fence: str | None = None
    line_iter = enumerate(s.splitlines())
    while t := next(line_iter, None):
        idx, line = t
        if code_block_range:
            if line.strip() == closing_fence:
                code = textwrap.dedent("\n".join(code_lines))
                yield CodeBlock(code=code, range=code_block_range)

                code_block_range = None
                code_lines.clear()
                closing_fence = None
                continue

            code_lines.append(line)

        elif m := _MD_OPENING_FENCE_REGEX.match(line.lstrip()):
            closing_fence = m.group(1)
            code_block_range = Range(Position(idx + 1, _get_indent(line)))

    # Code block at EOF
    if code_lines and code_block_range:
        code = textwrap.dedent("\n".join(code_lines))
        yield CodeBlock(code=code, range=code_block_range)


def _parse_docstring_args(docstring: str) -> list[str]:
    args: list[str] = []
    args_header_indent: int | None = None
    first_arg_indent: int | None = None
    arg_name_regex = re.compile(r"(\w+)")
    for line in docstring.split("\n"):
        if args_header_indent is not None:
            indent = _get_indent(line)
            # If we encounter a non-blank line with an indent less than the args header,
            # we are done parsing the args section.
            if 0 < indent <= args_header_indent:
                break

            if not args and first_arg_indent is None:
                first_arg_indent = indent

            if m := arg_name_regex.match(line[first_arg_indent:]):
                args.append(m.group(1))

        elif line.lstrip().startswith("Args:"):
            args_header_indent = _get_indent(line)

    return args


class ExampleVisitor(ast.NodeVisitor):
    def __init__(self, linter: "Linter", index: SymbolIndex) -> None:
        self.linter = linter
        self.index = index
        self.has_log_model = False

    def visit_Call(self, node: ast.Call) -> None:
        if names := self.linter.resolver.resolve(node.func):
            match names:
                case ["mlflow", *_, "log_model"]:
                    self.has_log_model = True
                case ["mlflow", "get_artifact_uri"] if self.has_log_model and len(node.args) == 1:
                    self.linter._check(Range.from_node(node), rules.GetArtifactUri())

        if (
            (resolved := self.linter.resolver.resolve(node.func))
            and resolved[0] == "mlflow"
            # Skip `mlflow.data` because its methods are dynamically created and cannot be checked
            # statically
            and resolved[:2] != ["mlflow", "data"]
            # Skip `mlflow.txtai` because it is provided by the external `mlflow-txtai` package and
            # cannot be checked statically
            and resolved[:2] != ["mlflow", "txtai"]
        ):
            function_name = ".".join(resolved)
            if func_def := self.index.resolve(function_name):
                if not (func_def.has_vararg or func_def.has_kwarg):
                    # Get all argument names from the function signature
                    all_args = func_def.args + func_def.kwonlyargs + func_def.posonlyargs
                    # Skip positional arguments that are already provided
                    remaining_args = all_args[len(node.args) :]
                    sig_args = set(remaining_args)
                    call_args = {kw.arg for kw in node.keywords if kw.arg}
                    if diff := call_args - sig_args:
                        self.linter._check(
                            Range.from_node(node),
                            rules.UnknownMlflowArguments(function_name, diff),
                        )
            else:
                self.linter._check(
                    Range.from_node(node), rules.UnknownMlflowFunction(function_name)
                )
        self.generic_visit(node)


class TypeAnnotationVisitor(ast.NodeVisitor):
    def __init__(self, linter: "Linter") -> None:
        self.linter = linter
        self.stack: list[ast.AST] = []

    def visit(self, node: ast.AST) -> None:
        self.stack.append(node)
        super().visit(node)
        self.stack.pop()

    def visit_Name(self, node: ast.Name) -> None:
        if rules.IncorrectTypeAnnotation.check(node):
            self.linter._check(Range.from_node(node), rules.IncorrectTypeAnnotation(node.id))

        if self._is_bare_generic_type(node):
            self.linter._check(Range.from_node(node), rules.UnparameterizedGenericType(node.id))

        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self._is_bare_generic_type(node):
            self.linter._check(
                Range.from_node(node), rules.UnparameterizedGenericType(ast.unparse(node))
            )

        self.generic_visit(node)

    def _is_bare_generic_type(self, node: ast.Name | ast.Attribute) -> bool:
        """Check if this node is a bare generic type (e.g., `dict` or `list` without parameters)."""
        if not rules.UnparameterizedGenericType.is_generic_type(node, self.linter.resolver):
            return False

        # Check if this node is the value of a Subscript (e.g., the 'dict' in 'dict[str, int]').
        # `[:-1]` skips the current node, which is the one being checked.
        for parent in reversed(self.stack[:-1]):
            if isinstance(parent, ast.Subscript) and parent.value is node:
                return False
        return True


class Linter(ast.NodeVisitor):
    def __init__(
        self,
        *,
        path: Path,
        config: Config,
        disables: list[DisableComment],
        index: SymbolIndex,
        cell: int | None = None,
        offset: Position | None = None,
    ) -> None:
        """
        Lints a Python file.

        Args:
            path: Path to the file being linted.
            config: Linter configuration declared within the pyproject.toml file.
            disables: All disable comments found in the source code.
            index: Symbol index for resolving function signatures.
            cell: Index of the cell being linted in a Jupyter notebook.
            offset: Position offset to apply to the line and column numbers of the violations.
        """
        self.stack: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef] = []
        self.path = path
        self.config = config
        self.disables = disables
        self.ignore: dict[str, set[int]] = {}
        for dc in disables:
            self.ignore.setdefault(dc.rule, set()).add(dc.line)
        self.cell = cell
        self.violations: list[Violation] = []
        self.in_TYPE_CHECKING = False
        self.is_mlflow_init_py = path == Path("mlflow", "__init__.py")
        self.is_test_file = path.name.startswith("test_")
        self.imported_modules: set[str] = set()
        self.top_level_imports: rules.redundant_lazy_import.TopLevelImports = {}
        self.lazy_modules: dict[str, Range] = {}
        self.offset = offset or Position(0, 0)
        self.resolver = Resolver()
        self.index = index
        self.ignored_rules = get_ignored_rules_for_file(path, config.per_file_ignores)
        self.prev_stmt: ast.stmt | None = None
        self.used_disables: set[tuple[str, int]] = set()

    def _check(self, range: Range, rule: rules.Rule) -> None:
        # Skip rules that are not selected in the config
        if rule.name not in self.config.select:
            return
        # Check line-level ignores (supports both start and end of range)
        if (lines := self.ignore.get(rule.name)) and (
            range.start.line in lines or range.end.line in lines
        ):
            if range.start.line in lines:
                self.used_disables.add((rule.name, range.start.line))
            if range.end.line in lines:
                self.used_disables.add((rule.name, range.end.line))
            return
        # Check per-file ignores
        if rule.name in self.ignored_rules:
            return
        self.violations.append(
            Violation(
                rule,
                self.path,
                range.shift(self.offset),
                self.cell,
            )
        )

    def _docstring(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    ) -> ast.Constant | None:
        if (
            isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            return node.body[0].value
        return None

    def _no_rst(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        if (
            (n := self._docstring(node))
            and isinstance(n.value, str)
            and (PARAM_REGEX.search(n.value) or RETURN_REGEX.search(n.value))
        ):
            self._check(Range.from_node(n), rules.NoRst())

    def _is_in_function(self) -> bool:
        if self.stack:
            return isinstance(self.stack[-1], (ast.FunctionDef, ast.AsyncFunctionDef))
        return False

    def _is_in_class(self) -> bool:
        if self.stack:
            return isinstance(self.stack[-1], ast.ClassDef)
        return False

    def _is_at_top_level(self) -> bool:
        return not self.stack

    def _parse_func_args(self, func: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
        args: list[str] = [arg.arg for arg in func.args.posonlyargs]

        args.extend(arg.arg for arg in func.args.args)

        args.extend(arg.arg for arg in func.args.kwonlyargs)

        if func.args.vararg:
            args.append(func.args.vararg.arg)

        if func.args.kwarg:
            args.append(func.args.kwarg.arg)

        if self._is_in_class():
            if any(isinstance(d, ast.Name) and d.id == "classmethod" for d in func.decorator_list):
                if "cls" in args:
                    args.remove("cls")
            elif any(
                isinstance(d, ast.Name) and d.id == "staticmethod" for d in func.decorator_list
            ):
                pass
            else:  # Instance method
                if "self" in args:
                    args.remove("self")

        return args

    def _test_name_typo(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not self.path.name.startswith("test_") or self._is_in_function():
            return

        if node.name.startswith("test") and not node.name.startswith("test_"):
            self._check(Range.from_node(node), rules.TestNameTypo())

    def _mlflow_class_name(self, node: ast.ClassDef) -> None:
        if "MLflow" in node.name or "MLFlow" in node.name:
            self._check(Range.from_node(node), rules.MlflowClassName())

    def _no_class_based_tests(self, node: ast.ClassDef) -> None:
        if rule := rules.NoClassBasedTests.check(node, self.path.name):
            self._check(Range.from_node(node), rule)

    def _redundant_test_docstring(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    ) -> None:
        if docstring_node := rules.RedundantTestDocstring.check(node, self.path.name):
            self._check(Range.from_node(docstring_node), rules.RedundantTestDocstring())

    def visit(self, node: ast.AST) -> None:
        super().visit(node)
        if isinstance(node, ast.stmt):
            self.prev_stmt = node

    def visit_Module(self, node: ast.Module) -> None:
        self.top_level_imports = rules.RedundantLazyImport.collect_top_level_imports(node)
        if docstring_node := rules.RedundantTestDocstring.check_module(node, self.path.name):
            self._check(Range.from_node(docstring_node), rules.RedundantTestDocstring())
        for func, rule in rules.DuplicateTestName.check(node, self.path.name):
            self._check(Range.from_node(func), rule)
        self.generic_visit(node)

    def _is_in_test(self) -> bool:
        if not self.is_test_file:
            return False

        if not self.stack:
            return False

        return self.stack[-1].name.startswith("test_")

    @classmethod
    def visit_example(
        cls, path: Path, config: Config, example: CodeBlock, index: SymbolIndex
    ) -> list[Violation]:
        try:
            tree = ast.parse(example.code)
        except SyntaxError:
            return [Violation(rules.ExampleSyntaxError(), path, example.range)]

        disables, noqas = parse_comments(example.code)
        # Only track disable comments for rules checked in examples
        disables = [dc for dc in disables if dc.rule in config.example_rules]
        linter = cls(
            path=path,
            config=config,
            disables=disables,
            index=index,
            offset=example.range.start,
        )
        linter.visit(tree)
        linter.visit_noqas(noqas)
        if index:
            v = ExampleVisitor(linter, index)
            v.visit(tree)
        linter.post_visit()
        active_rules = set(config.example_rules) | {rules.UnusedDisableComment.name}
        return [v for v in linter.violations if v.rule.name in active_rules]

    def visit_decorators(self, decorator_list: list[ast.expr]) -> None:
        for decorator in decorator_list:
            if rules.InvalidExperimentalDecorator.check(decorator, self.resolver):
                self._check(Range.from_node(decorator), rules.InvalidExperimentalDecorator())

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.stack.append(node)
        self._no_rst(node)
        self._syntax_error_example(node)
        self._mlflow_class_name(node)
        self._no_class_based_tests(node)
        self._redundant_test_docstring(node)
        self.visit_decorators(node.decorator_list)
        self._markdown_link(node)
        with self.resolver.scope():
            self.generic_visit(node)
        self.stack.pop()

    def _syntax_error_example(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    ) -> None:
        if node.name.startswith("_"):
            return
        if (docstring_node := self._docstring(node)) and isinstance(docstring_node.value, str):
            for code_block in _iter_code_blocks(docstring_node.value):
                # Adjust code block location to account for docstring position
                code_block.range = code_block.range.shift(Position(docstring_node.lineno - 1, 0))
                self.violations.extend(
                    Linter.visit_example(self.path, self.config, code_block, self.index)
                )

    def _param_mismatch(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        # TODO: Remove this guard clause to enforce the docstring param checks for all functions
        if node.name.startswith("_") and not (
            node.name.startswith("__") and node.name.endswith("__")
        ):
            return
        if (docstring_node := self._docstring(node)) and isinstance(docstring_node.value, str):
            if (doc_args := _parse_docstring_args(docstring_node.value)) and (
                func_args := self._parse_func_args(node)
            ):
                func_args_set = set(func_args)
                doc_args_set = set(doc_args)
                if diff := func_args_set - doc_args_set:
                    self._check(Range.from_node(node), rules.MissingDocstringParam(diff))

                if diff := doc_args_set - func_args_set:
                    self._check(Range.from_node(node), rules.ExtraneousDocstringParam(diff))

                if func_args_set == doc_args_set and func_args != doc_args:
                    params = [a for a, b in zip(func_args, doc_args) if a != b]
                    self._check(Range.from_node(node), rules.DocstringParamOrder(params))

    def _invalid_abstract_method(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if rules.InvalidAbstractMethod.check(node, self.resolver):
            self._check(Range.from_node(node), rules.InvalidAbstractMethod())

    def visit_Name(self, node: ast.Name) -> None:
        self.generic_visit(node)

    def _markdown_link(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        if (docstring := self._docstring(node)) and isinstance(docstring.value, str):
            if MARKDOWN_LINK_RE.search(docstring.value):
                self._check(Range.from_node(docstring), rules.MarkdownLink())

    def _pytest_mark_repeat(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        # Only check in test files
        if not self.path.name.startswith("test_"):
            return

        if deco := rules.PytestMarkRepeat.check(node.decorator_list, self.resolver):
            self._check(Range.from_node(deco), rules.PytestMarkRepeat())

    def _mock_patch_as_decorator(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        # Only check in test files
        if not self.path.name.startswith("test_"):
            return

        # Check all decorators, not just the first one
        for deco in node.decorator_list:
            if rules.MockPatchAsDecorator.check([deco], self.resolver):
                self._check(Range.from_node(deco), rules.MockPatchAsDecorator())

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._test_name_typo(node)
        self._syntax_error_example(node)
        self._param_mismatch(node)
        self._markdown_link(node)
        self._invalid_abstract_method(node)
        self._pytest_mark_repeat(node)
        self._mock_patch_as_decorator(node)
        self._redundant_test_docstring(node)

        for arg in node.args.args + node.args.kwonlyargs + node.args.posonlyargs:
            if arg.annotation:
                self.visit_type_annotation(arg.annotation)

        if node.returns:
            self.visit_type_annotation(node.returns)

        self.stack.append(node)
        self._no_rst(node)
        self.visit_decorators(node.decorator_list)
        self._check_walrus_operator(node)
        with self.resolver.scope():
            self.generic_visit(node)
        self.stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._test_name_typo(node)
        self._syntax_error_example(node)
        self._param_mismatch(node)
        self._markdown_link(node)
        self._invalid_abstract_method(node)
        self._pytest_mark_repeat(node)
        self._mock_patch_as_decorator(node)
        self._redundant_test_docstring(node)

        for arg in node.args.args + node.args.kwonlyargs + node.args.posonlyargs:
            if arg.annotation:
                self.visit_type_annotation(arg.annotation)

        if node.returns:
            self.visit_type_annotation(node.returns)

        self.stack.append(node)
        self._no_rst(node)
        self.visit_decorators(node.decorator_list)
        self._check_walrus_operator(node)
        with self.resolver.scope():
            self.generic_visit(node)
        self.stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        self.resolver.add_import(node)
        for alias in node.names:
            root_module = alias.name.split(".", 1)[0]
            if self._is_in_function() and rules.LazyImport.check(alias.name):
                self._check(Range.from_node(node), rules.LazyImport())
            elif self._is_in_function() and rules.RedundantLazyImport.check_import(
                node, alias, self.top_level_imports, self.stack
            ):
                self._check(Range.from_node(node), rules.RedundantLazyImport())

            if (
                alias.name.split(".", 1)[0] == "typing_extensions"
                and alias.name not in self.config.typing_extensions_allowlist
            ):
                self._check(
                    Range.from_node(node),
                    rules.TypingExtensions(
                        full_name=alias.name,
                        allowlist=self.config.typing_extensions_allowlist,
                    ),
                )

            if self._is_at_top_level() and not self.in_TYPE_CHECKING:
                self._check_forbidden_top_level_import(node, root_module)
                if alias.name == "mlflow":
                    self._check_forbidden_root_import(node)

        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.resolver.add_import_from(node)

        root_module = node.module and node.module.split(".", 1)[0]
        if self._is_in_function() and rules.LazyImport.check(node.module):
            self._check(Range.from_node(node), rules.LazyImport())
        elif self._is_in_function() and rules.RedundantLazyImport.check_import_from(
            node, self.top_level_imports, self.stack
        ):
            self._check(Range.from_node(node), rules.RedundantLazyImport())

        if self.in_TYPE_CHECKING and self.is_mlflow_init_py:
            for alias in node.names:
                self.imported_modules.add(f"{node.module}.{alias.name}")

        if root_module == "typing_extensions":
            for alias in node.names:
                full_name = f"{node.module}.{alias.name}"
                if full_name not in self.config.typing_extensions_allowlist:
                    self._check(
                        Range.from_node(node),
                        rules.TypingExtensions(
                            full_name=full_name,
                            allowlist=self.config.typing_extensions_allowlist,
                        ),
                    )

        if node.module and self._is_at_top_level() and not self.in_TYPE_CHECKING:
            self._check_forbidden_top_level_import(node, node.module)
            if node.module == "mlflow":
                self._check_forbidden_root_import(node)

        if not self.is_mlflow_init_py:
            for alias in node.names:
                if alias.name.split(".")[-1] == "set_active_model":
                    self._check_forbidden_set_active_model_usage(node)

        # Check for forbidden make_judge import in builtin_scorers.py
        if self.path.name == "builtin_scorers.py" and node.module:
            for alias in node.names:
                if alias.name == "make_judge" and (
                    node.module == "mlflow.genai.judges.make_judge"
                    or node.module.endswith(".make_judge")
                ):
                    self._check(
                        Range.from_node(node),
                        rules.ForbiddenMakeJudgeInBuiltinScorers(),
                    )

        self.generic_visit(node)

    def _check_forbidden_top_level_import(
        self, node: ast.Import | ast.ImportFrom, module: str
    ) -> None:
        for file_pat, libs in self.config.forbidden_top_level_imports.items():
            if fnmatch.fnmatch(str(self.path), file_pat) and any(
                module.startswith(lib) for lib in libs
            ):
                self._check(
                    Range.from_node(node),
                    rules.ForbiddenTopLevelImport(module=module),
                )

    def _in_mlflow_package(self) -> bool:
        # The facade in `mlflow/__init__.py` re-exports submodules, so its own
        # `from mlflow import ...` is not a back-import.
        return self.path.parts[0] == "mlflow" and not self.is_mlflow_init_py

    def _check_forbidden_root_import(self, node: ast.Import | ast.ImportFrom) -> None:
        if self._in_mlflow_package():
            self._check(Range.from_node(node), rules.ForbiddenRootImport())

    def _check_forbidden_set_active_model_usage(
        self,
        node: ast.Import | ast.ImportFrom,
    ) -> None:
        self._check(
            Range.from_node(node),
            rules.ForbiddenSetActiveModelUsage(),
        )

    def visit_Call(self, node: ast.Call) -> None:
        if (
            self.is_mlflow_init_py
            and isinstance(node.func, ast.Name)
            and node.func.id == "LazyLoader"
        ):
            last_arg = node.args[-1]
            if (
                isinstance(last_arg, ast.Constant)
                and isinstance(last_arg.value, str)
                and last_arg.value.startswith("mlflow.")
            ):
                self.lazy_modules[last_arg.value] = Range.from_node(node)

        if rules.LogModelArtifactPath.check(node, self.index):
            self._check(Range.from_node(node), rules.LogModelArtifactPath())

        if rules.UseSysExecutable.check(node, self.resolver):
            self._check(Range.from_node(node), rules.UseSysExecutable())

        if rules.ForbiddenSetActiveModelUsage.check(node, self.resolver):
            self._check(Range.from_node(node), rules.ForbiddenSetActiveModelUsage())

        if rules.ForbiddenMakeJudgeInBuiltinScorers.check(node, self.resolver, self.path):
            self._check(Range.from_node(node), rules.ForbiddenMakeJudgeInBuiltinScorers())

        if expr := rules.ForbiddenDeprecationWarning.check(node, self.resolver):
            self._check(Range.from_node(expr), rules.ForbiddenDeprecationWarning())

        if rules.UnnamedThread.check(node, self.resolver):
            self._check(Range.from_node(node), rules.UnnamedThread())

        if rules.UnnamedThreadPool.check(node, self.resolver):
            self._check(Range.from_node(node), rules.UnnamedThreadPool())

        if rules.IsinstanceUnionSyntax.check(node):
            self._check(Range.from_node(node), rules.IsinstanceUnionSyntax())

        if rules.SubprocessCheckCall.check(node, self.resolver):
            self._check(Range.from_node(node), rules.SubprocessCheckCall())

        if self._is_in_test() and rules.OsChdirInTest.check(node, self.resolver):
            self._check(Range.from_node(node), rules.OsChdirInTest())

        if self._is_in_test() and rules.TempfileInTest.check(node, self.resolver):
            self._check(Range.from_node(node), rules.TempfileInTest())

        if self._is_in_test() and rules.MockPatchDictEnviron.check(node, self.resolver):
            self._check(Range.from_node(node), rules.MockPatchDictEnviron())

        if self._is_in_test() and rules.RedundantMockReturnValue.check(node, self.resolver):
            self._check(Range.from_node(node), rules.RedundantMockReturnValue())

        if self._is_in_test() and rules.OsEnvironDeleteInTest.check(node, self.resolver):
            self._check(Range.from_node(node), rules.OsEnvironDeleteInTest())

        if rules.UseGhToken.check(node, self.resolver):
            self._check(Range.from_node(node), rules.UseGhToken())

        if rule := rules.PreferOsEnviron.check(node, self.resolver):
            self._check(Range.from_node(node), rule)

        if rules.UnsafeVersionParse.check(node, self.resolver):
            self._check(Range.from_node(node), rules.UnsafeVersionParse())

        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if rules.ImplicitOptional.check(node):
            self._check(Range.from_node(node.annotation), rules.ImplicitOptional())

        if node.annotation:
            self.visit_type_annotation(node.annotation)

        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if self._is_in_test() and rules.OsEnvironSetInTest.check(node, self.resolver):
            self._check(Range.from_node(node), rules.OsEnvironSetInTest())

        if rules.MultiAssign.check(node):
            self._check(Range.from_node(node), rules.MultiAssign())

        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        if self._is_in_test() and rules.OsEnvironDeleteInTest.check(node, self.resolver):
            self._check(Range.from_node(node), rules.OsEnvironDeleteInTest())
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        if rules.PreferDictUnion.check(node):
            self._check(Range.from_node(node), rules.PreferDictUnion())
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if rules.PreferNext.check(node):
            self._check(Range.from_node(node), rules.PreferNext())
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if rules.ExceptBoolOp.check(node):
            self._check(Range.from_node(node), rules.ExceptBoolOp())

        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if rules.MajorVersionCheck.check(node, self.resolver):
            self._check(Range.from_node(node), rules.MajorVersionCheck())
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        if self.prev_stmt and rules.AssignBeforeAppend.check(node, self.prev_stmt):
            self._check(Range.from_node(node), rules.AssignBeforeAppend())
        self.generic_visit(node)

    def visit_type_annotation(self, node: ast.expr) -> None:
        visitor = TypeAnnotationVisitor(self)
        visitor.visit(node)

    def visit_If(self, node: ast.If) -> None:
        prev = self.in_TYPE_CHECKING
        if (resolved := self.resolver.resolve(node.test)) and resolved == [
            "typing",
            "TYPE_CHECKING",
        ]:
            self.in_TYPE_CHECKING = True
        self.generic_visit(node)
        self.in_TYPE_CHECKING = prev

    def _check_walrus_operator(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        visitor = rules.WalrusOperatorVisitor()
        visitor.visit(node)
        for stmt in visitor.violations:
            self._check(Range.from_node(stmt), rules.UseWalrusOperator())

    def visit_With(self, node: ast.With) -> None:
        # Only check in test files
        if self.path.name.startswith("test_") and rules.NestedMockPatch.check(node, self.resolver):
            self._check(Range.from_node(node), rules.NestedMockPatch())
        self.generic_visit(node)

    def post_visit(self) -> None:
        if self.is_mlflow_init_py and (diff := self.lazy_modules.keys() - self.imported_modules):
            for mod in diff:
                if range := self.lazy_modules.get(mod):
                    self._check(range, rules.LazyModule())

        for dc in self.disables:
            if (dc.rule, dc.line) not in self.used_disables:
                self._check(
                    Range(Position(dc.comment_line, dc.column)),
                    rules.UnusedDisableComment(dc.rule),
                )

    def visit_noqas(self, noqas: Iterable[Noqa]) -> None:
        for noqa in noqas:
            self.visit_noqa(noqa)

    def visit_noqa(self, noqa: Noqa) -> None:
        if rule := rules.DoNotDisable.check(noqa.rules):
            self._check(Range.from_noqa(noqa), rule)

    def visit_file_content(self, src: str) -> None:
        if rules.NoShebang.check(src):
            self._check(Range(Position(0, 0)), rules.NoShebang())


def _has_trace_ui_content(output: dict[str, Any]) -> bool:
    """Check if an output contains MLflow trace UI content."""
    data = output.get("data")
    if not data:
        return False

    # Check only HTML outputs since trace UI content is only added to text/html
    html = data.get("text/html")
    if not html:
        return False

    return any("static-files/lib/notebook-trace-renderer/index.html" in line for line in html)


def _lint_cell(
    path: Path,
    config: Config,
    cell: dict[str, Any],
    cell_index: int,
    index: SymbolIndex,
) -> list[Violation]:
    violations: list[Violation] = []
    type_ = cell.get("cell_type")

    # Check for forbidden trace UI iframe in cell outputs
    if outputs := cell.get("outputs"):
        for output in outputs:
            if _has_trace_ui_content(output):
                violations.append(
                    Violation(
                        rules.ForbiddenTraceUIInNotebook(),
                        path,
                        Range(Position(0, 0)),
                        cell=cell_index,
                    )
                )
                break

    if type_ != "code":
        return violations

    src = "\n".join(cell.get("source", []))
    try:
        tree = ast.parse(src)
    except SyntaxError:
        # Ignore non-python cells such as `!pip install ...`
        return violations

    disables, noqas = parse_comments(src)
    linter = Linter(
        path=path,
        config=config,
        disables=disables,
        index=index,
        cell=cell_index,
    )
    linter.visit(tree)
    linter.visit_noqas(noqas)
    linter.post_visit()
    violations.extend(linter.violations)

    if not src.strip():
        violations.append(
            Violation(
                rules.EmptyNotebookCell(),
                path,
                Range(Position(0, 0)),
                cell=cell_index,
            )
        )
    return violations


def _has_h1_header(cells: list[dict[str, Any]]) -> bool:
    return any(
        line.strip().startswith("# ")
        for cell in cells
        if cell.get("cell_type") == "markdown"
        for line in cell.get("source", [])
    )


def lint_file(path: Path, code: str, config: Config, index: SymbolIndex) -> list[Violation]:
    if path.is_absolute():
        raise ValueError(f"Path must be relative: {path}")
    if path.suffix == ".ipynb":
        violations = []
        if cells := json.loads(code).get("cells"):
            for cell_idx, cell in enumerate(cells, start=1):
                violations.extend(
                    _lint_cell(
                        path=path,
                        config=config,
                        index=index,
                        cell=cell,
                        cell_index=cell_idx,
                    )
                )
            if (rules.MissingNotebookH1Header.name in config.select) and not _has_h1_header(cells):
                violations.append(
                    Violation(
                        rules.MissingNotebookH1Header(),
                        path,
                        Range(Position(0, 0)),
                    )
                )
        return violations
    elif path.suffix in {".rst", ".md", ".mdx"}:
        violations = []
        code_blocks = (
            _iter_code_blocks(code) if path.suffix == ".rst" else _iter_md_code_blocks(code)
        )
        for code_block in code_blocks:
            violations.extend(Linter.visit_example(path, config, code_block, index))
        return violations
    else:
        disables, noqas = parse_comments(code)
        linter = Linter(
            path=path,
            config=config,
            disables=disables,
            index=index,
        )
        module = ast.parse(code)
        linter.visit(module)
        linter.visit_noqas(noqas)
        linter.visit_file_content(code)
        linter.post_visit()
        return linter.violations
