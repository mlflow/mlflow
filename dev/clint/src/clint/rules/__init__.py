from clint.rules.assign_before_append import AssignBeforeAppend
from clint.rules.base import Rule
from clint.rules.do_not_disable import DoNotDisable
from clint.rules.docstring_param_order import DocstringParamOrder
from clint.rules.duplicate_test_name import DuplicateTestName
from clint.rules.empty_notebook_cell import EmptyNotebookCell
from clint.rules.example_syntax_error import ExampleSyntaxError
from clint.rules.except_bool_op import ExceptBoolOp
from clint.rules.extraneous_docstring_param import ExtraneousDocstringParam
from clint.rules.forbidden_deprecation_warning import ForbiddenDeprecationWarning
from clint.rules.forbidden_make_judge_in_builtin_scorers import (
    ForbiddenMakeJudgeInBuiltinScorers,
)
from clint.rules.forbidden_root_import import ForbiddenRootImport
from clint.rules.forbidden_set_active_model_usage import ForbiddenSetActiveModelUsage
from clint.rules.forbidden_top_level_import import ForbiddenTopLevelImport
from clint.rules.forbidden_trace_ui_in_notebook import ForbiddenTraceUIInNotebook
from clint.rules.get_artifact_uri import GetArtifactUri
from clint.rules.implicit_optional import ImplicitOptional
from clint.rules.incorrect_type_annotation import IncorrectTypeAnnotation
from clint.rules.invalid_abstract_method import InvalidAbstractMethod
from clint.rules.invalid_experimental_decorator import InvalidExperimentalDecorator
from clint.rules.isinstance_union_syntax import IsinstanceUnionSyntax
from clint.rules.lazy_import import LazyImport
from clint.rules.lazy_module import LazyModule
from clint.rules.log_model_artifact_path import LogModelArtifactPath
from clint.rules.markdown_link import MarkdownLink
from clint.rules.missing_docstring_param import MissingDocstringParam
from clint.rules.missing_notebook_h1_header import MissingNotebookH1Header
from clint.rules.mlflow_class_name import MlflowClassName
from clint.rules.mock_patch_as_decorator import MockPatchAsDecorator
from clint.rules.mock_patch_dict_environ import MockPatchDictEnviron
from clint.rules.multi_assign import MultiAssign
from clint.rules.nested_mock_patch import NestedMockPatch
from clint.rules.no_class_based_tests import NoClassBasedTests
from clint.rules.no_rst import NoRst
from clint.rules.no_shebang import NoShebang
from clint.rules.os_chdir_in_test import OsChdirInTest
from clint.rules.os_environ_delete_in_test import OsEnvironDeleteInTest
from clint.rules.os_environ_set_in_test import OsEnvironSetInTest
from clint.rules.prefer_dict_union import PreferDictUnion
from clint.rules.prefer_next import PreferNext
from clint.rules.prefer_os_environ import PreferOsEnviron
from clint.rules.pytest_mark_repeat import PytestMarkRepeat
from clint.rules.redundant_lazy_import import RedundantLazyImport
from clint.rules.redundant_mock_return_value import RedundantMockReturnValue
from clint.rules.redundant_test_docstring import RedundantTestDocstring
from clint.rules.subprocess_check_call import SubprocessCheckCall
from clint.rules.tempfile_in_test import TempfileInTest
from clint.rules.test_name_typo import TestNameTypo
from clint.rules.typing_extensions import TypingExtensions
from clint.rules.unknown_mlflow_arguments import UnknownMlflowArguments
from clint.rules.unknown_mlflow_function import UnknownMlflowFunction
from clint.rules.unnamed_thread import UnnamedThread
from clint.rules.unnamed_thread_pool import UnnamedThreadPool
from clint.rules.unparameterized_generic_type import UnparameterizedGenericType
from clint.rules.unsafe_version_parse import UnsafeVersionParse
from clint.rules.unused_disable_comment import UnusedDisableComment
from clint.rules.use_gh_token import UseGhToken
from clint.rules.use_sys_executable import UseSysExecutable
from clint.rules.use_walrus_operator import UseWalrusOperator, WalrusOperatorVisitor
from clint.rules.version_major_check import MajorVersionCheck

ALL_RULES = {rule.name for rule in Rule.__subclasses__()}


__all__ = [
    "ALL_RULES",
    "Rule",
    "DoNotDisable",
    "DocstringParamOrder",
    "DuplicateTestName",
    "EmptyNotebookCell",
    "ExampleSyntaxError",
    "ExceptBoolOp",
    "ExtraneousDocstringParam",
    "ForbiddenDeprecationWarning",
    "ForbiddenMakeJudgeInBuiltinScorers",
    "ForbiddenRootImport",
    "ForbiddenSetActiveModelUsage",
    "ForbiddenTopLevelImport",
    "GetArtifactUri",
    "ForbiddenTraceUIInNotebook",
    "ImplicitOptional",
    "IncorrectTypeAnnotation",
    "IsinstanceUnionSyntax",
    "InvalidAbstractMethod",
    "InvalidExperimentalDecorator",
    "LazyImport",
    "LazyModule",
    "LogModelArtifactPath",
    "MarkdownLink",
    "MissingDocstringParam",
    "MissingNotebookH1Header",
    "MlflowClassName",
    "MockPatchDictEnviron",
    "MockPatchAsDecorator",
    "NestedMockPatch",
    "NoClassBasedTests",
    "NoRst",
    "NoShebang",
    "OsChdirInTest",
    "OsEnvironDeleteInTest",
    "OsEnvironSetInTest",
    "PreferDictUnion",
    "PreferNext",
    "PreferOsEnviron",
    "PytestMarkRepeat",
    "RedundantLazyImport",
    "RedundantMockReturnValue",
    "RedundantTestDocstring",
    "SubprocessCheckCall",
    "TempfileInTest",
    "TestNameTypo",
    "UnnamedThreadPool",
    "TypingExtensions",
    "UnknownMlflowArguments",
    "UnknownMlflowFunction",
    "MultiAssign",
    "UnnamedThread",
    "UnparameterizedGenericType",
    "UnsafeVersionParse",
    "UnusedDisableComment",
    "AssignBeforeAppend",
    "UseGhToken",
    "UseSysExecutable",
    "UseWalrusOperator",
    "WalrusOperatorVisitor",
    "MajorVersionCheck",
]
