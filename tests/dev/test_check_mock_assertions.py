import subprocess
import textwrap

import pytest

from dev.check_mock_assertions import check, check_source


def _lines(source: str) -> list[int]:
    source = textwrap.dedent(source)
    return [e.line for e in check_source(source, "t.py", set(range(1, source.count("\n") + 2)))]


@pytest.mark.parametrize(
    "source",
    [
        """
        def test_a():
            with mock.patch("a.b"):
                run()
        """,
        """
        def test_a():
            with mock.patch("a.b", return_value=1) as m:
                run()
        """,
        """
        def test_a():
            with mock.patch.object(Foo, "bar") as m:
                m.return_value.baz = 1
                run()
        """,
        """
        def test_a():
            with patch("a.b", side_effect=ValueError):
                run()
        """,
        """
        async def test_a():
            with (
                mock.patch("x"),
                pytest.raises(ValueError),
            ):
                await run()
        """,
        """
        def test_a():
            store = Mock()
            with mock.patch("a.get_store", return_value=store):
                run()
            store.upsert.assert_called_once()
        """,
        """
        def test_a():
            with mock.patch("a.b") as m:
                run()
            m.assert_called_once()
            with mock.patch("a.c") as m:
                run()
        """,
        """
        @pytest.fixture
        def stub():
            with mock.patch("a.b"):
                yield
        """,
        """
        def test_a():
            with mock.patch("a.b") as m:
                m().x.return_value = 1
                run()
        """,
        """
        def test_a():
            with mock.patch("a.b") as m:
                m.configure_mock(x=1)
                run()
        """,
    ],
)
def test_flags_unverified_mock(source):
    assert len(_lines(source)) == 1


@pytest.mark.parametrize(
    "source",
    [
        """
        def test_a():
            with mock.patch("a.b") as m:
                run()
            m.assert_called_once_with(1)
        """,
        """
        def test_a():
            with mock.patch("a.b") as m:
                run()
            assert m.call_count == 2
        """,
        """
        def test_a():
            with mock.patch("a.b") as m:
                run()
            m.return_value.close.assert_called_once()
        """,
        """
        def test_a():
            with mock.patch("a.Client") as mock_cls:
                client = mock_cls.return_value
                run()
            client.close.assert_called_once()
        """,
        """
        def test_a():
            with mock.patch("a.b") as m:
                check_calls(m)
        """,
        """
        def test_a():
            def helper():
                with mock.patch("a.b") as m:
                    run()
                return m

            helper().assert_called_once()
        """,
        """
        @pytest.fixture
        def client():
            with mock.patch("a.Client") as mock_cls:
                yield mock_cls.return_value
        """,
        """
        def test_a():
            with mock.patch("a.b") as m:
                assert run() == m.return_value
        """,
        """
        def test_a():
            with mock.patch("a.b") as m:
                check_calls(m.return_value)
        """,
        """
        def test_a():
            with mock.patch("a.b") as m:
                run()
            m().x.assert_called_once()
        """,
        """
        def test_a():
            with mock.patch("a.b") as m:
                def check():
                    m.assert_called_once()

                run()
                check()
        """,
        """
        def test_a():
            with mock.patch.dict(os.environ, {"A": "1"}):
                run()
        """,
        """
        def test_a():
            with mock.patch("a.b", new=1), mock.patch.object(Foo, "bar", 2):
                run()
        """,
    ],
)
def test_ignores_verified_or_non_mock_patch(source):
    assert _lines(source) == []


def test_reports_nested_function_once():
    source = """
def test_a():
    def helper():
        with mock.patch("a.b"):
            run()
"""
    assert _lines(source) == [4]


def test_separates_nested_function_binding_same_name():
    source = """
def test_a():
    with mock.patch("a.b") as m:
        def helper():
            with mock.patch("a.c") as m:
                run()

        helper()
    m.assert_called_once()
"""
    assert _lines(source) == [5]


def test_only_checks_added_lines():
    source = textwrap.dedent("""
        def test_a():
            with mock.patch("old"):
                run()

        def test_b():
            with mock.patch("new"):
                run()
    """)
    assert [e.line for e in check_source(source, "t.py", {7, 8})] == [7]


def test_check_uses_git_diff(tmp_path, monkeypatch):
    def git(*args):
        subprocess.check_call(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args])

    monkeypatch.chdir(tmp_path)
    git("init", "-q")
    test_file = tmp_path / "tests" / "sub" / "test_x.py"
    test_file.parent.mkdir(parents=True)
    old = 'def test_old():\n    with mock.patch("a"):\n        run()\n'
    test_file.write_text(old)
    (tmp_path / "src.py").write_text('with mock.patch("a"):\n    pass\n')
    git("add", ".")
    git("commit", "-qm", "base")
    test_file.write_text(old + '\n\ndef test_new():\n    with mock.patch("b"):\n        run()\n')
    git("commit", "-qam", "head")

    errors = check("HEAD^1", "HEAD")

    assert [(e.file_path, e.line) for e in errors] == [("tests/sub/test_x.py", 7)]


def test_check_includes_renamed_files(tmp_path, monkeypatch):
    def git(*args):
        subprocess.check_call(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args])

    monkeypatch.chdir(tmp_path)
    git("init", "-q")
    (tmp_path / "tests").mkdir()
    old = "".join(
        f'def test_{i}():\n    with mock.patch("a"):\n        run()\n\n' for i in range(5)
    )
    (tmp_path / "tests" / "test_old.py").write_text(old)
    git("add", ".")
    git("commit", "-qm", "base")
    git("mv", "tests/test_old.py", "tests/test_new.py")
    (tmp_path / "tests" / "test_new.py").write_text(
        old + 'def test_new():\n    with mock.patch("b"):\n        run()\n'
    )
    git("commit", "-qam", "head")

    errors = check("HEAD^1", "HEAD")

    assert [(e.file_path, e.line) for e in errors] == [("tests/test_new.py", 22)]
