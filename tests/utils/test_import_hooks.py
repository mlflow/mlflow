import subprocess
import sys

import pytest

_SCRIPT = """
import importlib
import sys
from threading import Thread

from mlflow.utils import import_hooks

sys.path.insert(0, sys.argv[1])
from hook_state import callback_started, loading

register = getattr(import_hooks, sys.argv[2])
if sys.argv[3] == "True":
    register(lambda module: None, "sys")

worker = Thread(target=lambda: importlib.import_module("hook_target"), daemon=True)
worker.start()
assert loading.wait(10)


def callback(module):
    callback_started.set()
    importlib.import_module("hook_target")


register(callback, "sys")
worker.join(10)
assert not worker.is_alive()
"""


@pytest.mark.parametrize("register", ["register_post_import_hook", "register_import_error_hook"])
@pytest.mark.parametrize("already_registered", [False, True])
def test_immediate_hook_does_not_deadlock_concurrent_import(tmp_path, register, already_registered):
    (tmp_path / "hook_state.py").write_text(
        "from threading import Event\nloading, callback_started = Event(), Event()\n"
    )
    # Holds its module lock while waiting for the hook callback to start, then imports
    # another module, which requires the import hook registry lock in `find_spec`.
    (tmp_path / "hook_target.py").write_text(
        "from hook_state import callback_started, loading\n"
        "loading.set()\n"
        "assert callback_started.wait(10)\n"
        "import hook_dependency\n"
    )
    (tmp_path / "hook_dependency.py").touch()
    # Run in a subprocess so that a deadlock doesn't hang the test session.
    subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(tmp_path), register, str(already_registered)],
        check=True,
        timeout=15,
    )


_SUBMODULE_SCRIPT = """
import importlib
import sys
from threading import Thread

from mlflow.utils import import_hooks

sys.path.insert(0, sys.argv[1])
from hook_state import finding, loading

find_spec = import_hooks.ImportHookFinder.find_spec


def find_spec_with_signal(self, fullname, path, target=None):
    if fullname == "hook_pkg.sub":
        finding.set()
    return find_spec(self, fullname, path, target)


import_hooks.ImportHookFinder.find_spec = find_spec_with_signal
hooked = []
import_hooks.register_post_import_hook(hooked.append, "hook_pkg.sub")
worker = Thread(target=lambda: importlib.import_module("hook_pkg"), daemon=True)
worker.start()
assert loading.wait(10)
module = importlib.import_module("hook_pkg.sub")
assert hooked == [module]
worker.join(10)
assert not worker.is_alive()
assert "hook_dependency" in sys.modules
"""


def test_hooked_submodule_import_does_not_deadlock_concurrent_parent_import(tmp_path):
    (tmp_path / "hook_state.py").write_text(
        "from threading import Event\nfinding, loading = Event(), Event()\n"
    )
    pkg = tmp_path / "hook_pkg"
    pkg.mkdir()
    # Holds its module lock until the main thread is inside `ImportHookFinder.find_spec` for
    # the hooked submodule, which runs with the global import lock held, then imports another
    # module, which requires the global import lock.
    (pkg / "__init__.py").write_text(
        "from hook_state import finding, loading\n"
        "loading.set()\n"
        "assert finding.wait(10)\n"
        "import hook_dependency\n"
    )
    (pkg / "sub.py").touch()
    (tmp_path / "hook_dependency.py").touch()
    # Run in a subprocess so that a deadlock doesn't hang the test session.
    subprocess.run([sys.executable, "-c", _SUBMODULE_SCRIPT, str(tmp_path)], check=True, timeout=15)


_PARENT_AND_SUBMODULE_HOOKS_SCRIPT = """
import importlib
import sys
from threading import RLock, Thread

from mlflow.utils import import_hooks

sys.path.insert(0, sys.argv[1])
from hook_state import loading, sub_hook_started

# Mimics `autologging_conf_lock`, which `mlflow.autolog()` hooks for `pyspark` and
# `pyspark.ml` share.
lock = RLock()
hooked = []


def parent_hook(module):
    with lock:
        hooked.append(module.__name__)


def sub_hook(module):
    with lock:
        sub_hook_started.set()
        importlib.import_module("hook_pkg")
        hooked.append(module.__name__)


import_hooks.register_post_import_hook(parent_hook, "hook_pkg")
import_hooks.register_post_import_hook(sub_hook, "hook_pkg.sub")
worker = Thread(target=lambda: importlib.import_module("hook_pkg"), daemon=True)
worker.start()
assert loading.wait(10)
importlib.import_module("hook_pkg.sub")
worker.join(10)
assert not worker.is_alive()
assert hooked == ["hook_pkg", "hook_pkg.sub"]
"""


def test_submodule_hook_waits_for_concurrent_parent_import(tmp_path):
    (tmp_path / "hook_state.py").write_text(
        "from threading import Event\n"
        "loading, sub_hook_started, sub_loaded = Event(), Event(), Event()\n"
    )
    pkg = tmp_path / "hook_pkg"
    pkg.mkdir()
    # Stays initializing until the submodule is loaded on the main thread and then either
    # waits for this package or enters its hook. The latter holds the shared lock, so the
    # test deadlocks if the submodule's hooks don't wait for this package.
    (pkg / "__init__.py").write_text(
        "import importlib\n"
        "from hook_state import loading, sub_hook_started, sub_loaded\n"
        "lock_unlock_module = importlib._bootstrap._lock_unlock_module\n"
        "def signal_parent_wait(name):\n"
        "    if name == __name__:\n"
        "        sub_hook_started.set()\n"
        "    return lock_unlock_module(name)\n"
        "importlib._bootstrap._lock_unlock_module = signal_parent_wait\n"
        "loading.set()\n"
        "assert sub_loaded.wait(10)\n"
        "assert sub_hook_started.wait(10)\n"
    )
    (pkg / "sub.py").write_text("from hook_state import sub_loaded\nsub_loaded.set()\n")
    # Run in a subprocess so that a deadlock doesn't hang the test session.
    subprocess.run(
        [sys.executable, "-c", _PARENT_AND_SUBMODULE_HOOKS_SCRIPT, str(tmp_path)],
        check=True,
        timeout=15,
    )


_SUBMODULE_IMPORT_DURING_PARENT_HOOK_SCRIPT = """
import importlib
import sys
from threading import Event, RLock, Thread

from mlflow.utils import import_hooks

sys.path.insert(0, sys.argv[1])

# Mimics `autologging_conf_lock`, which `mlflow.autolog()` hooks for `pyspark` and
# `pyspark.ml` share.
lock = RLock()
parent_hook_started = Event()
hooked = []


def parent_hook(module):
    parent_hook_started.set()
    with lock:
        hooked.append(module.__name__)


def sub_hook(module):
    hooked.append(module.__name__)


import_hooks.register_post_import_hook(parent_hook, "hook_pkg")
import_hooks.register_post_import_hook(sub_hook, "hook_pkg.sub")
worker = Thread(target=lambda: importlib.import_module("hook_pkg"), daemon=True)
with lock:
    worker.start()
    assert parent_hook_started.wait(10)
    importlib.import_module("hook_pkg.sub")
worker.join(10)
assert not worker.is_alive()
assert hooked == ["hook_pkg.sub", "hook_pkg"]
"""


def test_submodule_hook_does_not_wait_for_hooks_of_initialized_parent(tmp_path):
    pkg = tmp_path / "hook_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").touch()
    (pkg / "sub.py").touch()
    # Run in a subprocess so that a deadlock doesn't hang the test session.
    subprocess.run(
        [sys.executable, "-c", _SUBMODULE_IMPORT_DURING_PARENT_HOOK_SCRIPT, str(tmp_path)],
        check=True,
        timeout=15,
    )
