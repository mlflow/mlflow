import threading
import time
from unittest import mock

import pytest
import requests

from mlflow.deployments.databricks import failover
from mlflow.deployments.databricks.failover import (
    Attempt,
    Control,
    ExternalControl,
    FailoverError,
    FailoverStrategy,
    Step,
    TryNextAfter,
    WorkspaceCircuitBreaker,
    WorkspaceFailoverGroup,
    _AttemptError,
    _DatabricksTransport,
    _NotReady,
    _Rejected,
)
from mlflow.exceptions import MlflowException

EAST = "https://east.cloud.databricks.com"
WEST = "https://west.cloud.databricks.com"


def answers(value, delay=0.0):
    def behavior(endpoint, inputs, timeout):
        time.sleep(delay)
        return {"outputs": [value]}

    return behavior


def fails(status_code=503, delay=0.0):
    def behavior(endpoint, inputs, timeout):
        time.sleep(delay)
        raise _AttemptError(f"answered {status_code}", status_code=status_code)

    return behavior


def rejects(status_code=400, delay=0.0):
    def behavior(endpoint, inputs, timeout):
        time.sleep(delay)
        raise _Rejected(f"answered {status_code}", status_code=status_code)

    return behavior


def not_ready(endpoint, inputs, timeout):
    raise _NotReady("still looking up")


class FakeTransport:
    def __init__(self, **behaviors):
        self.behaviors = {EAST: behaviors["east"], WEST: behaviors["west"]}
        self.workspaces = [EAST, WEST]
        self.calls = []

    def call(self, workspace, endpoint, inputs, timeout, on_send=None):
        self.calls.append(workspace)
        if on_send is not None:
            on_send()
        return self.behaviors[workspace](endpoint, inputs, timeout)


class Recorder(FailoverStrategy):
    def __init__(self):
        self.attempts: list[Attempt] = []

    def record(self, attempt):
        self.attempts.append(attempt)

    def results(self):
        return [(a.workspace, a.result) for a in self.attempts if a.result != "slow"]

    def slow(self):
        return [a.workspace for a in self.attempts if a.result == "slow"]


@pytest.fixture
def make_group():
    groups = []

    def make(transport, strategies=(), timeout=2.0, on_change=None):
        group = WorkspaceFailoverGroup(
            [EAST, WEST],
            timeout=timeout,
            strategies=strategies,
            on_change=on_change,
            _transport=transport,
        )
        groups.append(group)
        return group

    yield make
    for group in groups:
        group.close()


def breaker(**kwargs):
    kwargs = {
        "failures": 3,
        "seconds": 60,
        "reset_after_seconds": None,
        "_random": lambda: 1.0,
        **kwargs,
    }
    return WorkspaceCircuitBreaker(**kwargs)


def wait_for(condition, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def test_first_workspace_answers(make_group):
    transport = FakeTransport(east=answers("east"), west=answers("west"))
    group = make_group(transport)
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    assert transport.calls == [EAST]


@pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504])
def test_moves_to_next_workspace_on_failure(make_group, status_code):
    transport = FakeTransport(east=fails(status_code), west=answers("west"))
    recorder = Recorder()
    group = make_group(transport, [recorder])
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    assert transport.calls == [EAST, WEST]
    assert recorder.results() == [(EAST, "failed"), (WEST, "succeeded")]
    assert recorder.attempts[0].status_code == status_code


def test_rejected_request_raises_without_asking_next_workspace(make_group):
    transport = FakeTransport(east=rejects(400), west=answers("west"))
    group = make_group(transport)
    with pytest.raises(MlflowException, match="answered 400"):
        group.predict(endpoint="test", inputs={})
    assert transport.calls == [EAST]


def test_every_workspace_fails(make_group):
    transport = FakeTransport(east=fails(503), west=fails(500))
    group = make_group(transport)
    with pytest.raises(FailoverError, match="Every workspace failed") as e:
        group.predict(endpoint="test", inputs={})
    assert [(a.workspace, a.status_code) for a in e.value.attempts] == [(EAST, 503), (WEST, 500)]


def test_timeout_is_total_for_the_call(make_group):
    transport = FakeTransport(east=answers("east", delay=1.0), west=answers("west", delay=1.0))
    recorder = Recorder()
    group = make_group(transport, [TryNextAfter(seconds=0.2), recorder], timeout=0.3)
    started = time.monotonic()
    with pytest.raises(FailoverError, match="within 0.3 s"):
        group.predict(endpoint="test", inputs={})
    assert time.monotonic() - started < 0.8
    # East had most of the time and counts as failed. West was asked late and is not blamed.
    assert recorder.results() == [(EAST, "failed"), (WEST, "ignored")]


def test_slow_first_workspace_without_strategy_is_waited_for(make_group):
    transport = FakeTransport(east=answers("east", delay=0.2), west=answers("west"))
    group = make_group(transport)
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    assert transport.calls == [EAST]


def test_try_next_after_overlaps_the_calls(make_group):
    transport = FakeTransport(east=answers("east", delay=0.6), west=answers("west"))
    recorder = Recorder()
    group = make_group(transport, [TryNextAfter(seconds=0.05), recorder])
    started = time.monotonic()
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    assert time.monotonic() - started < 0.4
    assert recorder.results() == [(WEST, "succeeded"), (EAST, "overtaken")]


def test_try_next_after_does_not_ask_next_workspace_when_first_is_fast(make_group):
    transport = FakeTransport(east=answers("east"), west=answers("west"))
    group = make_group(transport, [TryNextAfter(seconds=0.3)])
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    assert transport.calls == [EAST]


def test_try_next_after_first_answer_wins_and_later_workspace_is_ignored(make_group):
    transport = FakeTransport(east=answers("east", delay=0.15), west=answers("west", delay=0.6))
    recorder = Recorder()
    group = make_group(transport, [TryNextAfter(seconds=0.05), recorder])
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    assert recorder.results() == [(EAST, "succeeded"), (WEST, "ignored")]


def test_failure_before_the_wait_starts_next_workspace_right_away(make_group):
    transport = FakeTransport(east=fails(503), west=answers("west"))
    group = make_group(transport, [TryNextAfter(seconds=1.5)])
    started = time.monotonic()
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    assert time.monotonic() - started < 0.5


def test_try_next_after_caps_the_share_of_overlapping_calls(make_group):
    transport = FakeTransport(east=answers("east", delay=0.03), west=answers("west", delay=0.2))
    group = make_group(transport, [TryNextAfter(seconds=0.01, max_share=0.1)])
    for _ in range(40):
        assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    # 10% of the 40 calls, and one per second (the loop takes over a second).
    assert 3 <= transport.calls.count(WEST) <= 6


def test_try_next_after_always_allows_one_overlap_per_second():
    now = [0.0]
    overlap = TryNextAfter(seconds=0.5, max_share=0.1, _clock=lambda: now[0])
    overlap.plan("test", [Step(EAST), Step(WEST)])
    assert [overlap._take() for _ in range(2)] == [True, False]
    now[0] = 1.0
    assert [overlap._take() for _ in range(2)] == [True, False]


def test_try_next_after_measures_the_share_over_the_last_seconds():
    now = [0.0]
    overlap = TryNextAfter(seconds=0.5, max_share=0.1, _clock=lambda: now[0])
    for _ in range(50):
        overlap.plan("test", [Step(EAST), Step(WEST)])
    assert [overlap._take() for _ in range(6)] == [True] * 5 + [False]
    # The calls of more than 10 seconds ago no longer count.
    now[0] = 11.0
    assert [overlap._take() for _ in range(2)] == [True, False]


def test_try_next_after_without_cap(make_group):
    transport = FakeTransport(east=answers("east", delay=0.03), west=answers("west", delay=0.2))
    group = make_group(transport, [TryNextAfter(seconds=0.01, max_share=None)])
    for _ in range(15):
        group.predict(endpoint="test", inputs={})
    assert transport.calls.count(WEST) == 15


@pytest.mark.parametrize("status_code", [400, 403, 404])
def test_rejection_from_overlap_does_not_end_a_call_the_first_workspace_answers(
    make_group, status_code
):
    transport = FakeTransport(east=answers("east", delay=0.2), west=rejects(status_code))
    recorder = Recorder()
    group = make_group(transport, [TryNextAfter(seconds=0.02), recorder])
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    assert recorder.results() == [(WEST, "failed"), (EAST, "succeeded")]


def test_rejection_from_overlap_is_raised_when_the_first_workspace_fails(make_group):
    transport = FakeTransport(east=fails(503, delay=0.2), west=rejects(404))
    group = make_group(transport, [TryNextAfter(seconds=0.02)])
    with pytest.raises(MlflowException, match="answered 404"):
        group.predict(endpoint="test", inputs={})


def test_rejection_from_first_workspace_ends_the_call_during_overlap(make_group):
    transport = FakeTransport(east=rejects(400, delay=0.1), west=answers("west", delay=0.6))
    recorder = Recorder()
    group = make_group(transport, [TryNextAfter(seconds=0.02), recorder])
    with pytest.raises(MlflowException, match="answered 400"):
        group.predict(endpoint="test", inputs={})
    assert recorder.results() == [(EAST, "failed"), (WEST, "ignored")]


def test_workspace_that_is_not_ready_is_skipped_and_not_blamed(make_group):
    transport = FakeTransport(east=not_ready, west=answers("west"))
    circuit_breaker = breaker(failures=1)
    group = make_group(transport, [circuit_breaker])
    for _ in range(3):
        assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    assert circuit_breaker.tripped == []


def test_circuit_breaker_moves_tripped_workspace_to_the_back(make_group):
    transport = FakeTransport(east=fails(503), west=answers("west"))
    changes = []
    circuit_breaker = breaker()
    group = make_group(transport, [circuit_breaker], on_change=changes.append)
    assert group.active_workspace == EAST
    for _ in range(3):
        group.predict(endpoint="test", inputs={})
    assert circuit_breaker.tripped == [EAST]

    transport.calls.clear()
    group.predict(endpoint="test", inputs={})
    assert transport.calls == [WEST]
    assert group.active_workspace == WEST
    wait_for(lambda: len(changes) == 1)
    assert [(c.previous, c.current, c.strategy) for c in changes] == [
        (EAST, WEST, "WorkspaceCircuitBreaker")
    ]


def attempt(workspace, result, status_code=None):
    return Attempt(workspace, "test", result, status_code, None, 0.01)


def test_circuit_breaker_trips_on_failures_in_a_row_within_the_window():
    now = [0.0]
    circuit_breaker = breaker(failures=3, seconds=10, _clock=lambda: now[0])
    circuit_breaker.record(attempt(EAST, "failed", 503))
    circuit_breaker.record(attempt(EAST, "slow"))
    assert circuit_breaker.tripped == []
    # An answer in time starts the count again.
    circuit_breaker.record(attempt(EAST, "succeeded", 200))
    circuit_breaker.record(attempt(EAST, "failed", 503))
    circuit_breaker.record(attempt(EAST, "failed", 503))
    assert circuit_breaker.tripped == []
    # Three in a row, but the first one is more than 10 seconds old.
    now[0] = 11
    circuit_breaker.record(attempt(EAST, "failed", 503))
    assert circuit_breaker.tripped == []
    circuit_breaker.record(attempt(EAST, "failed", 503))
    circuit_breaker.record(attempt(EAST, "failed", 503))
    assert circuit_breaker.tripped == [EAST]


def test_circuit_breaker_does_not_trip_on_a_few_failures_among_many_answers():
    circuit_breaker = breaker(failures=5)
    for _ in range(100):
        for _ in range(4):
            circuit_breaker.record(attempt(EAST, "failed", 503))
        circuit_breaker.record(attempt(EAST, "succeeded", 200))
    assert circuit_breaker.tripped == []


def test_circuit_breaker_counts_a_slow_attempt_once():
    circuit_breaker = breaker(failures=2)
    circuit_breaker.record(attempt(EAST, "slow"))
    # The same attempt ends. It was counted already, and its late answer doesn't clear it.
    circuit_breaker.record(Attempt(EAST, "test", "succeeded", 200, None, 0.6, slow=True))
    assert circuit_breaker.tripped == []
    circuit_breaker.record(attempt(EAST, "slow"))
    circuit_breaker.record(Attempt(EAST, "test", "failed", None, None, 5.0, slow=True))
    assert circuit_breaker.tripped == [EAST]


@pytest.mark.parametrize(
    ("result", "status_code"),
    [("failed", 429), ("failed", 400), ("ignored", None), ("overtaken", None)],
)
def test_circuit_breaker_does_not_count(result, status_code):
    circuit_breaker = breaker(failures=1)
    circuit_breaker.record(attempt(EAST, result, status_code))
    assert circuit_breaker.tripped == []
    circuit_breaker.record(attempt(EAST, "failed", 503))
    assert circuit_breaker.tripped == [EAST]


def test_circuit_breaker_counts_a_slow_workspace(make_group):
    transport = FakeTransport(east=answers("east", delay=0.5), west=answers("west"))
    circuit_breaker = breaker(failures=2)
    recorder = Recorder()
    group = make_group(
        transport, [circuit_breaker, TryNextAfter(seconds=0.1, max_share=None), recorder]
    )
    group.predict(endpoint="test", inputs={})
    group.predict(endpoint="test", inputs={})
    assert recorder.slow() == [EAST, EAST]
    assert circuit_breaker.tripped == [EAST]
    assert group.active_workspace == WEST


def test_slow_workspace_trips_even_when_the_cap_holds_the_calls_back(make_group):
    transport = FakeTransport(east=answers("east", delay=0.15), west=answers("west"))
    circuit_breaker = breaker(failures=3)
    overlap = TryNextAfter(seconds=0.02, max_share=0.1, _clock=lambda: 0.0)
    group = make_group(transport, [circuit_breaker, overlap])
    assert overlap._take()  # the cap is used up
    for _ in range(2):
        assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    # The third slow call trips East. It moves on to West itself, and so does the next call.
    for _ in range(2):
        assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    assert circuit_breaker.tripped == [EAST]


def test_attempt_that_was_not_sent_yet_is_not_slow_and_not_overtaken(make_group):
    class SlowToPrepare(FakeTransport):
        def call(self, workspace, endpoint, inputs, timeout, on_send=None):
            if workspace == EAST:
                # Still looking the endpoint up: the request never goes out.
                time.sleep(0.3)
                raise _NotReady("still looking up")
            return super().call(workspace, endpoint, inputs, timeout, on_send)

    transport = SlowToPrepare(east=answers("east"), west=answers("west"))
    circuit_breaker = breaker(failures=1)
    recorder = Recorder()
    group = make_group(transport, [circuit_breaker, TryNextAfter(seconds=0.02), recorder])
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    assert recorder.slow() == []
    assert recorder.results() == [(WEST, "succeeded"), (EAST, "ignored")]
    assert circuit_breaker.tripped == []


def test_every_workspace_tripped_ignores_an_answer_from_before_the_trip():
    now = [100.0]
    circuit_breaker = breaker(failures=1, _clock=lambda: now[0])
    steps = [Step(EAST), Step(WEST)]
    circuit_breaker.plan("test", steps)
    circuit_breaker.record(attempt(EAST, "failed", 503))
    circuit_breaker.record(attempt(WEST, "failed", 503))
    # East answers a request that was sent before it tripped: that says nothing new.
    now[0] = 101.0
    circuit_breaker.record(Attempt(EAST, "test", "succeeded", 200, None, 5.0))
    assert sorted(circuit_breaker.tripped) == [EAST, WEST]
    circuit_breaker.record(Attempt(EAST, "test", "succeeded", 200, None, 0.1))
    assert circuit_breaker.tripped == [WEST]


def test_disabled_workspace_does_not_keep_the_last_workspace_tripped():
    now = [0.0]
    circuit_breaker = breaker(failures=1, _clock=lambda: now[0])
    # West is disabled by a strategy before the breaker, so only East is planned.
    circuit_breaker.plan("test", [Step(EAST)])
    circuit_breaker.record(attempt(EAST, "failed", 503))
    assert circuit_breaker.tripped == [EAST]
    now[0] = 1.0
    circuit_breaker.record(attempt(EAST, "succeeded", 200))
    assert circuit_breaker.tripped == []


def test_hung_workspace_does_not_hold_up_calls_to_the_other(make_group, monkeypatch):
    monkeypatch.setattr(failover, "_MAX_ATTEMPTS_PER_WORKSPACE", 4)
    release = threading.Event()

    def hangs(endpoint, inputs, timeout):
        release.wait(5)
        raise _AttemptError("hung up")

    transport = FakeTransport(east=hangs, west=answers("west"))
    recorder = Recorder()
    group = make_group(transport, [TryNextAfter(seconds=0.02, max_share=None), recorder])
    started = time.monotonic()
    for _ in range(20):
        assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    assert time.monotonic() - started < 2
    # Only 4 attempts are stuck in East. The other calls did not ask it.
    assert transport.calls.count(EAST) == 4
    release.set()


def test_close_lets_running_calls_finish(make_group):
    transport = FakeTransport(east=answers("east", delay=0.2), west=answers("west"))
    group = make_group(transport, [])
    results = []
    caller = threading.Thread(
        target=lambda: results.append(group.predict(endpoint="test", inputs={})), name="caller"
    )
    caller.start()
    time.sleep(0.05)
    group.close()
    caller.join(timeout=2.0)
    assert results == [{"outputs": ["east"]}]
    with pytest.raises(MlflowException, match="closed"):
        group.predict(endpoint="test", inputs={})


def test_circuit_breaker_comes_back_after_reset_time_and_doubles_the_wait():
    now = [0.0]
    circuit_breaker = breaker(failures=1, reset_after_seconds=300, _clock=lambda: now[0])

    circuit_breaker.record(attempt(EAST, "failed", 503))
    now[0] = 299
    assert circuit_breaker.tripped == [EAST]
    now[0] = 300
    assert circuit_breaker.tripped == []
    # The next plan puts East back in its place.
    assert circuit_breaker.plan("test", [Step(EAST), Step(WEST)]) == [Step(EAST), Step(WEST)]
    circuit_breaker.record(attempt(EAST, "failed", 503))
    now[0] = 300 + 599
    assert circuit_breaker.tripped == [EAST]
    now[0] = 300 + 600
    assert circuit_breaker.tripped == []


def test_circuit_breaker_forgets_old_trips_after_staying_up():
    now = [0.0]
    circuit_breaker = breaker(failures=1, reset_after_seconds=300, _clock=lambda: now[0])
    steps = [Step(EAST), Step(WEST)]
    circuit_breaker.record(attempt(EAST, "failed", 503))
    now[0] = 300
    circuit_breaker.plan("test", steps)  # East is back
    now[0] = 310
    circuit_breaker.record(attempt(EAST, "failed", 503))  # trips again soon: 600 s
    now[0] = 910
    circuit_breaker.plan("test", steps)  # East is back
    assert circuit_breaker.tripped == []

    # East stays up for longer than it was away. The next trip starts at 300 s again.
    now[0] = 910 + 600
    circuit_breaker.record(attempt(EAST, "failed", 503))
    now[0] += 299
    assert circuit_breaker.tripped == [EAST]
    now[0] += 1
    assert circuit_breaker.tripped == []


def test_circuit_breaker_waits_a_random_part_of_the_reset_time():
    now = [0.0]
    circuit_breaker = breaker(
        failures=1, reset_after_seconds=300, _clock=lambda: now[0], _random=lambda: 0.0
    )
    circuit_breaker.record(attempt(EAST, "failed", 503))
    now[0] = 149
    assert circuit_breaker.tripped == [EAST]
    now[0] = 150
    assert circuit_breaker.tripped == []


def test_circuit_breaker_many_trips_do_not_overflow():
    now = [0.0]
    circuit_breaker = breaker(failures=1, reset_after_seconds=0.5, _clock=lambda: now[0])
    for _ in range(1100):
        circuit_breaker.record(attempt(EAST, "failed", 503))
        now[0] += 4000
        circuit_breaker.plan("test", [Step(EAST), Step(WEST)])
    assert circuit_breaker.tripped == []


def test_circuit_breaker_success_does_not_clear_a_trip(make_group):
    east = {"behavior": fails(503)}
    west = {"behavior": answers("west")}
    transport = FakeTransport(
        east=lambda *args: east["behavior"](*args), west=lambda *args: west["behavior"](*args)
    )
    circuit_breaker = breaker(failures=2)
    group = make_group(transport, [circuit_breaker])
    group.predict(endpoint="test", inputs={})
    group.predict(endpoint="test", inputs={})
    assert circuit_breaker.tripped == [EAST]

    # West fails once and East answers as the last resort. West is not tripped, so East stays
    # tripped: one answer is not enough to move back.
    east["behavior"] = answers("east")
    west["behavior"] = fails(503)
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    assert circuit_breaker.tripped == [EAST]
    assert group.active_workspace == WEST


def test_circuit_breaker_success_clears_a_trip_when_every_workspace_is_tripped(make_group):
    east = {"behavior": fails(503)}
    west = {"behavior": answers("west")}
    transport = FakeTransport(
        east=lambda *args: east["behavior"](*args), west=lambda *args: west["behavior"](*args)
    )
    circuit_breaker = breaker(failures=1)
    group = make_group(transport, [circuit_breaker])
    group.predict(endpoint="test", inputs={})
    assert circuit_breaker.tripped == [EAST]

    east["behavior"] = answers("east")
    west["behavior"] = fails(503)
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    assert circuit_breaker.tripped == [WEST]
    assert group.active_workspace == EAST


def test_circuit_breaker_manual_fail_back(make_group):
    transport = FakeTransport(east=fails(503), west=answers("west"))
    changes = []
    circuit_breaker = breaker(failures=1)
    group = make_group(transport, [circuit_breaker], on_change=changes.append)
    group.predict(endpoint="test", inputs={})
    assert group.active_workspace == WEST

    group.reset()
    assert group.active_workspace == EAST
    wait_for(lambda: len(changes) == 2)
    assert [(c.previous, c.current, c.strategy) for c in changes] == [
        (EAST, WEST, "WorkspaceCircuitBreaker"),
        (WEST, EAST, "WorkspaceCircuitBreaker"),
    ]


def test_every_workspace_tripped_puts_the_most_recent_success_first(make_group):
    east = {"behavior": answers("east")}
    west = {"behavior": answers("west")}
    transport = FakeTransport(
        east=lambda *args: east["behavior"](*args), west=lambda *args: west["behavior"](*args)
    )
    circuit_breaker = breaker(failures=1)
    group = make_group(transport, [circuit_breaker])
    group.predict(endpoint="test", inputs={})  # East answers
    east["behavior"] = fails(503)
    group.predict(endpoint="test", inputs={})  # East trips, West answers
    west["behavior"] = fails(503)
    with pytest.raises(FailoverError, match="Every workspace failed"):
        group.predict(endpoint="test", inputs={})
    assert sorted(circuit_breaker.tripped) == [EAST, WEST]

    # West answered last, so it is asked first.
    transport.calls.clear()
    with pytest.raises(FailoverError, match="Every workspace failed"):
        group.predict(endpoint="test", inputs={})
    assert transport.calls == [WEST, EAST]


def test_tripped_workspace_is_asked_when_the_others_are_slow(make_group):
    east = {"behavior": fails(503)}
    west = {"behavior": answers("west")}
    transport = FakeTransport(
        east=lambda *args: east["behavior"](*args), west=lambda *args: west["behavior"](*args)
    )
    circuit_breaker = breaker(failures=2)
    group = make_group(transport, [circuit_breaker, TryNextAfter(seconds=0.02)], timeout=5.0)
    group.predict(endpoint="test", inputs={})
    group.predict(endpoint="test", inputs={})
    assert circuit_breaker.tripped == [EAST]

    # East is healthy again but still tripped, and West hangs. The call does not wait for
    # West: East is asked after the wait, and its answer does not bring it back.
    east["behavior"] = answers("east")
    west["behavior"] = answers("west", delay=3.0)
    started = time.monotonic()
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    assert time.monotonic() - started < 1
    assert circuit_breaker.tripped == [EAST]


def test_external_control_disables_a_workspace(make_group):
    control = {"value": Control()}
    transport = FakeTransport(east=answers("east"), west=answers("west"))
    changes = []
    external = ExternalControl(read=lambda: control["value"], refresh_seconds=3600)
    group = make_group(transport, [external], on_change=changes.append)
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}

    control["value"] = Control(
        disabled=frozenset({"HTTPS://East.cloud.databricks.com/", "https://x"})
    )
    external.refresh()
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    wait_for(lambda: len(changes) == 1)
    assert [(c.previous, c.current, c.strategy) for c in changes] == [
        (EAST, WEST, "ExternalControl")
    ]

    control["value"] = Control()
    external.refresh()
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}


def test_disabled_workspace_is_never_called(make_group):
    control = {"value": Control(disabled=frozenset({EAST}))}
    transport = FakeTransport(east=answers("east"), west=fails(503))
    external = ExternalControl(read=lambda: control["value"], refresh_seconds=3600)
    group = make_group(transport, [external, breaker(failures=1), TryNextAfter(seconds=0.01)])
    for _ in range(3):
        with pytest.raises(FailoverError, match="Every workspace failed"):
            group.predict(endpoint="test", inputs={})
    assert EAST not in transport.calls

    control["value"] = Control(disabled=frozenset({EAST, WEST}))
    external.refresh()
    with pytest.raises(FailoverError, match="every workspace of the group is disabled"):
        group.predict(endpoint="test", inputs={})
    assert group.active_workspace is None


def test_external_control_fail_back_when_the_marker_changes(make_group):
    control = {"value": Control(fail_back_id="incident-1")}
    transport = FakeTransport(east=fails(503), west=answers("west"))
    external = ExternalControl(read=lambda: control["value"], refresh_seconds=3600)
    changes = []
    group = make_group(transport, [external, breaker(failures=1)], on_change=changes.append)
    group.predict(endpoint="test", inputs={})
    assert group.active_workspace == WEST

    # The same marker again is not a fail back.
    external.refresh()
    assert group.active_workspace == WEST

    control["value"] = Control(fail_back_id="incident-2")
    external.refresh()
    assert group.active_workspace == EAST
    wait_for(lambda: len(changes) == 2)
    assert [(c.current, c.strategy) for c in changes] == [
        (WEST, "WorkspaceCircuitBreaker"),
        (EAST, "ExternalControl"),
    ]

    # A marker that was seen before is not a new fail back, for example when a read returns
    # an older value for a while.
    group.predict(endpoint="test", inputs={})
    assert group.active_workspace == WEST
    control["value"] = Control(fail_back_id="incident-1")
    external.refresh()
    control["value"] = Control(fail_back_id="incident-2")
    external.refresh()
    assert group.active_workspace == WEST


def test_external_control_read_that_hangs_does_not_stop_later_reads(make_group):
    control = {"value": Control()}
    release = threading.Event()

    def read():
        value = control["value"]
        if value == "hang":
            release.wait(5)
            return Control()
        return value

    transport = FakeTransport(east=answers("east"), west=answers("west"))
    external = ExternalControl(read=read, refresh_seconds=3600, read_timeout_seconds=0.05)
    group = make_group(transport, [external])
    control["value"] = "hang"
    with pytest.raises(TimeoutError, match="took more than"):
        external.refresh()
    control["value"] = Control(disabled=frozenset({EAST}))
    external.refresh()
    assert group.active_workspace == WEST
    release.set()


def test_external_control_disabled_name_without_scheme(make_group):
    transport = FakeTransport(east=answers("east"), west=answers("west"))
    external = ExternalControl(
        read=lambda: Control(disabled=frozenset({"east.cloud.databricks.com/"}))
    )
    group = make_group(transport, [external])
    assert group.active_workspace == WEST


def test_on_change_names_the_control_when_it_disables_the_first_workspace(make_group):
    control = {"value": Control()}
    transport = FakeTransport(east=answers("east"), west=fails(503))
    external = ExternalControl(read=lambda: control["value"], refresh_seconds=3600)
    changes = []
    circuit_breaker = breaker(failures=1)
    group = make_group(transport, [external, circuit_breaker], on_change=changes.append)
    # East trips and West is first. Then the operator disables West.
    circuit_breaker.record(attempt(EAST, "failed", 503))
    assert group.active_workspace == WEST
    control["value"] = Control(disabled=frozenset({WEST}))
    external.refresh()
    assert group.active_workspace == EAST
    wait_for(lambda: len(changes) == 2)
    assert [(c.current, c.strategy) for c in changes] == [
        (WEST, "WorkspaceCircuitBreaker"),
        (EAST, "ExternalControl"),
    ]


def test_strategies_can_be_used_again_after_creating_the_group_failed():
    def read():
        if not ready:
            raise ConnectionError("the store is down")
        return Control()

    ready = []
    transport = FakeTransport(east=answers("east"), west=answers("west"))
    strategies = [ExternalControl(read=read), breaker()]
    with pytest.raises(ConnectionError, match="the store is down"):
        WorkspaceFailoverGroup([EAST, WEST], strategies=strategies, _transport=transport)
    ready.append(True)
    group = WorkspaceFailoverGroup([EAST, WEST], strategies=strategies, _transport=transport)
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    group.close()


def test_reset_keeps_the_overlap_window():
    overlap = TryNextAfter(seconds=0.5, _clock=lambda: 0.0)
    assert overlap._take()
    overlap.reset()
    assert not overlap._take()


@pytest.mark.parametrize("value", [None, {"disabled": []}, Control(disabled="https://east")])
def test_external_control_keeps_last_value_when_read_returns_garbage(make_group, value):
    control = {"value": Control(disabled=frozenset({EAST}))}
    transport = FakeTransport(east=answers("east"), west=answers("west"))
    external = ExternalControl(read=lambda: control["value"], refresh_seconds=0.05)
    group = make_group(transport, [external])
    control["value"] = value
    time.sleep(0.2)
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}


def test_external_control_keeps_last_value_when_read_hangs(make_group):
    hang = threading.Event()
    control = {"value": Control(disabled=frozenset({EAST}))}

    def read():
        if hang.is_set():
            time.sleep(1.0)
        return control["value"]

    transport = FakeTransport(east=answers("east"), west=answers("west"))
    external = ExternalControl(read=read, refresh_seconds=0.05, read_timeout_seconds=0.1)
    group = make_group(transport, [external])
    hang.set()
    control["value"] = Control()
    with pytest.raises(TimeoutError, match="took more than 0.1 s"):
        external.refresh()
    assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}


def test_external_control_first_read_must_succeed_in_time():
    transport = FakeTransport(east=answers("east"), west=answers("west"))

    def fails_to_read():
        raise RuntimeError("store is down")

    with pytest.raises(RuntimeError, match="store is down"):
        WorkspaceFailoverGroup(
            [EAST, WEST], 1.0, [ExternalControl(read=fails_to_read)], _transport=transport
        )

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="took more than 0.1 s"):
        WorkspaceFailoverGroup(
            [EAST, WEST],
            1.0,
            [ExternalControl(read=lambda: time.sleep(1.0), read_timeout_seconds=0.1)],
            _transport=transport,
        )
    assert time.monotonic() - started < 0.6


def test_slow_on_change_does_not_delay_the_call(make_group):
    transport = FakeTransport(east=fails(503), west=answers("west"))
    seen = []

    def on_change(change):
        time.sleep(0.5)
        seen.append(change)

    group = make_group(transport, [breaker(failures=1)], timeout=1.0, on_change=on_change)
    group.predict(endpoint="test", inputs={})
    started = time.monotonic()
    group.predict(endpoint="test", inputs={})
    assert time.monotonic() - started < 0.3
    wait_for(lambda: len(seen) == 1)


def test_all_strategies_together(make_group):
    transport = FakeTransport(east=fails(503), west=answers("west"))
    external = ExternalControl(read=Control, refresh_seconds=3600)
    group = make_group(transport, [external, breaker(failures=2), TryNextAfter(seconds=0.05)])
    for _ in range(4):
        assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    assert transport.calls == [EAST, WEST, EAST, WEST, WEST, WEST]


def test_group_validation():
    transport = FakeTransport(east=answers("east"), west=answers("west"))
    with pytest.raises(MlflowException, match="at least one workspace"):
        WorkspaceFailoverGroup([], timeout=1.0, _transport=transport)
    for timeout in (0, float("inf"), float("nan")):
        with pytest.raises(MlflowException, match="`timeout` must be positive"):
            WorkspaceFailoverGroup([EAST], timeout=timeout, _transport=transport)
    transport.workspaces = [EAST, EAST]
    with pytest.raises(MlflowException, match="more than once"):
        WorkspaceFailoverGroup([EAST, EAST], timeout=1.0, _transport=transport)


def test_predict_after_close():
    transport = FakeTransport(east=answers("east"), west=answers("west"))
    group = WorkspaceFailoverGroup([EAST, WEST], timeout=1.0, _transport=transport)
    group.close()
    with pytest.raises(MlflowException, match="is closed"):
        group.predict(endpoint="test", inputs={})


def test_strategy_cannot_be_shared_by_two_groups(make_group):
    transport = FakeTransport(east=answers("east"), west=answers("west"))
    shared = breaker()
    make_group(transport, [shared])
    with pytest.raises(MlflowException, match="can't be shared"):
        make_group(transport, [shared])


class FakeSdkClient:
    def __init__(self, host, lookup=None, route_optimized=False):
        self.config = mock.Mock(host=host)
        self.config.authenticate.return_value = {"Authorization": "Bearer workspace-token"}
        self.lookups = 0
        self._lookup = lookup
        self._route_optimized = route_optimized
        self.serving_endpoints = mock.Mock()
        self.serving_endpoints.get.side_effect = self._get

    def _get(self, name):
        self.lookups += 1
        if self._lookup is not None:
            self._lookup()
        details = mock.Mock()
        if self._route_optimized:
            details.data_plane_info.query_info.endpoint_url = f"https://{name}.serving/invocations"
            details.data_plane_info.query_info.authorization_details = "details"
        else:
            details.data_plane_info = None
        return details


def response(status_code, body):
    resp = mock.Mock(status_code=status_code, text=str(body))
    if isinstance(body, Exception):
        resp.json.side_effect = body
    else:
        resp.json.return_value = body
    return resp


def test_transport_creating_the_group_does_not_need_a_working_workspace():
    east = FakeSdkClient(EAST)
    east.config.authenticate.side_effect = ConnectionError("east is down")
    west = FakeSdkClient(WEST)
    transport = _DatabricksTransport([east, west])
    with mock.patch.object(
        transport._sessions[WEST], "post", return_value=response(200, {"outputs": ["west"]})
    ):
        group = WorkspaceFailoverGroup([east, west], timeout=1.0, _transport=transport)
        assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    group.close()


def test_transport_looks_an_endpoint_up_once_and_a_slow_lookup_does_not_block_other_workspaces():
    east = FakeSdkClient(EAST)
    west = FakeSdkClient(WEST, lookup=lambda: time.sleep(0.5))
    transport = _DatabricksTransport([east, west])
    recorder = Recorder()
    group = WorkspaceFailoverGroup(
        [east, west], timeout=0.3, strategies=[recorder], _transport=transport
    )
    with mock.patch.object(
        transport._sessions[EAST], "post", return_value=response(200, {"outputs": ["east"]})
    ):
        threads = [
            threading.Thread(target=group.predict, args=("test", {}), name=f"caller-{i}")
            for i in range(40)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert recorder.results() == [(EAST, "succeeded")] * 40
    wait_for(lambda: (WEST, "test") in transport._targets)
    assert (east.lookups, west.lookups) == (1, 1)
    group.close()


def test_transport_failures_that_move_the_call_on():
    east = FakeSdkClient(EAST)
    west = FakeSdkClient(WEST)
    transport = _DatabricksTransport([east, west])
    group = WorkspaceFailoverGroup([east, west], timeout=1.0, _transport=transport)
    west_post = mock.patch.object(
        transport._sessions[WEST], "post", return_value=response(200, {"outputs": ["west"]})
    )
    with west_post:
        for east_answer in (
            response(200, ValueError("not JSON")),
            response(501, "not implemented"),
            response(429, "busy"),
        ):
            with mock.patch.object(transport._sessions[EAST], "post", return_value=east_answer):
                assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}

        east.config.authenticate.side_effect = ValueError("token endpoint answered 503")
        assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
    group.close()


def test_transport_missing_endpoint_is_a_rejection():
    from databricks.sdk.errors import NotFound

    east = FakeSdkClient(EAST)
    east.serving_endpoints.get.side_effect = NotFound("no such endpoint")
    west = FakeSdkClient(WEST)
    transport = _DatabricksTransport([east, west])
    group = WorkspaceFailoverGroup([east, west], timeout=1.0, _transport=transport)
    with pytest.raises(MlflowException, match="does not exist in workspace"):
        group.predict(endpoint="test", inputs={})
    group.close()


def test_transport_route_optimized_token_is_fetched_once_with_a_time_limit():
    east = FakeSdkClient(EAST, route_optimized=True)
    east.config.oauth_token.return_value = mock.Mock(access_token="workspace-token")
    transport = _DatabricksTransport([east])
    group = WorkspaceFailoverGroup([east], timeout=1.0, _transport=transport)
    token_response = response(200, {"access_token": "endpoint-token", "expires_in": 3600})
    with (
        mock.patch("requests.post", return_value=token_response) as token_post,
        mock.patch.object(
            transport._sessions[EAST], "post", return_value=response(200, {"outputs": ["east"]})
        ) as post,
    ):
        for _ in range(3):
            assert group.predict(endpoint="test", inputs={}) == {"outputs": ["east"]}
    token_post.assert_called_once()
    assert token_post.call_args.args == (f"{EAST}/oidc/v1/token",)
    assert token_post.call_args.kwargs["data"]["assertion"] == "workspace-token"
    assert token_post.call_args.kwargs["data"]["authorization_details"] == "details"
    assert token_post.call_args.kwargs["timeout"] == 15
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer endpoint-token"}
    group.close()


def test_transport_token_request_that_hangs_does_not_hold_the_call():
    east = FakeSdkClient(EAST, route_optimized=True)
    east.config.oauth_token.return_value = mock.Mock(access_token="workspace-token")
    west = FakeSdkClient(WEST)
    transport = _DatabricksTransport([east, west])
    group = WorkspaceFailoverGroup([east, west], timeout=5.0, _transport=transport)
    release = threading.Event()

    def hangs(*args, **kwargs):
        release.wait(5)
        raise requests.ConnectionError("hung up")

    with (
        mock.patch("requests.post", side_effect=hangs),
        mock.patch.object(
            transport._sessions[WEST], "post", return_value=response(200, {"outputs": ["west"]})
        ),
        mock.patch.object(failover, "_LOOKUP_TIMEOUT_SECONDS", 0.2),
    ):
        started = time.monotonic()
        assert group.predict(endpoint="test", inputs={}) == {"outputs": ["west"]}
        assert time.monotonic() - started < 2
    release.set()
    group.close()


def test_timeout_defaults_to_the_predict_timeout(monkeypatch):
    transport = FakeTransport(east=answers("east"), west=answers("west"))
    group = WorkspaceFailoverGroup([EAST, WEST], _transport=transport)
    assert group.timeout == 120
    group.close()
    monkeypatch.setenv("MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT", "7")
    group = WorkspaceFailoverGroup([EAST, WEST], _transport=transport)
    assert group.timeout == 7
    group.close()


def test_call_held_back_by_the_cap_moves_on_once_the_breaker_trips(make_group):
    transport = FakeTransport(east=answers("east", delay=5.0), west=answers("west"))
    circuit_breaker = breaker(failures=2)
    overlap = TryNextAfter(seconds=0.05, max_share=0.1, _clock=lambda: 0.0)
    group = make_group(transport, [circuit_breaker, overlap], timeout=10.0)
    assert overlap._take()  # the cap is used up
    results = []
    caller = threading.Thread(
        target=lambda: results.append(group.predict(endpoint="test", inputs={})), name="caller"
    )
    caller.start()
    time.sleep(0.2)
    assert results == []  # held back: waiting for East
    # Another call fails in East too, and East trips. The waiting call then asks West without
    # needing the cap.
    circuit_breaker.record(attempt(EAST, "failed", 503))
    caller.join(timeout=2.0)
    assert results == [{"outputs": ["west"]}]
