import contextvars
import gc
import random
import time
from threading import Thread

import pytest

import mlflow
from mlflow.pyfunc.context import (
    Context,
    get_prediction_context,
    set_prediction_context,
)


def test_prediction_context_thread_safe():
    def set_context(context):
        with set_prediction_context(context):
            time.sleep(0.2 * random.random())
            assert get_prediction_context() == context
            context.update(is_evaluate=not context.is_evaluate)
            assert get_prediction_context() == context

    threads = []
    for i in range(10):
        context = Context(request_id=f"request_{i}", is_evaluate=random.choice([True, False]))
        thread = Thread(name=f"test-pyfunc-context-{i}", target=set_context, args=(context,))
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    assert get_prediction_context() is None


def test_set_prediction_context_raise_on_invalid_context():
    with pytest.raises(TypeError, match="Expected context to be an instance of Context"):
        with set_prediction_context("invalid"):
            pass


def test_prediction_context_pyfunc_predict():
    class MyModel(mlflow.pyfunc.PythonModel):
        def predict(self, model_inputs):
            context = get_prediction_context()
            return context.request_id

        def predict_stream(self, model_inputs):
            for _ in range(3):
                context = get_prediction_context()
                yield context.request_id

    with mlflow.start_run():
        model_info = mlflow.pyfunc.log_model(name="model", python_model=MyModel())
    pyfunc_model = mlflow.pyfunc.load_model(model_info.model_uri)

    with set_prediction_context(Context(request_id="request_1")):
        assert pyfunc_model.predict(None) == "request_1"

    with set_prediction_context(Context(request_id="request_2")):
        generator = pyfunc_model.predict_stream(None)

    # When a prediction context is set for predict_stream call, it should also
    # be effective during the iteration of the generator.
    for output in generator:
        assert output == "request_2"


def _make_streaming_model(predict_stream, model_id="test-model"):
    class StreamingModel:
        def predict(self, data):
            return data

        def predict_stream(self, data):
            return predict_stream(data)

    return mlflow.pyfunc.PyFuncModel(
        mlflow.models.Model(),
        StreamingModel(),
        predict_stream_fn="predict_stream",
        model_id=model_id,
    )


@pytest.mark.parametrize("close_order", [(0, 1), (1, 0)])
def test_interleaved_prediction_streams_restore_caller_context(close_order):
    events = []

    def predict_stream(data):
        events.append(("create", get_prediction_context().request_id))

        def generate():
            try:
                for _ in range(3):
                    context = get_prediction_context()
                    yield {"request_id": context.request_id, "model_id": context.model_id}
            finally:
                events.append(("close", get_prediction_context().request_id))

        return generate()

    streams = []
    for index in range(2):
        model = _make_streaming_model(predict_stream, model_id=f"model-{index}")
        with set_prediction_context(Context(request_id=f"request-{index}")):
            streams.append(model.predict_stream("input"))
    assert events == []
    caller = Context(request_id="caller")
    with set_prediction_context(caller):
        for _ in range(2):
            for index, stream in enumerate(streams):
                assert next(stream) == {
                    "request_id": f"request-{index}",
                    "model_id": f"model-{index}",
                }
                assert get_prediction_context() is caller
        for index in close_order:
            streams[index].close()
            assert get_prediction_context() is caller
    assert get_prediction_context() is None
    assert events == [("create", "request-0"), ("create", "request-1")] + [
        ("close", f"request-{index}") for index in close_order
    ]


def test_prediction_stream_send_throw_and_close_use_captured_context():
    closed = []

    def predict_stream(data):
        try:
            value = yield get_prediction_context().request_id
            yield f"{value}:{get_prediction_context().request_id}"
            try:
                yield get_prediction_context().request_id
            except ValueError:
                yield f"handled:{get_prediction_context().request_id}"
        finally:
            closed.append(get_prediction_context().request_id)

    model = _make_streaming_model(predict_stream)
    with set_prediction_context(Context(request_id="captured")):
        stream = model.predict_stream("input")
    caller = Context(request_id="caller")
    with set_prediction_context(caller):
        assert next(stream) == "captured"
        assert get_prediction_context() is caller
        assert stream.send("sent") == "sent:captured"
        assert get_prediction_context() is caller
        assert stream.send(None) == "captured"
        assert get_prediction_context() is caller
        assert stream.throw(ValueError("handled")) == "handled:captured"
        assert get_prediction_context() is caller
        stream.close()
        assert get_prediction_context() is caller
    assert closed == ["captured"]


@pytest.mark.parametrize("fail", [False, True])
def test_prediction_stream_completion_restores_context(fail):
    closed = []

    def predict_stream(data):
        try:
            yield get_prediction_context().request_id
            if fail:
                raise RuntimeError("stream failed")
        finally:
            closed.append(get_prediction_context().request_id)

    with set_prediction_context(Context(request_id="captured")):
        stream = _make_streaming_model(predict_stream).predict_stream("input")
    assert next(stream) == "captured"
    assert get_prediction_context() is None
    if fail:
        with pytest.raises(RuntimeError, match="stream failed"):
            next(stream)
    else:
        with pytest.raises(StopIteration, match="^$"):
            next(stream)
    assert get_prediction_context() is None
    assert closed == ["captured"]


@pytest.mark.parametrize("operation", ["throw", "send", "close"])
def test_prediction_stream_with_plain_iterator(operation):
    model = _make_streaming_model(lambda data: iter(["chunk"]))
    stream = model.predict_stream("input")
    assert next(stream) == "chunk"
    assert get_prediction_context() is None
    if operation == "throw":
        error = ValueError("caller error")
        with pytest.raises(ValueError, match="caller error") as raised:
            stream.throw(error)
        assert raised.value is error
    elif operation == "send":
        with pytest.raises(AttributeError, match="send"):
            stream.send("value")
    else:
        stream.close()
    assert get_prediction_context() is None


def test_prediction_stream_can_close_in_another_execution_context():
    first = contextvars.copy_context()
    second = contextvars.copy_context()
    closed = []

    def predict_stream(data):
        try:
            yield get_prediction_context().request_id
        finally:
            closed.append(get_prediction_context().request_id)

    with set_prediction_context(Context(request_id="captured")):
        stream = _make_streaming_model(predict_stream).predict_stream("input")
    assert first.run(next, stream) == "captured"
    assert first.run(get_prediction_context) is None
    second.run(stream.close)
    assert second.run(get_prediction_context) is None
    assert closed == ["captured"]


@pytest.mark.parametrize("operation", ["exhaust", "close", "throw"])
def test_prediction_stream_preserves_nested_context(operation):
    observed = []

    def predict_stream(data):
        try:
            with set_prediction_context(Context(request_id="nested")):
                try:
                    yield get_prediction_context().request_id
                    yield get_prediction_context().request_id
                finally:
                    observed.append(get_prediction_context().request_id)
            yield get_prediction_context().request_id
        finally:
            observed.append(get_prediction_context().request_id)

    with set_prediction_context(Context(request_id="captured")):
        stream = _make_streaming_model(predict_stream).predict_stream("input")
    first = contextvars.copy_context()
    second = contextvars.copy_context()
    assert first.run(next, stream) == "nested"
    assert first.run(get_prediction_context) is None
    if operation == "exhaust":
        assert second.run(next, stream) == "nested"
        assert first.run(next, stream) == "captured"
        assert list(stream) == []
    elif operation == "close":
        second.run(stream.close)
    else:
        with pytest.raises(ValueError, match="injected"):
            second.run(stream.throw, ValueError("injected"))
    assert first.run(get_prediction_context) is None
    assert second.run(get_prediction_context) is None
    assert observed == ["nested", "captured"]


def test_prediction_stream_nested_pyfunc_call():
    def inner_stream(data):
        yield get_prediction_context().request_id

    inner_model = _make_streaming_model(inner_stream)

    def outer_stream(data):
        yield get_prediction_context().request_id
        with set_prediction_context(Context(request_id="inner")):
            yield from inner_model.predict_stream(data)
        yield get_prediction_context().request_id

    with set_prediction_context(Context(request_id="outer")):
        stream = _make_streaming_model(outer_stream).predict_stream("input")
    for expected in ["outer", "inner", "outer"]:
        assert next(stream) == expected
        assert get_prediction_context() is None
    assert list(stream) == []


def test_prediction_stream_garbage_collection_in_another_context():
    closed = []

    def predict_stream(data):
        try:
            yield get_prediction_context().request_id
        finally:
            closed.append(get_prediction_context().request_id)

    with set_prediction_context(Context(request_id="captured")):
        streams = [_make_streaming_model(predict_stream).predict_stream("input")]
    first = contextvars.copy_context()
    second = contextvars.copy_context()
    assert first.run(next, streams[0]) == "captured"
    second.run(streams.clear)
    gc.collect()
    assert closed == ["captured"]
    assert first.run(get_prediction_context) is None
    assert second.run(get_prediction_context) is None


@pytest.mark.parametrize("start", [True, False])
def test_prediction_stream_initialization_is_lazy_and_restores_context(start):
    observed = []

    def predict_stream(data):
        observed.append(get_prediction_context().request_id)
        raise RuntimeError("initialization failed")

    with set_prediction_context(Context(request_id="captured")):
        stream = _make_streaming_model(predict_stream).predict_stream("input")
    assert observed == []
    if start:
        with pytest.raises(RuntimeError, match="initialization failed"):
            next(stream)
        assert observed == ["captured"]
    else:
        stream.close()
        assert observed == []
    assert get_prediction_context() is None


@pytest.mark.parametrize("initial", [None, "initial"])
def test_prediction_stream_observes_caller_ambient_changes(initial):
    ambient = contextvars.ContextVar("ambient", default="default")
    initial_token = ambient.set(initial) if initial is not None else None

    def predict_stream(data):
        with set_prediction_context(Context(request_id="nested")):
            for _ in range(3):
                yield {"request_id": get_prediction_context().request_id, "ambient": ambient.get()}

    stream = _make_streaming_model(predict_stream).predict_stream("input")
    try:
        assert next(stream) == {"request_id": "nested", "ambient": initial or "default"}
        token = ambient.set("changed")
        try:
            assert next(stream) == {"request_id": "nested", "ambient": "changed"}
        finally:
            ambient.reset(token)
        assert next(stream) == {"request_id": "nested", "ambient": initial or "default"}
        assert get_prediction_context() is None
    finally:
        stream.close()
        if initial_token is not None:
            ambient.reset(initial_token)


def test_prediction_stream_preserves_stream_owned_ambient_context():
    ambient = contextvars.ContextVar("stream-owned", default="default")
    unrelated = contextvars.ContextVar("caller-owned", default="default")

    def predict_stream(data):
        token = ambient.set("stream")
        try:
            yield ambient.get()
            yield ambient.get()
        finally:
            ambient.reset(token)
        yield ambient.get()

    stream = _make_streaming_model(predict_stream).predict_stream("input")
    assert next(stream) == "stream"
    assert ambient.get() == "stream"
    token = unrelated.set("changed")
    try:
        assert next(stream) == "stream"
        assert next(stream) == "default"
        assert ambient.get() == "default"
        assert unrelated.get() == "changed"
    finally:
        unrelated.reset(token)
        stream.close()


def test_prediction_stream_preserves_ambient_token_reset_semantics():
    ambient = contextvars.ContextVar("ambient-token", default="initial")

    def predict_stream(data):
        token = ambient.set("stream")
        try:
            yield ambient.get()
            yield ambient.get()
        finally:
            ambient.reset(token)
        yield ambient.get()

    stream = _make_streaming_model(predict_stream).predict_stream("input")
    assert next(stream) == "stream"
    token = ambient.set("changed")
    try:
        assert next(stream) == "changed"
        # Resetting the model's token restores its original value, not the caller's latest value.
        assert next(stream) == "initial"
        assert ambient.get() == "initial"
    finally:
        ambient.reset(token)
        stream.close()


def test_prediction_stream_preserves_model_contextvar_writes():
    ambient = contextvars.ContextVar("model-write", default="initial")

    def predict_stream(data):
        token = ambient.set("updated")
        try:
            yield "chunk"
        finally:
            ambient.reset(token)

    stream = _make_streaming_model(predict_stream).predict_stream("input")
    assert next(stream) == "chunk"
    assert ambient.get() == "updated"
    assert get_prediction_context() is None
    stream.close()
    assert ambient.get() == "initial"


def test_prediction_stream_can_reset_caller_contextvar_token():
    ambient = contextvars.ContextVar("caller-token", default="initial")
    token = ambient.set("caller")

    def predict_stream(data):
        ambient.reset(token)
        yield ambient.get()

    stream = _make_streaming_model(predict_stream).predict_stream("input")
    assert next(stream) == "initial"
    assert ambient.get() == "initial"
    assert get_prediction_context() is None
    stream.close()


def test_prediction_stream_preserves_last_active_trace_id():
    def predict_stream(data):
        with mlflow.start_span(name="stream-context-trace") as span:
            trace_id = span.trace_id
        yield trace_id

    stream = _make_streaming_model(predict_stream).predict_stream("input")
    trace_id = next(stream)
    assert mlflow.get_last_active_trace_id() == trace_id
    assert get_prediction_context() is None
    stream.close()


@pytest.mark.parametrize("copy_during_prediction", [False, True])
def test_prediction_context_cross_context_close_preserves_caller(copy_during_prediction):
    def generate():
        with set_prediction_context(Context(request_id="nested")):
            yield get_prediction_context().request_id

    with set_prediction_context(Context(request_id="origin")):
        first = contextvars.copy_context()
    stream = generate()
    assert first.run(next, stream) == "nested"
    caller = Context(request_id="caller")
    with set_prediction_context(caller):
        if copy_during_prediction:
            contexts = []

            def predict_stream(data):
                contexts.append(contextvars.copy_context())
                yield "chunk"

            prediction = _make_streaming_model(predict_stream).predict_stream("input")
            assert next(prediction) == "chunk"
            prediction.close()
            second = contexts[0]
        else:
            second = contextvars.copy_context()
        with pytest.raises(ValueError, match="was created in a different Context"):
            second.run(stream.close)
        assert second.run(get_prediction_context) is caller
        assert get_prediction_context() is caller


@pytest.mark.parametrize("owned_by_another_adapter", [False, True])
@pytest.mark.parametrize("copy_execution_context", [False, True])
def test_prediction_context_unrelated_generator_close_preserves_caller(
    owned_by_another_adapter, copy_execution_context
):
    def generate():
        with set_prediction_context(Context(request_id="nested")):
            yield get_prediction_context().request_id

    with set_prediction_context(Context(request_id="origin")):
        first = contextvars.copy_context()
    stream = generate()
    if owned_by_another_adapter:

        def source_predict_stream(data):
            yield next(stream)

        with set_prediction_context(Context(request_id="origin")):
            source = _make_streaming_model(source_predict_stream).predict_stream("input")
        assert first.run(next, source) == "nested"
    else:
        assert first.run(next, stream) == "nested"

    def predict_stream(data):
        caller = get_prediction_context()
        second = contextvars.copy_context() if copy_execution_context else None

        def close_stream():
            if second is None:
                stream.close()
            else:
                second.run(stream.close)

        with pytest.raises(ValueError, match="was created in a different Context"):
            close_stream()
        if second is not None:
            assert second.run(get_prediction_context) is caller
        assert get_prediction_context() is caller
        yield caller.request_id

    caller = Context(request_id="caller")
    with set_prediction_context(caller):
        prediction = _make_streaming_model(predict_stream).predict_stream("input")
        assert next(prediction) == "caller"
        assert get_prediction_context() is caller
        prediction.close()
    if owned_by_another_adapter:
        first.run(source.close)


@pytest.mark.parametrize("operation", ["close", "exhaust", "throw", "collect"])
def test_prediction_stream_releases_wrapped_generator_in_captured_context(operation):
    observed = []

    def predict_stream(data):
        def generate():
            try:
                with set_prediction_context(Context(request_id="nested")):
                    try:
                        yield get_prediction_context().request_id
                    finally:
                        observed.append(get_prediction_context().request_id)
            finally:
                observed.append(get_prediction_context().request_id)

        return map(str, generate())

    with set_prediction_context(Context(request_id="captured")):
        streams = [_make_streaming_model(predict_stream).predict_stream("input")]
    first = contextvars.copy_context()
    assert first.run(next, streams[0]) == "nested"
    assert first.run(get_prediction_context) is None
    caller = Context(request_id="caller")
    with set_prediction_context(caller):
        second = contextvars.copy_context()
        if operation == "close":
            second.run(streams[0].close)
        elif operation == "exhaust":
            with pytest.raises(StopIteration, match="^$"):
                second.run(next, streams[0])
        elif operation == "throw":
            with pytest.raises(ValueError, match="injected"):
                second.run(streams[0].throw, ValueError("injected"))
        else:
            second.run(streams.clear)
            second.run(gc.collect)
        assert second.run(get_prediction_context) is caller
        assert get_prediction_context() is caller
    assert first.run(get_prediction_context) is None
    assert observed == ["nested", "captured"]


@pytest.mark.parametrize("operation", ["transform", "send"])
def test_prediction_stream_retained_exception_does_not_delay_cleanup(operation):
    observed = []
    retained_errors = []

    def predict_stream(data):
        def generate():
            try:
                yield "chunk"
                yield "fail"
            finally:
                observed.append(get_prediction_context())

        def transform(value):
            if value == "fail":
                raise RuntimeError("transform failed")
            return value

        return map(transform, generate())

    captured = Context(request_id="captured")
    with set_prediction_context(captured):
        stream = _make_streaming_model(predict_stream).predict_stream("input")
    caller = Context(request_id="caller")
    with set_prediction_context(caller):
        assert next(stream) == "chunk"
        if operation == "transform":
            with pytest.raises(RuntimeError, match="transform failed") as error:
                next(stream)
        else:
            with pytest.raises(AttributeError, match="send") as error:
                stream.send("value")
        retained_errors.append(error.value)
        assert observed == [captured]
        assert get_prediction_context() is caller
