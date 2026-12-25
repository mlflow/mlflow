import threading
import time
from unittest import mock

import pytest
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, PeriodicExportingMetricReader
from opentelemetry.util._once import Once

import mlflow
from mlflow.tracing.processor.otel_metrics_mixin import OtelMetricsMixin, _meter_provider_lock

_READER_THREAD_NAME = "OtelPeriodicExportingMetricReader"


@pytest.fixture(autouse=True)
def reset_global_meter_provider(monkeypatch: pytest.MonkeyPatch):
    """OpenTelemetry only allows the global MeterProvider to be set once; reset it per test."""
    monkeypatch.setattr(metrics._internal, "_METER_PROVIDER", None)
    monkeypatch.setattr(metrics._internal, "_METER_PROVIDER_SET_ONCE", Once())
    yield
    provider = metrics._internal._METER_PROVIDER
    if (
        provider is not None
        and not getattr(provider, "_shutdown", False)
        and hasattr(provider, "shutdown")
    ):
        provider.shutdown()


@pytest.fixture
def metric_reader() -> InMemoryMetricReader:
    """Create an in-memory metric reader for testing."""
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    metrics.set_meter_provider(provider)
    yield reader
    provider.shutdown()


def test_metrics_export(
    monkeypatch: pytest.MonkeyPatch, metric_reader: InMemoryMetricReader
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", "http://localhost:9090")
    mlflow.set_experiment("test_experiment")

    @mlflow.trace(span_type="CHAIN", name="parent")
    def parent_function() -> str:
        mlflow.update_current_trace({"env": "test", "version": "1.0"})
        time.sleep(0.01)  # 10ms
        return child_function()

    @mlflow.trace(span_type="LLM", name="child")
    def child_function() -> str:
        time.sleep(0.25)  # 250ms
        return "result"

    @mlflow.trace(span_type="TOOL", name="error_function")
    def error_function() -> None:
        time.sleep(1.0)  # 1000ms
        raise ValueError("Test error")

    # Execute successful trace
    parent_function()
    # Execute error trace
    with pytest.raises(ValueError, match="Test error"):
        error_function()

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None

    data_points = []
    for resource_metric in metrics_data.resource_metrics:
        for scope_metric in resource_metric.scope_metrics:
            for metric in scope_metric.metrics:
                if metric.name == "mlflow.trace.span.duration":
                    assert metric.unit == "ms"
                    data_points.extend(metric.data.data_points)

    assert len(data_points) == 3
    data_points.sort(key=lambda dp: dp.attributes["span_type"])
    chain_metric, llm_metric, tool_metric = data_points

    # LLM span (child) - 250ms
    llm_metric_attrs = dict(llm_metric.attributes)
    assert llm_metric_attrs["span_type"] == "LLM", data_points
    assert llm_metric_attrs["span_status"] == "OK"
    assert llm_metric_attrs["root"] is False
    assert llm_metric.sum >= 250

    # CHAIN span (parent) - includes child time, so ~260ms total
    chain_metric_attrs = dict(chain_metric.attributes)
    assert chain_metric_attrs["span_type"] == "CHAIN", data_points
    assert chain_metric_attrs["span_status"] == "OK"
    assert chain_metric_attrs["root"] is True
    assert chain_metric_attrs["tags.env"] == "test"
    assert chain_metric_attrs["tags.version"] == "1.0"
    assert chain_metric.sum >= 260

    # TOOL span (error) - 1000ms
    tool_metric_attrs = dict(tool_metric.attributes)
    assert tool_metric_attrs["span_type"] == "TOOL", data_points
    assert tool_metric_attrs["span_status"] == "ERROR"
    assert tool_metric_attrs["root"] is True
    assert tool_metric.sum >= 990


def test_no_metrics_when_disabled(
    monkeypatch: pytest.MonkeyPatch, metric_reader: InMemoryMetricReader
) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", raising=False)

    @mlflow.trace(name="test")
    def test_function() -> str:
        return "result"

    test_function()

    metrics_data = metric_reader.get_metrics_data()

    metric_names = []
    if metrics_data:
        for resource_metric in metrics_data.resource_metrics:
            for scope_metric in resource_metric.scope_metrics:
                metric_names.extend(metric.name for metric in scope_metric.metrics)

    assert "mlflow.trace.span.duration" not in metric_names


class _Processor(OtelMetricsMixin):
    pass


def _reader_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == _READER_THREAD_NAME and t.is_alive()]


def _spy_init(cls: type, **kwargs):
    return mock.patch.object(cls, "__init__", autospec=True, side_effect=cls.__init__, **kwargs)


@pytest.fixture
def otlp_metrics_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", "http://localhost:4318/v1/metrics")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "600000")


@pytest.mark.usefixtures("otlp_metrics_env")
def test_repeated_processor_init_reuses_single_meter_provider() -> None:
    # Each ``set_destination`` call builds new span processors that set up metrics again.
    before = len(_reader_threads())
    with (
        _spy_init(MeterProvider) as provider_init,
        _spy_init(PeriodicExportingMetricReader) as reader_init,
    ):
        processors = [_Processor() for _ in range(5)]
        for processor in processors:
            processor._setup_metrics_if_necessary()

    assert all(p._duration_histogram is not None for p in processors)
    assert provider_init.call_count == 1
    assert reader_init.call_count == 1
    assert len(_reader_threads()) == before + 1
    assert isinstance(metrics.get_meter_provider(), MeterProvider)


@pytest.mark.usefixtures("otlp_metrics_env")
def test_application_meter_provider_is_reused(metric_reader: InMemoryMetricReader) -> None:
    app_provider = metrics.get_meter_provider()
    before = len(_reader_threads())
    with (
        _spy_init(MeterProvider) as provider_init,
        _spy_init(PeriodicExportingMetricReader) as reader_init,
    ):
        processors = [_Processor() for _ in range(3)]
        for processor in processors:
            processor._setup_metrics_if_necessary()

    provider_init.assert_not_called()
    reader_init.assert_not_called()
    assert len(_reader_threads()) == before
    assert metrics.get_meter_provider() is app_provider

    processors[-1]._duration_histogram.record(1.0)
    data = metric_reader.get_metrics_data()
    names = [
        m.name
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        if sm.scope.name == "mlflow.tracing"
        for m in sm.metrics
    ]
    assert names == ["mlflow.trace.span.duration"]


@pytest.mark.usefixtures("otlp_metrics_env")
def test_provider_is_shut_down_when_another_provider_wins_registration() -> None:
    winner = MeterProvider(metric_readers=[InMemoryMetricReader()])
    original_set = metrics.set_meter_provider
    before = len(_reader_threads())

    def lose_race(provider: MeterProvider) -> None:
        original_set(winner)
        original_set(provider)  # Refused: the global provider can only be set once.

    lock_held_during_shutdown: list[bool] = []
    real_shutdown = MeterProvider.shutdown

    def checked_shutdown(self: MeterProvider, *args, **kwargs):
        lock_held_during_shutdown.append(_meter_provider_lock.locked())
        return real_shutdown(self, *args, **kwargs)

    with (
        mock.patch.object(metrics, "set_meter_provider", side_effect=lose_race),
        mock.patch.object(
            MeterProvider, "shutdown", autospec=True, side_effect=checked_shutdown
        ) as shutdown,
    ):
        processor = _Processor()
        processor._setup_metrics_if_necessary()

    assert metrics.get_meter_provider() is winner
    shutdown.assert_called_once()
    assert shutdown.call_args.args[0] is not winner
    assert lock_held_during_shutdown == [False]
    assert processor._duration_histogram is not None
    assert len(_reader_threads()) == before


@pytest.mark.usefixtures("otlp_metrics_env")
def test_noop_meter_provider_is_reused() -> None:
    noop = metrics.NoOpMeterProvider()
    metrics.set_meter_provider(noop)
    before = len(_reader_threads())
    with (
        _spy_init(MeterProvider) as provider_init,
        _spy_init(PeriodicExportingMetricReader) as reader_init,
    ):
        processor = _Processor()
        processor._setup_metrics_if_necessary()

    provider_init.assert_not_called()
    reader_init.assert_not_called()
    assert len(_reader_threads()) == before
    assert metrics.get_meter_provider() is noop
    assert processor._duration_histogram is not None


@pytest.mark.usefixtures("otlp_metrics_env")
def test_no_reader_thread_leaks_when_set_meter_provider_raises() -> None:
    before = len(_reader_threads())
    with mock.patch.object(metrics, "set_meter_provider", side_effect=RuntimeError("boom")):
        processor = _Processor()
        with pytest.raises(RuntimeError, match="boom"):
            processor._setup_metrics_if_necessary()

    assert processor._duration_histogram is None
    assert len(_reader_threads()) == before


@pytest.mark.usefixtures("otlp_metrics_env")
def test_no_reader_thread_leaks_when_meter_provider_init_raises() -> None:
    before = len(_reader_threads())
    with mock.patch.object(MeterProvider, "__init__", side_effect=RuntimeError("boom")):
        processor = _Processor()
        with pytest.raises(RuntimeError, match="boom"):
            processor._setup_metrics_if_necessary()

    assert processor._duration_histogram is None
    assert len(_reader_threads()) == before


@pytest.mark.usefixtures("otlp_metrics_env")
def test_concurrent_processor_init_creates_single_meter_provider() -> None:
    num_threads = 8
    barrier = threading.Barrier(num_threads)
    processors = [_Processor() for _ in range(num_threads)]
    before = len(_reader_threads())

    def setup(processor: _Processor) -> None:
        barrier.wait()
        processor._setup_metrics_if_necessary()

    with _spy_init(MeterProvider) as provider_init:
        threads = [threading.Thread(target=setup, args=(p,)) for p in processors]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert provider_init.call_count == 1
    assert len(_reader_threads()) == before + 1
    assert all(p._duration_histogram is not None for p in processors)
