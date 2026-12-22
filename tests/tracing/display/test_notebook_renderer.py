import mimetypes
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest


@pytest.mark.parametrize(
    ("failure", "message"),
    [("missing", "Synthetic artifact missing"), ("network", "Failed to fetch")],
)
def test_notebook_pagination_clears_previous_trace_on_fetch_error(
    failure, message, tmp_path, monkeypatch
):
    playwright = pytest.importorskip("playwright.sync_api")
    build_dir = Path(__file__).resolve().parents[3] / "mlflow/server/js/build"
    if not (build_dir / "lib/notebook-trace-renderer/index.html").exists():
        pytest.skip("Build the MLflow UI with yarn build before running this browser test")

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    first_trace_id = "tr-synthetic-first"
    second_trace_id = "tr-synthetic-second"
    artifact_requests = []
    artifact = {
        "spans": [
            {
                "name": "synthetic-first-span",
                "context": {"trace_id": "1" * 32, "span_id": "1" * 16},
                "parent_id": None,
                "start_time": 1_000_000_000,
                "end_time": 2_000_000_000,
                "status": {"status_code": 1},
                "attributes": {
                    "mlflow.spanType": '"CHAIN"',
                    "mlflow.spanInputs": '{"prompt": "synthetic input"}',
                    "mlflow.spanOutputs": '{"result": "synthetic output"}',
                },
                "events": [],
            }
        ]
    }

    def handle_request(route):
        url = urlsplit(route.request.url)
        if url.path.endswith("/ajax-api/2.0/mlflow/get-trace-artifact"):
            trace_id = parse_qs(url.query)["request_id"][0]
            artifact_requests.append(trace_id)
            if trace_id == first_trace_id:
                route.fulfill(json=artifact)
            elif failure == "network":
                route.abort("failed")
            else:
                route.fulfill(
                    status=404,
                    json={
                        "error_code": "RESOURCE_DOES_NOT_EXIST",
                        "message": "Synthetic artifact missing",
                    },
                )
        elif url.path.startswith("/static-files/"):
            path = build_dir / url.path.removeprefix("/static-files/")
            route.fulfill(
                path=path,
                content_type=mimetypes.guess_type(path)[0] or "application/octet-stream",
            )
        else:
            route.fulfill(json={})

    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--no-sandbox"])
        try:
            page = browser.new_page()
            page.route("**/*", handle_request)
            page.goto(
                "http://127.0.0.1:20046/static-files/lib/notebook-trace-renderer/index.html"
                f"?trace_id={first_trace_id}&trace_id={second_trace_id}"
                "&experiment_id=1&experiment_id=1"
            )

            first_span = page.get_by_text("synthetic-first-span", exact=True)
            playwright.expect(first_span).to_be_visible()
            playwright.expect(page.get_by_role("link", name="View in MLflow UI")).to_have_attribute(
                "href",
                f"/#/experiments/1/traces?selectedEvaluationId={first_trace_id}"
                f"&traceId={first_trace_id}&compareRunsMode=TRACES",
            )

            page.get_by_title("2", exact=True).click()

            playwright.expect(page.get_by_text(message, exact=True)).to_be_visible()
            playwright.expect(
                page.get_by_text(f"(ID: {second_trace_id})", exact=False)
            ).to_be_visible()
            playwright.expect(first_span).to_have_count(0)
            playwright.expect(page.get_by_role("link", name="View in MLflow UI")).to_have_count(0)
            assert artifact_requests == [first_trace_id, second_trace_id]
        finally:
            browser.close()
