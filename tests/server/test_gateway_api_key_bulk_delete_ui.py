from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pytest

playwright = pytest.importorskip("playwright.sync_api")

BUILD = Path(__file__).resolve().parents[2] / "mlflow/server/js/build"
ORIGIN = "http://127.0.0.1:20042"
ERROR = "Failed to delete some API keys. Please try again."


@pytest.mark.parametrize(
    ("failed_ids", "cancel_before_retry"),
    [
        pytest.param([], False, id="success"),
        pytest.param(["synthetic-key-1", "synthetic-key-2"], False, id="total-failure"),
        pytest.param(["synthetic-key-2"], False, id="partial-failure"),
        pytest.param(["synthetic-key-2"], True, id="cancel-and-reopen"),
    ],
)
def test_bulk_delete_api_keys_keeps_failures_open_for_retry(
    failed_ids, cancel_before_retry, tmp_path, monkeypatch
):
    if not (BUILD / "index.html").exists():
        pytest.skip("Build the MLflow UI before running browser tests")

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    secrets = {
        f"synthetic-key-{n}": {
            "secret_id": f"synthetic-key-{n}",
            "secret_name": f"Synthetic key {n}",
            "provider": "openai",
            "masked_values": {},
            "created_at": 1700000000000,
            "last_updated_at": 1700000000000,
        }
        for n in (1, 2)
    }
    failures = set(failed_ids)
    delete_calls = []
    list_calls = []

    def handle_request(route):
        url = urlsplit(route.request.url)
        if f"{url.scheme}://{url.netloc}" != ORIGIN:
            route.abort()
            return
        path = url.path
        if path.endswith("/gateway/secrets/delete"):
            secret_id = route.request.post_data_json["secret_id"]
            delete_calls.append(secret_id)
            if secret_id in failures:
                route.fulfill(status=500, json={"message": "Synthetic deletion failure"})
            elif secret_id not in secrets:
                route.fulfill(status=404, json={"message": "Synthetic key already deleted"})
            else:
                del secrets[secret_id]
                route.fulfill(json={})
        elif path.endswith("/gateway/secrets/list"):
            list_calls.append(True)
            route.fulfill(json={"secrets": list(secrets.values())})
        elif path.endswith("/gateway/secrets/config"):
            route.fulfill(json={"secrets_available": True})
        elif path.endswith("/gateway/endpoints/list"):
            route.fulfill(json={"endpoints": []})
        elif path.endswith("/gateway/model-definitions/list"):
            route.fulfill(json={"model_definitions": []})
        elif path.endswith("/gateway/bindings/list"):
            route.fulfill(json={"bindings": []})
        elif path.startswith(("/ajax-api/", "/api/")):
            route.fulfill(json={})
        else:
            asset = BUILD / (path.removeprefix("/static-files/") if path != "/" else "index.html")
            if asset.is_file():
                route.fulfill(path=asset)
            else:
                route.abort()

    with playwright.sync_playwright() as driver:
        with driver.chromium.launch(
            channel="chrome", headless=True, args=["--no-sandbox"]
        ) as browser:
            page = browser.new_page()
            page.route("**/*", handle_request)
            page.goto(f"{ORIGIN}/#/settings/llm-connections")
            playwright.expect(page.get_by_text("Synthetic key 1", exact=True)).to_be_visible()
            page.get_by_role("checkbox").nth(1).check()
            page.get_by_role("checkbox").nth(2).check()
            page.get_by_role("button", name="Delete (2)", exact=True).click()
            dialog = page.get_by_role("dialog")
            playwright.expect(dialog.get_by_text(ERROR)).to_have_count(0)
            initial_list_calls = len(list_calls)
            dialog.get_by_role("button", name="Delete", exact=True).click()

            if failed_ids:
                playwright.expect(dialog.get_by_text(ERROR)).to_be_visible()
                playwright.expect(
                    dialog.get_by_role("button", name="Delete", exact=True)
                ).to_be_enabled()
                playwright.expect(dialog).to_have_accessible_name(
                    f"Delete {len(failed_ids)} API {'Key' if len(failed_ids) == 1 else 'Keys'}"
                )
                playwright.expect(
                    page.get_by_role("button", name=f"Delete ({len(failed_ids)})", exact=True)
                ).to_be_enabled()
                assert len(list_calls) > initial_list_calls
                assert Counter(delete_calls) == Counter(["synthetic-key-1", "synthetic-key-2"])

                if cancel_before_retry:
                    dialog.get_by_role("button", name="Cancel", exact=True).click()
                    playwright.expect(dialog).to_have_count(0)
                    page.get_by_role(
                        "button", name=f"Delete ({len(failed_ids)})", exact=True
                    ).click()
                    playwright.expect(dialog.get_by_text(ERROR)).to_have_count(0)
                failures.clear()
                dialog.get_by_role("button", name="Delete", exact=True).click()

            playwright.expect(dialog).to_have_count(0)
            playwright.expect(page.get_by_text("No API keys created", exact=True)).to_be_visible()
            assert not secrets
            assert Counter(delete_calls) == Counter([
                "synthetic-key-1",
                "synthetic-key-2",
                *failed_ids,
            ])
