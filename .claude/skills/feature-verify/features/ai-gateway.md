---
last_proven: "1e66af475dc4723915d1e564b92bb400bea060b6"
paths:
  - mlflow/server/js/src/gateway
  - mlflow/gateway
  - mlflow/server/gateway_api.py
  - mlflow/server/handlers.py
  - mlflow/store/tracking/gateway
  - mlflow/utils/crypto.py
---

# AI Gateway administration

The AI Gateway stores provider API keys, model definitions, and named endpoints on the tracking
server. Users manage endpoints and budget policies under `/gateway` in the UI or through the REST
API. An endpoint page has Overview, Guardrails, Usage, and Traces tabs. Budget policies alert on or
reject requests once spend passes a limit. API keys are masked in every response.

## Sub-features

- `gateway-endpoint-rest` creating a secret, a model definition, and an endpoint through REST masks the key and lists the endpoint in `GET /gateway/mlflow/v1/models`.
- `gateway-model-in-use` deleting a model definition that an endpoint uses returns HTTP 409 `RESOURCE_CONFLICT`.
- `gateway-unknown-endpoint` invoking an endpoint that does not exist returns HTTP 404 `RESOURCE_DOES_NOT_EXIST`.
- `gateway-endpoint-ui` the Endpoints page lists the endpoint, and its page opens on Overview and has a Traces tab.
- `gateway-budget-rest` budget policies created through REST appear in `budgets/list` and `budgets/windows`, and `budgets/delete` removes them.
- `gateway-budget-ui` "Create budget policy" on the Budgets page saves a policy and adds its row.

## How to get to it (user POV)

- UI: "AI Gateway" in the side nav opens `/gateway`. Click an endpoint's name for `/gateway/endpoints/<endpoint_id>`. Budgets are at `/gateway/budgets`.
- REST administration: `/api/3.0/mlflow/gateway/` with `secrets/create`, `model-definitions/create`, `endpoints/create`, `endpoints/list`, `budgets/create`, `budgets/list`, and `budgets/windows`. The `delete` routes use the `DELETE` method.
- REST invocation: `POST /gateway/<endpoint_name>/mlflow/invocations`, and `GET /gateway/mlflow/v1/models` to list endpoints.

## Driving it with agent-browser and REST

Preconditions:

A fresh backend on `localhost:5000` with an empty data directory, and the frontend on `localhost:3000`. The key below is fake. No check sends a request to a provider. Run the checks in order.

- `gateway-endpoint-rest`: run the commands below. The secret response shows `"api_key": "sk-...1234"`, never the full key, and the last command lists `"id":"e2e-endpoint"`.

  ```bash
  G=http://localhost:5000/api/3.0/mlflow/gateway
  secret=$(curl -sS -X POST $G/secrets/create -H 'Content-Type: application/json' -d '{"secret_name":"e2e-key","secret_value":{"api_key":"sk-e2e-secret-1234"},"provider":"openai"}')
  echo "$secret"
  secret_id=$(echo "$secret" | jq -r .secret.secret_id)
  model_id=$(curl -sS -X POST $G/model-definitions/create -H 'Content-Type: application/json' -d "{\"name\":\"e2e-model\",\"secret_id\":\"$secret_id\",\"provider\":\"openai\",\"model_name\":\"gpt-4o-mini\"}" | jq -r .model_definition.model_definition_id)
  curl -sS -X POST $G/endpoints/create -H 'Content-Type: application/json' -d "{\"name\":\"e2e-endpoint\",\"usage_tracking\":true,\"model_configs\":[{\"model_definition_id\":\"$model_id\",\"linkage_type\":\"PRIMARY\",\"weight\":1.0}]}"
  curl -sS http://localhost:5000/gateway/mlflow/v1/models
  ```

- `gateway-model-in-use`: in the same shell, run `curl -sS -w ' %{http_code}' -X DELETE $G/model-definitions/delete -H 'Content-Type: application/json' -d "{\"model_definition_id\":\"$model_id\"}"`. It returns `RESOURCE_CONFLICT` with "Cannot delete model definition that is currently in use by endpoints" and `409`.
- `gateway-unknown-endpoint`: run `curl -sS -w ' %{http_code}' -X POST http://localhost:5000/gateway/nope/mlflow/invocations -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}]}'`. It returns `RESOURCE_DOES_NOT_EXIST` with "GatewayEndpoint not found (name='nope')" and `404`.
- `gateway-endpoint-ui`: `$browser open "http://localhost:3000/#/gateway"`, then `$browser wait 4000`. The table has a row with `link "e2e-endpoint"` and `gpt-4o-mini`. Click that link by its ref from `$browser snapshot -i` and run `$browser wait 2000`. `heading "e2e-endpoint"` appears with tabs Overview (selected), Guardrails, Usage, and Traces. Run `$browser find role tab click --name "Traces"` and `$browser wait 1200`. `$browser get url` ends with `?tab=traces`, and the panel has `link "Open full trace viewer"`.
- `gateway-budget-rest`: run `curl -sS -X POST http://localhost:5000/api/3.0/mlflow/gateway/budgets/create -H 'Content-Type: application/json' -d '{"budget_unit":"USD","budget_amount":5,"duration":{"unit":"DAYS","value":1},"target_scope":"GLOBAL","budget_action":"ALERT"}'`. `curl -sS http://localhost:5000/api/3.0/mlflow/gateway/budgets/list` lists it with `"budget_amount": 5.0`, and `curl -sS http://localhost:5000/api/3.0/mlflow/gateway/budgets/windows` shows its window with `"current_spend": 0.0`. Delete it with `curl -sS -X DELETE http://localhost:5000/api/3.0/mlflow/gateway/budgets/delete -H 'Content-Type: application/json' -d '{"budget_policy_id":"<budget_policy_id>"}'`, which returns `{}`, and `budgets/list` no longer has it.
- `gateway-budget-ui`: `$browser open "http://localhost:3000/#/gateway/budgets"`, then `$browser wait 3000`. Run `$browser find role button click --name "Create budget policy"` and `$browser wait 600`. In `dialog "Create Budget Policy"`, fill `spinbutton "e.g., 100.00"` with `25` by its ref and click `button "Create"` by its ref. After `$browser wait 1200`, the table has a `$25` row, and `budgets/list` shows `"budget_amount": 25.0` with the defaults `MONTHS` and `REJECT`.

## Gotchas

- A secret's `auth_config.api_base` must use `https`. An `http` address such as a local mock server is refused with "Invalid Gateway secret api_base scheme".
- The delete routes answer only `DELETE`. A `POST` returns an HTML 405 page.
- The gateway UI route is `http://localhost:3000/#/gateway`, not under `/experiments`.
- "Create" in the budget dialog stays disabled until an amount is filled.
- The Guardrails, Usage, and Traces tabs need usage tracking on the endpoint. The Traces tab was called Logs in earlier versions.
