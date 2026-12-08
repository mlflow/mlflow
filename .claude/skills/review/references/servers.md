# Servers

Run one checkout's servers at a time. The commands below use `$pr_checkout` for the source
and `$tmp_dir/work/pr` for its data, logs, and PID files. For the base run, use
`$tmp_dir/checkouts/base` and `$tmp_dir/work/base` in their place throughout.

## Backend server

Use one worker, so a request always reaches the process you are watching:

```bash
mkdir -p "$tmp_dir/work/pr"
cd "$pr_checkout" || exit 1
uv run mlflow server --dev --workers 1 --host localhost --port 5000 \
  --backend-store-uri "sqlite:///$tmp_dir/work/pr/mlflow.db" \
  --artifacts-destination "$tmp_dir/work/pr/artifacts" \
  > "$tmp_dir/work/pr/backend.log" 2>&1 &
echo $! > "$tmp_dir/work/pr/backend.pid"
```

Wait until it is ready. If it dies or never answers, the loop prints the log:

```bash
for _ in $(seq 30); do
  curl -fsS --max-time 2 http://localhost:5000/health >/dev/null 2>&1 && exit 0
  kill -0 "$(cat "$tmp_dir/work/pr/backend.pid")" || break
  sleep 2
done
tail -20 "$tmp_dir/work/pr/backend.log"
exit 1
```

Trace logging is asynchronous. Call `mlflow.flush_trace_async_logging()` before another client
reads a trace you just logged.

To check compatibility with an older server, run a released version on another port:

```bash
uvx --from "mlflow==<version>" mlflow server --workers 1 --host localhost --port 5002 \
  --backend-store-uri "sqlite:///$tmp_dir/work/old.db" > "$tmp_dir/work/old.log" 2>&1 &
echo $! > "$tmp_dir/work/old.pid"
```

### Basic auth for per-user views and permissions

A plain server runs every request as one user. Decide before seeding data. Basic auth rejects
`--dev` and needs the `auth` extra, an admin password, and a config file:

```bash
mkdir -p "$tmp_dir/work/pr"
cat > "$tmp_dir/work/pr/auth.ini" <<EOF
[mlflow]
default_permission = READ
database_uri = sqlite:///$tmp_dir/work/pr/auth.db
admin_username = admin
EOF
cd "$pr_checkout" || exit 1
MLFLOW_AUTH_CONFIG_PATH="$tmp_dir/work/pr/auth.ini" MLFLOW_AUTH_ADMIN_PASSWORD='LocalReview-12345' \
  MLFLOW_FLASK_SERVER_SECRET_KEY="$(openssl rand -hex 32)" \
  uv run --extra auth mlflow server --app-name basic-auth --workers 1 --host localhost --port 5000 \
  --backend-store-uri "sqlite:///$tmp_dir/work/pr/mlflow.db" \
  --artifacts-destination "$tmp_dir/work/pr/artifacts" \
  > "$tmp_dir/work/pr/backend.log" 2>&1 &
echo $! > "$tmp_dir/work/pr/backend.pid"
```

As the admin, create users with `POST /api/2.0/mlflow/users/create` and grant access with
`POST /api/3.0/mlflow/users/permissions/grant`. Sign the browser in with
`agent-browser --session review set credentials <user> <password>`.

## Frontend dev server

Use `localhost` for readiness checks and browser URLs:

```bash
mkdir -p "$tmp_dir/work/pr"
cd "$pr_checkout/mlflow/server/js" || exit 1
yarn install --immutable
PORT=3000 BROWSER=none CI=false yarn start > "$tmp_dir/work/pr/frontend.log" 2>&1 &
echo $! > "$tmp_dir/work/pr/frontend.pid"
```

Wait with the same loop on `http://localhost:3000/`, `frontend.pid`, and `frontend.log`, with
150 attempts and `run_in_background: true`, because the first compile takes two to four
minutes. Seed data meanwhile. Run a Jest file with `yarn test <path>`.

For a backend on another port, set `MLFLOW_PROXY=http://localhost:<port>/`. Unless
`MLFLOW_DEV_PROXY_MODE` is set, that switches the frontend to HTTPS: use `curl -k` with
`https://localhost:<frontend_port>/`, and pass `--ignore-https-errors` on the browser's first
`open`.

## Stop servers and switch checkouts

Stop the server parents using their recorded PIDs so they cannot respawn workers. Avoid broad
`pkill` or `pgrep -f` patterns that can match your own shell. A worker can outlive `yarn start`
or the backend reloader. Check the default ports with `lsof -nP -iTCP:3000 -iTCP:5000 -sTCP:LISTEN`.
For any remaining listener, check its working directory with `lsof -a -p "$pid" -d cwd`
and stop it if it belongs to the outgoing checkout. Start the next checkout once both ports are free.
