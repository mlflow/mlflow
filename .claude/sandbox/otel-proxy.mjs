// Forwards telemetry and native MLflow trace metadata to one Databricks UC location.
// The real bearer stays in this process; callers use a local placeholder token.
import http from "node:http";
import https from "node:https";

const MAX_BODY_BYTES = 8 * 1024 * 1024;

let credentials = "";
for await (const chunk of process.stdin) {
  credentials += chunk.toString("utf8");
  if (credentials.length > 16_384) {
    throw new Error("Telemetry proxy credentials are too large");
  }
}
const [token, proxyToken, ...extra] = credentials.trimEnd().split("\n");
if (!token?.trim()) throw new Error("Telemetry bearer is missing");
if (!proxyToken?.trim()) throw new Error("Proxy bearer is missing");
if (extra.length) throw new Error("Unexpected telemetry proxy credentials");
delete process.env.TELEMETRY_TOKEN;

const host = new URL(process.env.DATABRICKS_HOST);
if (host.protocol !== "https:" || host.username || host.password || host.search || host.hash) {
  throw new Error("Invalid Databricks host");
}
// <catalog>.<schema>.<table_prefix> of a Unity Catalog trace location.
const location = process.env.TRACE_LOCATION ?? "";
if (!/^[A-Za-z0-9_]+\.[A-Za-z0-9_]+\.[A-Za-z0-9_]+$/.test(location)) {
  throw new Error("Invalid trace location");
}

const routes = {
  "/v1/traces": { path: "/api/2.0/otel/v1/traces", table: `${location}_otel_spans` },
  "/v1/logs": { path: "/api/2.0/otel/v1/logs", table: `${location}_otel_logs` },
  "/v1/metrics": { path: "/api/2.0/otel/v1/metrics", table: `${location}_otel_metrics` },
};
routes["/api/2.0/otel/v1/traces"] = routes["/v1/traces"];

function handle(request, response) {
  let local;
  try {
    local = new URL(request.url ?? "/", "http://localhost");
  } catch {
    response.writeHead(400).end();
    return;
  }
  if (local.pathname === "/healthz") {
    response.writeHead(200).end();
    return;
  }
  if (request.headers.authorization !== "Bearer " + proxyToken) {
    response.writeHead(401, { "WWW-Authenticate": "Bearer" }).end();
    return;
  }
  const traceInfo = local.pathname.match(
    /^\/api\/4\.0\/mlflow\/traces\/([^/]+)\/([0-9a-f]{32})\/info$/,
  );
  const route =
    routes[local.pathname] ?? (traceInfo?.[1] === location ? { path: local.pathname } : undefined);
  if (!route || request.method !== "POST") {
    response.writeHead(404).end();
    return;
  }

  const chunks = [];
  let size = 0;
  request.on("data", (chunk) => {
    size += chunk.length;
    if (size > MAX_BODY_BYTES) {
      response.writeHead(413).end();
      request.destroy();
      return;
    }
    chunks.push(chunk);
  });
  request.on("end", () => {
    if (response.headersSent) return;
    const body = Buffer.concat(chunks);
    if (traceInfo) {
      let info;
      try {
        info = JSON.parse(body);
      } catch {
        response.writeHead(400).end();
        return;
      }
      const uc = info?.trace_location?.uc_table_prefix;
      if (
        info?.trace_id !== `trace:/${location}/${traceInfo[2]}` ||
        info?.trace_location?.type !== "UC_TABLE_PREFIX" ||
        `${uc?.catalog_name}.${uc?.schema_name}.${uc?.table_prefix}` !== location
      ) {
        response.writeHead(400).end();
        return;
      }
    }
    const upstream = new URL(route.path, host);
    const outgoing = https.request(
      upstream,
      {
        method: "POST",
        headers: {
          authorization: "Bearer " + token,
          "content-type": traceInfo
            ? "application/json"
            : (request.headers["content-type"] ?? "application/x-protobuf"),
          "content-length": body.length,
          ...(route.table ? { "x-databricks-uc-table-name": route.table } : {}),
        },
      },
      (incoming) => {
        process.stdout.write(
          `${JSON.stringify({ path: local.pathname, bytes: body.length, status: incoming.statusCode })}\n`,
        );
        response.writeHead(incoming.statusCode ?? 502, {
          "content-type": incoming.headers["content-type"] ?? "application/x-protobuf",
        });
        incoming.pipe(response);
      },
    );
    outgoing.setTimeout(60_000, () => outgoing.destroy(new Error("Telemetry upstream timeout")));
    outgoing.on("error", (err) => {
      process.stdout.write(`${JSON.stringify({ path: local.pathname, error: err.message })}\n`);
      if (response.headersSent) response.destroy();
      else response.writeHead(502).end();
    });
    outgoing.end(body);
  });
}

// TCP for exporters that go through the sandbox's HTTP proxy, and a Unix socket for those that
// connect directly: srt allows Unix sockets, and a relay in the sandbox forwards to it.
http.createServer(handle).listen(8081, "127.0.0.1");
if (process.env.TELEMETRY_SOCKET) {
  http.createServer(handle).listen(process.env.TELEMETRY_SOCKET);
}
