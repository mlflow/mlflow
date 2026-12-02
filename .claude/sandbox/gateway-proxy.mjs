import http from "node:http";
import https from "node:https";

let credentials = "";
for await (const chunk of process.stdin) {
  credentials += chunk.toString("utf8");
  if (credentials.length > 16_384) {
    throw new Error("Gateway proxy credentials are too large");
  }
}
const [token, proxyToken, ...extra] = credentials.trimEnd().split("\n");
if (!token?.trim()) throw new Error("Gateway bearer is missing");
if (!proxyToken?.trim()) throw new Error("Proxy bearer is missing");
if (extra.length) throw new Error("Unexpected gateway proxy credentials");
delete process.env.GATEWAY_TOKEN;

const base = new URL(process.env.GATEWAY_URL);
if (base.protocol !== "https:" || base.username || base.password || base.search || base.hash) {
  throw new Error("Invalid gateway URL");
}

// Gateway provider surfaces the sandbox may reach, e.g. "anthropic,openai,gemini".
const providers = (process.env.GATEWAY_PROVIDERS ?? "anthropic").split(",");
if (!providers.every((p) => /^[a-z]+$/.test(p))) throw new Error("Invalid gateway providers");

// Optional "Name: value" header line set on every forwarded request, so calls the agent makes
// with its own client carry the same cost-attribution tags as Claude Code's.
const customHeader = process.env.GATEWAY_CUSTOM_HEADERS?.match(/^([\w-]+):\s*(.+)$/);
if (process.env.GATEWAY_CUSTOM_HEADERS && !customHeader) {
  throw new Error("Invalid gateway custom header");
}

function forwardedHeaders(headers) {
  const result = { ...headers };
  for (const name of String(headers.connection ?? "").split(",")) {
    delete result[name.trim().toLowerCase()];
  }
  for (const name of [
    "connection",
    "proxy-connection",
    "keep-alive",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
  ]) {
    delete result[name];
  }
  return result;
}

const burstSize = Number(process.env.GATEWAY_BURST_SIZE ?? 10);
if (!Number.isSafeInteger(burstSize) || burstSize < 1) {
  throw new Error("GATEWAY_BURST_SIZE must be a positive integer");
}
let tokens = burstSize;
let lastRefill = performance.now();

function retryAfterSeconds() {
  const now = performance.now();
  tokens = Math.min(burstSize, tokens + (now - lastRefill) / 1000);
  lastRefill = now;
  if (tokens < 1) return Math.ceil(1 - tokens);
  tokens -= 1;
  return 0;
}

const server = http.createServer((request, response) => {
  const receivedAt = new Date().toISOString();
  let bodyBytes = 0;
  let hasSafeguards = null;
  let logged = false;
  const logAccess = () => {
    if (logged) return;
    logged = true;
    process.stdout.write(
      `${JSON.stringify({
        received_at: receivedAt,
        method: request.method,
        path: request.url,
        status: response.writableFinished ? response.statusCode : 499,
        bytes: bodyBytes,
        has_safeguards: hasSafeguards,
      })}\n`,
    );
  };
  response.on("finish", logAccess);
  response.on("close", logAccess);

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
  // Google's SDKs send the key as `x-goog-api-key` rather than as a bearer.
  const presented = request.headers.authorization ?? `Bearer ${request.headers["x-goog-api-key"]}`;
  if (presented !== "Bearer " + proxyToken) {
    response.writeHead(401, { "WWW-Authenticate": "Bearer" }).end();
    return;
  }
  if (!providers.some((p) => local.pathname.startsWith(`/${p}/`))) {
    response.writeHead(404).end();
    return;
  }

  const retryAfter = retryAfterSeconds();
  if (retryAfter > 0) {
    response.writeHead(429, { "Retry-After": String(retryAfter) }).end();
    return;
  }

  const upstream = new URL(base);
  upstream.pathname = `${base.pathname.replace(/\/+$/, "")}${local.pathname}`;
  upstream.search = local.search;
  const headers = forwardedHeaders(request.headers);
  headers.host = upstream.host;
  headers.authorization = "Bearer " + token;
  delete headers["x-goog-api-key"];
  if (customHeader) headers[customHeader[1].toLowerCase()] = customHeader[2];

  const outgoing = https.request(upstream, { method: request.method, headers }, (incoming) => {
    response.writeHead(incoming.statusCode ?? 502, forwardedHeaders(incoming.headers));
    incoming.on("data", (chunk) => {
      bodyBytes += chunk.length;
    });
    incoming.pipe(response);
  });
  outgoing.setTimeout(600_000, () => outgoing.destroy(new Error("Gateway timeout")));
  outgoing.on("error", () => {
    if (response.headersSent) response.destroy();
    else response.writeHead(502).end();
  });
  request.on("aborted", () => outgoing.destroy());
  response.on("close", () => {
    if (!response.writableFinished) outgoing.destroy();
  });
  if (
    request.method === "POST" &&
    local.pathname === "/anthropic/v1/messages" &&
    String(request.headers["content-encoding"] ?? "identity").toLowerCase() === "identity"
  ) {
    const maxRequestBodyBytes = 16 * 1024 * 1024;
    const requestChunks = [];
    let requestBytes = 0;
    request.on("data", (chunk) => {
      requestBytes += chunk.length;
      if (requestBytes <= maxRequestBodyBytes) {
        requestChunks.push(chunk);
      } else {
        requestChunks.length = 0;
      }
    });
    request.on("end", () => {
      if (requestBytes <= maxRequestBodyBytes) {
        try {
          const body = JSON.parse(
            new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(requestChunks)),
          );
          if (body !== null && typeof body === "object" && !Array.isArray(body)) {
            hasSafeguards = Object.hasOwn(body, "safeguards");
          }
        } catch {
          // Leave presence unknown when the request is not readable JSON.
        }
      }
      requestChunks.length = 0;
    });
    request.on("aborted", () => {
      requestChunks.length = 0;
    });
  }
  request.pipe(outgoing);
});
server.requestTimeout = 0;
server.listen(8080, "127.0.0.1");
