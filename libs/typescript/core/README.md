# MLflow Typescript SDK - Core

This is the core package of the [MLflow Typescript SDK](https://github.com/mlflow/mlflow/tree/master/libs/typescript). It is a skinny package that includes the core tracing functionality and manual instrumentation.

| Package            | NPM                                                                                                                           | Description                                                |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| [@mlflow/core](./) | [![npm package](https://img.shields.io/npm/v/%40mlflow%2Fcore?style=flat-square)](https://www.npmjs.com/package/@mlflow/core) | The core tracing functionality and manual instrumentation. |

## Installation

```bash
npm install @mlflow/core
```

## Quickstart

Start MLflow Tracking Server. If you have a local Python environment, you can run the following command:

```bash
pip install mlflow
mlflow server --backend-store-uri sqlite:///mlruns.db --port 5000
```

If you don't have Python environment locally, MLflow also supports Docker deployment or managed services. See [Self-Hosting Guide](https://mlflow.org/docs/latest/self-hosting/index.html) for getting started.

Instantiate MLflow SDK in your application:

```typescript
import * as mlflow from '@mlflow/core';

mlflow.init({
  trackingUri: 'http://localhost:5000',
  experimentId: '<experiment-id>',
});
```

For a Databricks experiment that stores traces in Unity Catalog, set its existing trace
location before calling `init()`:

```bash
export MLFLOW_TRACE_LOCATION=my_catalog.my_schema.my_table_prefix
```

When non-empty, the value must have three non-empty parts. You can also pass the `traceLocation`
object to `init()`; an explicit object takes precedence over the environment variable.
The SDK does not discover the UC location from the experiment or create it. Without
this setting (or with an empty value), traces use the experiment-backed path instead of the UC table.

Create a trace:

```typescript
// Wrap a function with mlflow.trace to generate a span when the function is called.
// MLflow will automatically record the function name, arguments, return value,
// latency, and exception information to the span.
const getWeather = mlflow.trace(
  (city: string) => {
    return `The weather in ${city} is sunny`;
  },
  // Pass options to set span name. See https://mlflow.org/docs/latest/genai/tracing/quickstart
  // for the full list of options.
  { name: 'get-weather' },
);
getWeather('San Francisco');

// Alternatively, start and end span manually
const span = mlflow.startSpan({ name: 'my-span' });
span.end();
```

### Trace data in S3

When the tracking server is started with `--no-serve-artifacts` and an `s3://` artifact root (for example,
SageMaker managed MLflow), the SDK writes `traces.json` to S3 directly with the AWS SDK. Install the
optional peer dependency:

```bash
npm install @aws-sdk/client-s3
```

Credentials and region come from the AWS SDK default provider chain, which reads `AWS_REGION`; the SDK
also reads `AWS_DEFAULT_REGION`, as boto3 does. Set `MLFLOW_S3_ENDPOINT_URL` to use S3-compatible
storage such as MinIO; without a configured region, requests to that endpoint are signed for `us-east-1`.
The other `MLFLOW_S3_*` options of the Python SDK are not supported.

Deleting a trace removes it from the tracking server but leaves `traces.json` in the bucket. If trace data
must not outlive the trace, delete the object as well or set an S3 lifecycle rule on the bucket.

With background trace logging (`MLFLOW_ENABLE_ASYNC_TRACE_LOGGING`), one upload daemon serves every process
that shares a `MLFLOW_WAL_DIR`. It writes `traces.json` only for processes whose AWS environment (the `AWS_*`
variables and the home directory) matches its own, and sends the spans of other processes to the tracking
server only. Give processes with different AWS configurations a `MLFLOW_WAL_DIR` of their own.

## Documentation 📘

Official documentation for MLflow Typescript SDK can be found [here](https://mlflow.org/docs/latest/genai/tracing/quickstart).

## License

This project is licensed under the [Apache License 2.0](https://github.com/mlflow/mlflow/blob/master/LICENSE.txt).
