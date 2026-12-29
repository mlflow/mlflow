# MLflow Helm Chart

A production-ready Helm chart for deploying [MLflow](https://mlflow.org) on Kubernetes.

## Features

- **MLflow server** with configurable CLI options
- **TLS support** via an existing Kubernetes Secret
- **External Secrets Operator integration** to create the backend store credential Secret from AWS Secrets Manager, GCP Secret Manager, Vault, or any other supported provider
- **Persistent storage** with a PersistentVolumeClaim for SQLite or file-based artifact stores
- **Ingress** for external access
- **Horizontal Pod Autoscaling (HPA)** to automatically scale replicas based on CPU and memory utilization
- **Prometheus metrics** and optional ServiceMonitor for the Prometheus Operator
- **NetworkPolicy** restricting ingress and egress to required ports
- **RBAC** with independent namespace-scoped (`namespace_rbac`) and cluster-scoped (`cluster_rbac`) rules
- **Garbage collection** via an optional CronJob that runs `mlflow gc`

## Prerequisites

- Kubernetes 1.23+
- Helm 3.8+

## Installation

### From GitHub Container Registry (recommended)

Released chart versions are published to GitHub Container Registry as OCI artifacts:

```bash
helm install mlflow oci://ghcr.io/mlflow/charts/mlflow \
  --version <version> \
  --namespace mlflow \
  --create-namespace
```

> These commands need a backend store. Set `mlflow.backendStoreUri` or `mlflow.backendStoreUriFrom`, or the install fails. For a working example, see Quick Start.

Available versions are listed under the [mlflow organization packages](https://github.com/orgs/mlflow/packages).
Each stable MLflow release publishes its chart after the Docker images succeed.
Chart version and `appVersion` both match the MLflow version: chart `X.Y.Z`
defaults to `ghcr.io/mlflow/mlflow:vX.Y.Z-full`. Release candidates do not publish charts.

Release-aligned versions replace the original `0.1.x` chart numbering. Existing
`0.1.x` artifacts remain available, but version constraints pinned to `0.1.x`
must be updated to receive new releases. Check the available versions before installing;
older MLflow releases may not have a corresponding chart.

### From a local checkout

```bash
helm install mlflow ./charts --namespace mlflow --create-namespace
```

With custom values:

```bash
helm install mlflow ./charts \
  --namespace mlflow \
  --create-namespace \
  -f my-values.yaml
```

## Quick Start: Shared Dev Instance

The simplest way to get a shared MLflow instance running on a cluster — no external database or object store required. MLflow stores metadata in SQLite and artifacts on a PersistentVolumeClaim:

```bash
helm install mlflow oci://ghcr.io/mlflow/charts/mlflow \
  --version <version> \
  --namespace mlflow \
  --create-namespace \
  --set storage.enabled=true \
  --set mlflow.backendStoreUri="sqlite:////mlflow/mlflow.db" \
  --set mlflow.artifactsDestination="/mlflow/artifacts"
```

Access the UI via port-forward:

```bash
kubectl port-forward -n mlflow svc/mlflow-mlflow 5000:5000
```

Then open http://localhost:5000 in your browser.

> **Note:** SQLite and local file storage are not suitable for production or high-concurrency use. For production deployments see the [Backend store](#backend-store-metadata-database) and [Artifact store](#artifact-store) sections below.

## Configuration

See [`values.yaml`](./values.yaml) for the full list of configurable parameters.
Common scenarios are described below.

### Backend store (metadata database)

Inline URI (password visible in values — use only for development):

```yaml
mlflow:
  backendStoreUri: "postgresql://user:password@postgres:5432/mlflow"
```

Read from a Kubernetes Secret (recommended for production):

```bash
kubectl create secret generic mlflow-db-secret \
  --from-literal=uri="postgresql://user:password@postgres:5432/mlflow"
```

```yaml
mlflow:
  backendStoreUriFrom:
    secretKeyRef:
      name: mlflow-db-secret
      key: uri
```

### Artifact store

```yaml
mlflow:
  defaultArtifactRoot: "s3://my-bucket/mlflow"
  artifactsDestination: "s3://my-bucket/mlflow"

env:
  - name: AWS_ACCESS_KEY_ID
    valueFrom:
      secretKeyRef:
        name: s3-credentials
        key: access-key-id
  - name: AWS_SECRET_ACCESS_KEY
    valueFrom:
      secretKeyRef:
        name: s3-credentials
        key: secret-access-key
```

### Persistent local storage (SQLite / file store)

```yaml
storage:
  enabled: true
  size: 10Gi

mlflow:
  backendStoreUri: "sqlite:////mlflow/mlflow.db"
  artifactsDestination: "/mlflow/artifacts"
```

### TLS

```bash
kubectl create secret tls mlflow-tls \
  --cert=tls.crt \
  --key=tls.key
```

```yaml
tls:
  enabled: true
  secretName: mlflow-tls
```

### Health probes

The chart configures liveness, readiness, and startup probes against MLflow's
`/health` endpoint (under `server.staticPrefix` when set, and over HTTPS when
`tls.enabled` is true). Timing and thresholds for each probe are configurable;
set `enabled: false` on any of them to omit it from the rendered Deployment.

The startup probe gates liveness and readiness until it succeeds, which is
useful for slow-starting deployments (e.g. an external database or a sidecar
proxy). Increase `timeoutSeconds` if your health endpoint can be slow to
respond under load — the Kubernetes default of 1 second is often too
aggressive for production environments.

```yaml
probes:
  liveness:
    enabled: true
    initialDelaySeconds: 15
    periodSeconds: 20
    timeoutSeconds: 1
    failureThreshold: 3
  readiness:
    enabled: true
    initialDelaySeconds: 5
    periodSeconds: 10
    timeoutSeconds: 1
    failureThreshold: 3
  startup:
    enabled: true
    initialDelaySeconds: 0
    periodSeconds: 10
    timeoutSeconds: 10
    failureThreshold: 30
```

### Ingress

MLflow's host-validation middleware allows `localhost`, private IPs, and Kubernetes Service FQDNs (`*.svc.cluster.local`) by default.
When exposing MLflow through an Ingress with a public hostname, set `allowed_hosts` to include
that hostname, otherwise requests will be rejected with HTTP 403. Setting `allowed_hosts` replaces
the default list, so include any in-cluster hosts needed by garbage collection (the Service FQDN)
or Prometheus `/metrics` scrapes (e.g., private pod IP ranges):

```yaml
server:
  value_options:
    allowed_hosts: "mlflow.example.com,mlflow-mlflow.mlflow.svc.cluster.local:*,10.*"

ingress:
  enabled: true
  className: nginx
  hosts:
    - host: mlflow.example.com
      paths:
        - path: /
          pathType: Prefix
  tls:
    - secretName: mlflow-tls
      hosts:
        - mlflow.example.com
```

### Prometheus metrics

```yaml
metrics:
  enabled: true
  path: /metrics

serviceMonitor:
  enabled: true
```

### Autoscaling

Automatically scale MLflow replicas based on CPU and memory utilization. Requires external storage (not SQLite) and resource requests to be configured. This example scales on CPU only:

```yaml
autoscaling:
  enabled: true
  minReplicas: 2
  maxReplicas: 5
  targetCPUUtilizationPercentage: 75
  targetMemoryUtilizationPercentage: null

# Also required:
resources:
  requests:
    cpu: 250m
    memory: 3Gi
  limits:
    cpu: 500m
    memory: 4Gi

mlflow:
  backendStoreUri: "postgresql://user:password@postgres:5432/mlflow"
  defaultArtifactRoot: "s3://my-bucket/mlflow"
```

Memory is a poor scaling signal here. With background jobs on (the default), most of a replica's memory (about 3 GiB when idle) is a fixed baseline from its job processes and doesn't drop when load does, so a memory target keeps extra replicas running after load drops.

### Garbage collection

Periodically remove soft-deleted runs, experiments, and their artifacts:

```yaml
garbageCollection:
  enabled: true
  schedule: "0 2 * * 0" # weekly at 2 AM on Sunday
  olderThan: "30d" # only remove resources soft-deleted for 30+ days
```

### Resource limits

With background jobs on (the default), an idle server with 4 workers uses about 3 GiB of memory, because MLflow starts a job consumer process for each job type. To run in about 1 GiB, set `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` in `env`. This turns off features that run as server jobs, such as online scoring and issue detection.

```yaml
resources:
  requests:
    cpu: 500m
    memory: 3Gi
  limits:
    cpu: 1000m
    memory: 4Gi
```

## Example

See [`example-mlflow-charts.yaml`](./example-mlflow-charts.yaml) for a production-oriented example with a PostgreSQL backend, S3 artifact store, and Secret-based credential injection.

```bash
helm install mlflow ./charts \
  --namespace mlflow \
  --create-namespace \
  -f charts/example-mlflow-charts.yaml
```

## Upgrading

Choose the published MLflow version to deploy:

```bash
helm upgrade mlflow oci://ghcr.io/mlflow/charts/mlflow \
  --version <version> --namespace mlflow -f my-values.yaml
```

From a local checkout:

```bash
helm upgrade mlflow ./charts --namespace mlflow -f my-values.yaml
```

## Uninstalling

```bash
helm uninstall mlflow --namespace mlflow
```

> **Note:** `helm uninstall` does not delete PersistentVolumeClaims. If `storage.enabled=true`, delete the PVC manually after uninstalling:
>
> ```bash
> kubectl delete pvc -n mlflow --all
> ```
