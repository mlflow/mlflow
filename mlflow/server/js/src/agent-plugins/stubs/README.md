# Agent plugin development stubs

From `mlflow/server/js`, start the frontend with:

```bash
REACT_APP_AGENT_PLUGINS_STUB=true yarn start
```

Open these paths on the frontend dev server:

- `/#/agent-plugins`: populated catalog with filtering and pagination.
- `/#/agent-plugins?agentPluginsStub=empty`: empty catalog.
- `/#/agent-plugins?agentPluginsStub=error`: server error.
- `/#/agent-plugins?agentPluginsStub=forbidden`: permission denied.

Edit `dev-stub-data.ts` to change sample plugins.

Stubs are for development only. Restart without the environment variable to disable them.
