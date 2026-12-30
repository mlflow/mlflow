export const createTraceResponseWorker = (): Worker =>
  new Worker(
    // A relative `output.publicPath` would resolve against this worker's own URL, breaking any chunks it loads
    // (e.g. React Refresh in the dev server). 'auto' derives the public path from the worker's location instead.
    /* webpackEntryOptions: { publicPath: 'auto' } */
    new URL('./traceResponse.worker.ts', import.meta.url),
  );
