import type { OpenClawPluginApi } from 'openclaw/plugin-sdk/plugin-entry';
import { startSpan } from '@mlflow/core';
import { createMLflowService } from '../src/service';

type MockSpan = {
  setAttribute: jest.Mock;
  setOutputs: jest.Mock;
  setStatus: jest.Mock;
  setLogLevel: jest.Mock;
  end: jest.Mock;
};

jest.mock('@mlflow/core', () => ({
  init: jest.fn(),
  flushTraces: jest.fn(),
  SpanStatusCode: { ERROR: 'ERROR' },
  startSpan: jest.fn(() => ({
    setAttribute: jest.fn(),
    setOutputs: jest.fn(),
    setStatus: jest.fn(),
    setLogLevel: jest.fn(),
    end: jest.fn(),
  })),
}));

jest.mock('openclaw/plugin-sdk/diagnostic-runtime', () => ({
  onDiagnosticEvent: jest.fn(() => () => undefined),
}));

type Handler = (event: unknown, ctx: unknown) => void;

const PARENT = 'agent:main:main';
const CHILD = 'agent:main:subagent:1f0e';
const OTHER_CHILD = 'agent:main:subagent:2a9c';
const GRANDCHILD = 'agent:main:subagent:3b7d';

function createService(): {
  handlers: Map<string, Handler>;
  service: ReturnType<typeof createMLflowService>;
} {
  const handlers = new Map<string, Handler>();
  const api = {
    on: (name: string, handler: Handler) => handlers.set(name, handler),
  } as unknown as OpenClawPluginApi;
  const service = createMLflowService(api, {
    trackingUri: 'http://localhost:5000',
    experimentId: '0',
  });
  return { handlers, service };
}

type SpanCall = { options: Record<string, unknown>; span: MockSpan };

function spans(): SpanCall[] {
  const mock = startSpan as unknown as jest.Mock;
  return mock.mock.calls.map(([options], i) => ({
    options: options as Record<string, unknown>,
    span: mock.mock.results[i].value as MockSpan,
  }));
}

function subagentSpans(): SpanCall[] {
  return spans().filter(({ options }) => String(options.name).startsWith('subagent_'));
}

function llmSpans(): SpanCall[] {
  return spans().filter(({ options }) => options.name === 'llm_call');
}

function rootSpans(): MockSpan[] {
  return spans()
    .filter(({ options }) => options.name === 'openclaw_agent')
    .map(({ span }) => span);
}

// agent_end finalizes in a microtask, and finalizing awaits the flush.
function settle(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

// Payloads below mirror what OpenClaw passes to `subagent_spawned` and
// `subagent_ended`: the parent session is on the context, the child on the event.
describe('subagent hooks', () => {
  let handlers: Map<string, Handler>;
  let service: ReturnType<typeof createMLflowService>;

  beforeEach(() => {
    jest.clearAllMocks();
    ({ handlers, service } = createService());
    service.registerHooks();
    handlers.get('llm_input')!({ prompt: 'hi' }, { sessionKey: PARENT });
  });

  function spawn(childSessionKey = CHILD, requesterSessionKey = PARENT, mode = 'run'): void {
    handlers.get('subagent_spawned')!(
      {
        runId: 'run-1',
        childSessionKey,
        agentId: 'main',
        label: 'research',
        mode,
        threadRequested: mode === 'session',
      },
      { runId: 'run-1', childSessionKey, requesterSessionKey },
    );
  }

  function end(
    event: Record<string, unknown>,
    childSessionKey = CHILD,
    requesterSessionKey = PARENT,
  ): void {
    handlers.get('subagent_ended')!(
      { targetSessionKey: childSessionKey, targetKind: 'subagent', ...event },
      { runId: 'run-1', childSessionKey, requesterSessionKey },
    );
  }

  it('does not subscribe to the removed subagent_spawning hook', () => {
    expect(handlers.has('subagent_spawning')).toBe(false);
  });

  it('opens a span under the requester trace on spawn', () => {
    spawn();

    const [sub] = subagentSpans();
    expect(sub.options.name).toBe('subagent_research');
    expect(sub.options.inputs).toEqual({
      agent_id: 'main',
      child_session_key: CHILD,
      label: 'research',
    });
    expect(sub.span.end).not.toHaveBeenCalled();
  });

  it('ignores a spawn whose requester has no active trace', () => {
    spawn(CHILD, 'agent:other:main');
    expect(subagentSpans()).toHaveLength(0);
  });

  it('closes the span with the outcome on end', () => {
    spawn();
    end({ reason: 'subagent-complete', outcome: 'ok' });

    const [sub] = subagentSpans();
    expect(sub.span.setOutputs).toHaveBeenCalledWith({
      outcome: 'ok',
      reason: 'subagent-complete',
    });
    expect(sub.span.setStatus).not.toHaveBeenCalled();
    expect(sub.span.end).toHaveBeenCalledTimes(1);
  });

  it('marks the span as failed when the subagent errors', () => {
    spawn();
    end({ reason: 'spawn-failed', outcome: 'error', error: 'Session failed to start' });

    const [sub] = subagentSpans();
    expect(sub.span.setOutputs).toHaveBeenCalledWith({
      outcome: 'error',
      reason: 'spawn-failed',
      error: 'Session failed to start',
    });
    expect(sub.span.setStatus).toHaveBeenCalledWith('ERROR', 'Session failed to start');
    expect(sub.span.end).toHaveBeenCalledTimes(1);
  });

  it('marks a timed-out subagent span as failed without an error message', () => {
    spawn();
    end({ reason: 'subagent-complete', outcome: 'timeout' });

    const [sub] = subagentSpans();
    expect(sub.span.setStatus).toHaveBeenCalledWith('ERROR', 'timeout');
    expect(sub.span.setLogLevel).not.toHaveBeenCalled();
    expect(sub.span.end).toHaveBeenCalledTimes(1);
  });

  it.each(['killed', 'reset', 'deleted', 'unknown'])(
    'flags a %s subagent span as a warning without failing it',
    (outcome) => {
      spawn();
      end({ reason: 'subagent-complete', outcome });

      const [sub] = subagentSpans();
      expect(sub.span.setOutputs).toHaveBeenCalledWith({ outcome, reason: 'subagent-complete' });
      expect(sub.span.setStatus).not.toHaveBeenCalled();
      expect(sub.span.setLogLevel).toHaveBeenCalledWith('WARNING');
      expect(sub.span.end).toHaveBeenCalledTimes(1);
    },
  );

  it('still fails a killed subagent span that reports an error', () => {
    spawn();
    end({ reason: 'subagent-complete', outcome: 'killed', error: 'Aborted by tool' });

    const [sub] = subagentSpans();
    expect(sub.span.setStatus).toHaveBeenCalledWith('ERROR', 'Aborted by tool');
    expect(sub.span.setLogLevel).not.toHaveBeenCalled();
  });

  it('does not flag an ok subagent span', () => {
    spawn();
    end({ reason: 'subagent-complete', outcome: 'ok' });

    expect(subagentSpans()[0].span.setLogLevel).not.toHaveBeenCalled();
  });

  it('tracks concurrent subagents of the same agent separately', () => {
    spawn(CHILD);
    spawn(OTHER_CHILD);
    end({ reason: 'subagent-complete', outcome: 'ok' }, OTHER_CHILD);

    const [first, second] = subagentSpans();
    expect(first.span.end).not.toHaveBeenCalled();
    expect(second.span.end).toHaveBeenCalledTimes(1);
  });

  // A session reset revokes the run's own end event and sends one without a requester.
  function reset(): void {
    handlers.get('subagent_ended')!(
      {
        targetSessionKey: CHILD,
        targetKind: 'subagent',
        reason: 'session-reset',
        outcome: 'reset',
      },
      { childSessionKey: CHILD },
    );
  }

  it('records a reset without a requester during the parent turn', () => {
    spawn();
    reset();

    const [sub] = subagentSpans();
    expect(sub.span.setOutputs).toHaveBeenCalledWith({ outcome: 'reset', reason: 'session-reset' });
    expect(sub.span.end).toHaveBeenCalledTimes(1);
  });

  it('ignores an end event for an unknown subagent', () => {
    spawn();
    end({ reason: 'subagent-complete', outcome: 'ok' }, OTHER_CHILD);
    expect(subagentSpans()[0].span.end).not.toHaveBeenCalled();
  });

  function endTurn(sessionKey = PARENT): void {
    handlers.get('agent_end')!({ success: true, messages: [] }, { sessionKey });
  }

  // Only a started service runs the sweep that would close a waiting trace.
  it('ends the parent trace with the turn when the service is not started', async () => {
    spawn();
    endTurn();
    await settle();

    expect(rootSpans()[0].end).toHaveBeenCalledTimes(1);
  });

  // With `sessions_yield` the parent turn ends while the subagent still runs.
  describe('when the subagent outlives the parent turn', () => {
    const ok = { reason: 'subagent-complete', outcome: 'ok' };

    beforeEach(async () => {
      jest.useFakeTimers({ doNotFake: ['setImmediate', 'queueMicrotask', 'nextTick'] });
      await service.start({ config: {}, logger: { info: jest.fn(), warn: jest.fn() } });
    });

    afterEach(async () => {
      await service.stop?.();
      jest.useRealTimers();
    });

    it('keeps the parent trace open until the subagent ends', async () => {
      spawn();
      endTurn();
      await settle();

      const [root] = rootSpans();
      const [sub] = subagentSpans();
      const [llm] = llmSpans();
      expect(llm.span.end).toHaveBeenCalledTimes(1);
      expect(sub.span.end).not.toHaveBeenCalled();
      expect(root.end).not.toHaveBeenCalled();

      end(ok);
      await settle();

      expect(sub.span.setOutputs).toHaveBeenCalledWith(ok);
      expect(sub.span.end).toHaveBeenCalledTimes(1);
      expect(root.setOutputs).toHaveBeenCalledTimes(1);
      expect(root.end).toHaveBeenCalledTimes(1);
    });

    it('waits for every subagent before ending the parent trace', async () => {
      spawn(CHILD);
      spawn(OTHER_CHILD);
      endTurn();
      await settle();

      end(ok, CHILD);
      await settle();
      const [root] = rootSpans();
      expect(root.end).not.toHaveBeenCalled();

      end(ok, OTHER_CHILD);
      await settle();
      expect(root.end).toHaveBeenCalledTimes(1);
    });

    it('starts a new trace for a turn that begins while the parent waits', async () => {
      spawn();
      endTurn();
      await settle();

      handlers.get('llm_input')!({ prompt: 'next' }, { sessionKey: PARENT });
      const [held, next] = rootSpans();
      const [, nextLlm] = llmSpans();
      expect(next).toBeDefined();
      expect(nextLlm.options.parent).toBe(next);

      end(ok);
      await settle();
      expect(subagentSpans()[0].span.setOutputs).toHaveBeenCalledWith(ok);
      expect(held.end).toHaveBeenCalledTimes(1);
      expect(next.end).not.toHaveBeenCalled();

      endTurn();
      await settle();
      expect(next.end).toHaveBeenCalledTimes(1);
      expect(held.end).toHaveBeenCalledTimes(1);
    });

    it('keeps two waiting turns of one session apart', async () => {
      spawn(CHILD);
      endTurn();
      await settle();
      handlers.get('llm_input')!({ prompt: 'next' }, { sessionKey: PARENT });
      spawn(OTHER_CHILD);
      endTurn();
      await settle();

      const [first, second] = rootSpans();
      const [, otherSub] = subagentSpans();
      expect(otherSub.options.parent).toBe(second);

      end(ok, OTHER_CHILD);
      await settle();
      expect(second.end).toHaveBeenCalledTimes(1);
      expect(first.end).not.toHaveBeenCalled();

      end(ok, CHILD);
      await settle();
      expect(first.end).toHaveBeenCalledTimes(1);
    });

    // OpenClaw reports the end of a `session` subagent only when it is killed.
    it('does not wait for a session subagent', async () => {
      spawn(CHILD, PARENT, 'session');
      endTurn();
      await settle();

      expect(subagentSpans()[0].span.end).toHaveBeenCalledTimes(1);
      expect(rootSpans()[0].end).toHaveBeenCalledTimes(1);
    });

    it('ends the parent trace when only session subagents are left', async () => {
      spawn(CHILD);
      spawn(OTHER_CHILD, PARENT, 'session');
      endTurn();
      await settle();

      end(ok, CHILD);
      await settle();
      const [, session] = subagentSpans();
      expect(session.span.setOutputs).not.toHaveBeenCalled();
      expect(session.span.end).toHaveBeenCalledTimes(1);
      expect(rootSpans()[0].end).toHaveBeenCalledTimes(1);
    });

    it('ends the parent trace with the turn after a reset during the turn', async () => {
      spawn();
      reset();
      endTurn();
      await settle();

      expect(rootSpans()[0].end).toHaveBeenCalledTimes(1);
    });

    it('records a reset of a subagent the parent waits for', async () => {
      spawn();
      endTurn();
      await settle();

      reset();
      await settle();

      const [sub] = subagentSpans();
      expect(sub.span.setOutputs).toHaveBeenCalledWith({
        outcome: 'reset',
        reason: 'session-reset',
      });
      expect(sub.span.setLogLevel).toHaveBeenCalledWith('WARNING');
      expect(rootSpans()[0].end).toHaveBeenCalledTimes(1);
    });

    it('closes the parent trace at the inactivity timeout without failing it', async () => {
      spawn();
      endTurn();
      await settle();

      // The service sweeps every minute and closes traces idle for 5 minutes.
      const [root] = rootSpans();
      const [sub] = subagentSpans();
      jest.advanceTimersByTime(4 * 60 * 1000);
      expect(root.end).not.toHaveBeenCalled();

      jest.advanceTimersByTime(2 * 60 * 1000);
      await settle();
      expect(sub.span.setOutputs).toHaveBeenCalledWith({
        outcome: 'unknown',
        reason: 'no subagent_ended before timeout',
      });
      expect(sub.span.setLogLevel).toHaveBeenCalledWith('WARNING');
      expect(sub.span.end).toHaveBeenCalledTimes(1);
      expect(root.end).toHaveBeenCalledTimes(1);
      expect(root.setStatus).not.toHaveBeenCalled();

      end(ok);
      expect(sub.span.setOutputs).toHaveBeenCalledTimes(1);
    });

    // OpenClaw sends no end event for a `session` subagent, so its span closes
    // the same way as when the parent ends normally.
    it('does not mark a session subagent when the parent trace times out', async () => {
      spawn(CHILD);
      spawn(OTHER_CHILD, PARENT, 'session');
      endTurn();
      await settle();

      jest.advanceTimersByTime(6 * 60 * 1000);
      await settle();
      const [run, session] = subagentSpans();
      expect(run.span.setOutputs).toHaveBeenCalledTimes(1);
      expect(session.span.setOutputs).not.toHaveBeenCalled();
      expect(session.span.setLogLevel).not.toHaveBeenCalled();
      expect(session.span.end).toHaveBeenCalledTimes(1);
    });

    it('does not mark a session subagent when the service stops', async () => {
      spawn(CHILD);
      spawn(OTHER_CHILD, PARENT, 'session');
      endTurn();
      await settle();

      await service.stop?.();
      const [run, session] = subagentSpans();
      expect(run.span.setOutputs).toHaveBeenCalledTimes(1);
      expect(session.span.setOutputs).not.toHaveBeenCalled();
      expect(session.span.setLogLevel).not.toHaveBeenCalled();
      expect(session.span.end).toHaveBeenCalledTimes(1);
    });

    // The subagent's own turn runs under its child session key.
    function childActivity(): void {
      handlers.get('llm_input')!({ prompt: 'work' }, { sessionKey: CHILD });
    }

    it('keeps the parent trace open while the subagent is still active', async () => {
      spawn();
      endTurn();
      await settle();

      const [root] = rootSpans();
      for (let minute = 1; minute <= 7; minute++) {
        jest.advanceTimersByTime(60 * 1000);
        childActivity();
      }
      await settle();
      expect(root.end).not.toHaveBeenCalled();

      end(ok);
      await settle();
      expect(subagentSpans()[0].span.setOutputs).toHaveBeenCalledWith(ok);
      expect(root.end).toHaveBeenCalledTimes(1);
    });

    it('keeps the parent trace open while a nested subagent is still active', async () => {
      spawn();
      endTurn();
      await settle();

      // The subagent spawns its own subagent and yields.
      childActivity();
      spawn(GRANDCHILD, CHILD);
      endTurn(CHILD);
      await settle();

      const [root, childRoot] = rootSpans();
      for (let minute = 1; minute <= 7; minute++) {
        jest.advanceTimersByTime(60 * 1000);
        handlers.get('llm_input')!({ prompt: 'work' }, { sessionKey: GRANDCHILD });
      }
      await settle();
      expect(childRoot.end).not.toHaveBeenCalled();
      expect(root.end).not.toHaveBeenCalled();

      end(ok, GRANDCHILD, CHILD);
      await settle();
      expect(childRoot.end).toHaveBeenCalledTimes(1);
      expect(root.end).not.toHaveBeenCalled();

      end(ok);
      await settle();
      expect(subagentSpans()[0].span.setOutputs).toHaveBeenCalledWith(ok);
      expect(root.end).toHaveBeenCalledTimes(1);
    });

    // OpenClaw sends subagent_ended only after the requester turn that receives
    // the result has ended.
    it('keeps the parent trace open while the requester handles the result', async () => {
      spawn();
      endTurn();
      await settle();

      const [root] = rootSpans();
      for (let minute = 1; minute <= 6; minute++) {
        jest.advanceTimersByTime(60 * 1000);
        childActivity();
      }
      endTurn(CHILD);
      await settle();

      // The follow-up turn starts after the next sweep and runs for five minutes.
      jest.advanceTimersByTime(90 * 1000);
      for (let minute = 1; minute <= 5; minute++) {
        handlers.get('llm_input')!({ prompt: 'result' }, { sessionKey: PARENT });
        jest.advanceTimersByTime(60 * 1000);
      }
      await settle();
      expect(root.end).not.toHaveBeenCalled();

      endTurn();
      end(ok);
      await settle();
      expect(subagentSpans()[0].span.setOutputs).toHaveBeenCalledWith(ok);
      expect(root.end).toHaveBeenCalledTimes(1);
    });

    it('closes the parent trace once the subagent has been idle for the timeout', async () => {
      spawn();
      endTurn();
      await settle();

      const [root] = rootSpans();
      jest.advanceTimersByTime(60 * 1000);
      childActivity();
      jest.advanceTimersByTime(5 * 60 * 1000);
      await settle();
      expect(root.end).not.toHaveBeenCalled();

      jest.advanceTimersByTime(60 * 1000);
      await settle();
      expect(root.end).toHaveBeenCalledTimes(1);
    });

    it('ends the parent trace with the turn after the service stops', async () => {
      await service.stop?.();
      handlers.get('llm_input')!({ prompt: 'next' }, { sessionKey: PARENT });
      spawn();
      endTurn();
      await settle();

      expect(rootSpans()[1].end).toHaveBeenCalledTimes(1);
    });

    it('ends a waiting parent trace on shutdown', async () => {
      spawn();
      endTurn();
      await settle();

      await service.stop?.();
      const [sub] = subagentSpans();
      expect(sub.span.setOutputs).toHaveBeenCalledWith({
        outcome: 'unknown',
        reason: 'no subagent_ended before shutdown',
      });
      expect(sub.span.end).toHaveBeenCalledTimes(1);
      expect(rootSpans()[0].end).toHaveBeenCalledTimes(1);
    });
  });
});
