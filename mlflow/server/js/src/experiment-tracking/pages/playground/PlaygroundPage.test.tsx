import { jest, describe, it, expect, beforeEach } from '@jest/globals';
import { fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react';
import userEventGlobal, { PointerEventsCheckLevel } from '@testing-library/user-event';
import React from 'react';
import { IntlProvider } from 'react-intl';
import { DesignSystemProvider } from '@databricks/design-system';
import { useGetTracesById } from '@databricks/web-shared/model-trace-explorer';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { testRoute, TestRouter } from '../../../common/utils/RoutingTestUtils';
import { GatewayApi } from '../../../gateway/api';
import { RegisteredPromptsApi } from '../prompts/api';
import { PlaygroundApi } from './api';
import PlaygroundPage from './PlaygroundPage';
import { useChatCompletionMutation } from './hooks/useChatCompletionMutation';
import { buildPlaygroundPrefillFromTrace } from './traceToPlayground';
import { BLANK_JSON_SCHEMA } from './utils';

// The trace fetch and prefill mapping have their own unit tests (traceToPlayground.test.ts);
// mock them here so the page-level tests can drive the "opened from a trace" flows directly.
jest.mock('./traceToPlayground', () => ({
  buildPlaygroundPrefillFromTrace: jest.fn(),
}));
jest.mock('@databricks/web-shared/model-trace-explorer', () => ({
  ...jest.requireActual<typeof import('@databricks/web-shared/model-trace-explorer')>(
    '@databricks/web-shared/model-trace-explorer',
  ),
  useGetTracesById: jest.fn(() => ({ data: [], isFetching: false, isLoading: false })),
}));

// Monaco does not render in jsdom; stand the editor in with a labelled textarea.
jest.mock('../experiment-evaluation-datasets-v2/components/LazyJsonRecordEditor', () => ({
  LazyJsonRecordEditor: ({
    ariaLabel,
    value,
    onChange,
    errorMessage,
  }: {
    ariaLabel: string;
    value: string;
    onChange: (next: string) => void;
    errorMessage?: string;
  }) => (
    <div>
      <textarea aria-label={ariaLabel} value={value} onChange={(event) => onChange(event.target.value)} />
      {errorMessage ? <div role="alert">{errorMessage}</div> : null}
    </div>
  ),
}));

// eslint-disable-next-line no-restricted-syntax -- TODO(FEINF-4392)
jest.setTimeout(30000);

// Drawer + DialogCombobox use Radix overlays that cover their triggers; disable userEvent's
// pointer-events check so clicks register through them.
const userEvent = userEventGlobal.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });

const openSettingsDrawer = () => userEvent.click(screen.getByRole('button', { name: /open model parameters/i }));
const openVariablesDrawer = () => userEvent.click(screen.getByRole('button', { name: /open variable values/i }));

// Drawers are focus-trapping Radix dialogs — Submit isn't reachable until the drawer is closed.
const closeDrawer = () => userEvent.keyboard('{Escape}');

// Tool-call arguments and JSON-format responses render through GenAIMarkdownRenderer's
// CodeSnippet, which splits tokens across spans and prepends a line number to each line.
// Collapse a <pre>'s text to just its JSON payload (drop the leading per-line digits and
// all whitespace) so we can compare against an expected JSON string structurally.
const normalizeCodeBlock = (text: string | null): string =>
  (text ?? '')
    .split('\n')
    .map((line) => line.replace(/^\d+/, ''))
    .join('')
    .replace(/\s+/g, '');

// Returns the <pre> code block whose normalized JSON payload equals the expected
// (whitespace-insensitive) JSON, or undefined when none matches.
const findJsonCodeBlock = (expectedJson: string): HTMLPreElement | undefined => {
  const want = expectedJson.replace(/\s+/g, '');
  return Array.from(document.querySelectorAll('pre')).find((pre) => normalizeCodeBlock(pre.textContent) === want) as
    | HTMLPreElement
    | undefined;
};

jest.mock('../../components/EndpointSelector', () => ({
  EndpointSelector: ({
    currentEndpointName,
    onEndpointSelect,
  }: {
    currentEndpointName?: string;
    onEndpointSelect: (name: string) => void;
  }) => (
    <input
      data-testid="endpoint-selector-test-input"
      value={currentEndpointName ?? ''}
      onChange={(event) => onEndpointSelect(event.target.value)}
    />
  ),
}));

const renderPlayground = (initialEntry = '/') => {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<PlaygroundPage />, {
    wrapper: ({ children }) => (
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <QueryClientProvider client={queryClient}>
            <TestRouter
              routes={[testRoute(<>{children}</>, '/'), testRoute(<div />, '*')]}
              initialEntries={[initialEntry]}
            />
          </QueryClientProvider>
        </DesignSystemProvider>
      </IntlProvider>
    ),
  });
};

describe('PlaygroundPage', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.spyOn(GatewayApi, 'listEndpoints').mockResolvedValue({
      endpoints: [
        {
          endpoint_id: 'ep-1',
          name: 'my-endpoint',
          model_mappings: [],
          created_at: 1700000000000,
          last_updated_at: 1700000000000,
        },
      ],
    });
    // PromptRegistryPicker mounts inside the page (Modal hidden by default).
    // Stub the registered-prompts list so the underlying hook doesn't hit the network.
    jest.spyOn(RegisteredPromptsApi, 'listRegisteredPrompts').mockResolvedValue({
      registered_models: [],
    });
  });

  it('renders a single empty user composer by default', async () => {
    renderPlayground();

    await screen.findByTestId('endpoint-selector-test-input');

    expect(screen.getByPlaceholderText('Type a message')).toHaveValue('');
    expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /clear conversation/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /load prompt/i })).toBeInTheDocument();
  });

  it('preselects the endpoint named in the URL and submits against it', async () => {
    const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    });

    renderPlayground('/?endpoint=my-endpoint');

    expect(await screen.findByTestId('endpoint-selector-test-input')).toHaveValue('my-endpoint');

    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello there');
    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(chatCompletionSpy).toHaveBeenCalledWith(expect.objectContaining({ model: 'my-endpoint' }));
    });
  });

  it('keeps Submit disabled until both an endpoint and a non-empty message are present', async () => {
    renderPlayground();

    await screen.findByTestId('endpoint-selector-test-input');

    const submit = screen.getByRole('button', { name: /submit/i });
    expect(submit).toBeDisabled();

    const textarea = screen.getByPlaceholderText('Type a message');
    await userEvent.type(textarea, 'Hello there');

    // Endpoint is still empty, so submit stays disabled.
    expect(submit).toBeDisabled();
  });

  it('keeps Submit disabled while any message textbox is empty', async () => {
    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    // The Submit button is re-queried each time because the HoverCard wrapper
    // unmounts when there are no blockers, swapping the DOM node identity.
    expect(screen.getByRole('button', { name: /submit/i })).toBeEnabled();

    // Add a second message and leave it empty — Submit should disable again.
    await userEvent.click(screen.getByRole('button', { name: /add message/i }));
    expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();
  });

  it('keeps Submit disabled while a template variable is unfilled, then enables once provided', async () => {
    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    // fireEvent.change avoids userEvent's `{{`-escaping rules for braces.
    fireEvent.change(screen.getByPlaceholderText('Type a message'), { target: { value: 'Hi {{ name }}' } });

    expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();

    await openVariablesDrawer();
    await userEvent.type(await screen.findByLabelText('name'), 'Alice');
    await closeDrawer();

    expect(screen.getByRole('button', { name: /submit/i })).toBeEnabled();
  });

  it('keeps Submit disabled when a tool is added but its function name is empty', async () => {
    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    expect(screen.getByRole('button', { name: /submit/i })).toBeEnabled();

    // Adding a tool leaves its function name empty, which blocks submission.
    await openSettingsDrawer();
    await userEvent.click(screen.getByRole('button', { name: 'Add tools' }));
    await closeDrawer();

    expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();
  });

  it('keeps Submit disabled when a tool parameters schema is not a JSON object', async () => {
    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    await openSettingsDrawer();
    await userEvent.click(screen.getByRole('button', { name: 'Add tools' }));
    fireEvent.change(screen.getByLabelText('Function name'), { target: { value: 'echo' } });
    fireEvent.change(screen.getByLabelText('Tool 1 parameters'), { target: { value: '[]' } });
    await closeDrawer();

    expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();
  });

  it('keeps Submit disabled when response_format is json_schema and the value is not a JSON object', async () => {
    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    await openSettingsDrawer();
    await userEvent.click(screen.getByRole('radio', { name: 'JSON schema' }));
    fireEvent.change(screen.getByLabelText('Schema'), { target: { value: '42' } });
    await closeDrawer();

    expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();
  });

  it('forwards typed sampling parameters into the chat completion request', async () => {
    const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');

    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello there');

    await openSettingsDrawer();
    await userEvent.type(screen.getByLabelText('Temperature'), '1.5');

    await closeDrawer();
    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(chatCompletionSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          model: 'my-endpoint',
          temperature: 1.5,
          messages: [{ role: 'user', content: 'Hello there' }],
        }),
      );
    });
  });

  it('forwards advanced sampling params, stop sequences, tool_choice and response_format', async () => {
    const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello there');

    await openSettingsDrawer();

    // Reveal and fill the advanced sampling block.
    await userEvent.click(screen.getByRole('button', { name: /advanced/i }));
    await userEvent.type(screen.getByLabelText('Top K'), '40');
    await userEvent.type(screen.getByLabelText('Presence penalty'), '0.5');
    await userEvent.type(screen.getByLabelText('Frequency penalty'), '0.5');
    fireEvent.change(screen.getByLabelText('Stop sequences'), { target: { value: 'STOP\nFIN' } });

    // Add a tool, switch tool_choice to required and supply a name + parameters schema.
    await userEvent.click(screen.getByRole('button', { name: 'Add tools' }));
    await userEvent.click(screen.getByRole('radio', { name: 'Required' }));
    fireEvent.change(screen.getByLabelText('Function name'), { target: { value: 'echo' } });
    fireEvent.change(screen.getByLabelText('Tool 1 parameters'), {
      target: { value: '{"type":"object","properties":{}}' },
    });

    // Switch response format to json_object.
    await userEvent.click(screen.getByRole('radio', { name: 'JSON' }));

    await closeDrawer();
    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(chatCompletionSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          model: 'my-endpoint',
          messages: [{ role: 'user', content: 'Hello there' }],
          top_k: 40,
          presence_penalty: 0.5,
          frequency_penalty: 0.5,
          stop: ['STOP', 'FIN'],
          tools: [{ type: 'function', function: { name: 'echo', parameters: { type: 'object', properties: {} } } }],
          tool_choice: 'required',
          response_format: { type: 'json_object' },
        }),
      );
    });
  });

  it('wraps json_schema response_format in the OpenAI envelope on submit', async () => {
    const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello there');

    await openSettingsDrawer();
    await userEvent.click(screen.getByRole('radio', { name: 'JSON schema' }));
    fireEvent.change(screen.getByLabelText('Schema'), {
      target: { value: '{"type":"object","properties":{"x":{"type":"string"}}}' },
    });
    await closeDrawer();
    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(chatCompletionSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          response_format: {
            type: 'json_schema',
            json_schema: {
              name: 'response_schema',
              schema: { type: 'object', properties: { x: { type: 'string' } } },
              strict: true,
            },
          },
        }),
      );
    });
  });

  it('omits tools and tool_choice when the tools are removed, even after tool text was typed', async () => {
    const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello there');

    // Add a tool and fill its name, then remove it with the trash icon.
    await openSettingsDrawer();
    await userEvent.click(screen.getByRole('button', { name: 'Add tools' }));
    fireEvent.change(screen.getByLabelText('Function name'), { target: { value: 'echo' } });
    await userEvent.click(screen.getByRole('button', { name: 'Remove tool 1' }));

    await closeDrawer();
    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(chatCompletionSpy).toHaveBeenCalled();
    });
    expect(chatCompletionSpy).toHaveBeenCalledWith(expect.not.objectContaining({ tools: expect.anything() }));
    expect(chatCompletionSpy).toHaveBeenCalledWith(expect.not.objectContaining({ tool_choice: expect.anything() }));
  });

  it('substitutes typed variable values into the request body and leaves the template intact', async () => {
    const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');

    // Set the user message to a template — fireEvent.change avoids userEvent's
    // `{{`-escaping rules for braces.
    const template = 'Summarize: {{ text }}';
    fireEvent.change(screen.getByPlaceholderText('Type a message'), { target: { value: template } });

    // The Variables drawer now renders an input for the detected variable.
    await openVariablesDrawer();
    const variableInput = await screen.findByLabelText('text');
    await userEvent.type(variableInput, 'Hello world');

    await closeDrawer();
    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(chatCompletionSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          model: 'my-endpoint',
          messages: [{ role: 'user', content: 'Summarize: Hello world' }],
        }),
      );
    });

    // The template in the user composer is preserved (un-substituted). After a
    // successful submit the multi-turn flow appends a fresh empty composer, so
    // we query by index — the first textarea is the original turn.
    await waitFor(() => {
      expect(screen.getAllByPlaceholderText('Type a message')[0]).toHaveValue(template);
    });
  });

  const stubPromptVersion = (
    promptName: string,
    type: 'chat' | 'text',
    text: string,
    extras: { modelConfig?: Record<string, unknown>; responseFormat?: string } = {},
  ) => {
    jest.spyOn(RegisteredPromptsApi, 'listRegisteredPrompts').mockResolvedValue({
      registered_models: [{ name: promptName } as any],
    });
    const tags: { key: string; value: string }[] = [
      { key: '_mlflow_prompt_type', value: type },
      { key: 'mlflow.prompt.text', value: text },
    ];
    if (extras.modelConfig !== undefined) {
      tags.push({ key: '_mlflow_prompt_model_config', value: JSON.stringify(extras.modelConfig) });
    }
    if (extras.responseFormat !== undefined) {
      tags.push({ key: '_mlflow_prompt_response_format', value: extras.responseFormat });
    }
    jest
      .spyOn(RegisteredPromptsApi, 'getPromptDetails')
      .mockResolvedValue({ registered_model: { name: promptName } as any });
    jest.spyOn(RegisteredPromptsApi, 'getPromptVersions').mockResolvedValue({
      model_versions: [{ name: promptName, version: '1', tags } as any],
    });
  };

  const openRegistryAndLoad = async (promptName: string) => {
    await userEvent.click(screen.getByRole('button', { name: /load prompt/i }));
    await userEvent.click(await screen.findByRole('combobox', { name: /prompt/i }));
    await userEvent.click(await screen.findByText(promptName));
    await userEvent.click(await screen.findByRole('combobox', { name: /version/i }));
    await userEvent.click(await screen.findByText('v1'));
    await userEvent.click(screen.getByRole('button', { name: /^load$/i }));
  };

  it('resets and applies settings as a unit when the loaded version carries stored config', async () => {
    const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    });
    stubPromptVersion('cfg-prompt', 'chat', JSON.stringify([{ role: 'user', content: 'Hi' }]), {
      modelConfig: { top_p: 0.5 },
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');

    // Pre-fill a temperature that must be wiped out by the load (replace-as-unit).
    await openSettingsDrawer();
    await userEvent.type(screen.getByLabelText('Temperature'), '0.1');
    await closeDrawer();

    await openRegistryAndLoad('cfg-prompt');

    await waitFor(() => {
      expect(screen.getByText(/Loaded cfg-prompt v1 with settings/i)).toBeInTheDocument();
    });

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(chatCompletionSpy).toHaveBeenCalled();
    });
    expect(chatCompletionSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        model: 'my-endpoint',
        top_p: 0.5,
        messages: [{ role: 'user', content: 'Hi' }],
      }),
    );
    expect(chatCompletionSpy).toHaveBeenCalledWith(expect.not.objectContaining({ temperature: expect.anything() }));
  });

  it('leaves existing playground settings untouched when the loaded version has no stored settings', async () => {
    const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    });
    stubPromptVersion('plain-prompt', 'text', 'Plain text');

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');

    await openSettingsDrawer();
    await userEvent.type(screen.getByLabelText('Temperature'), '0.1');
    await closeDrawer();

    await openRegistryAndLoad('plain-prompt');

    await waitFor(() => {
      expect(screen.getByText(/Loaded plain-prompt v1$/i)).toBeInTheDocument();
    });
    expect(screen.queryByText(/with settings/i)).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(chatCompletionSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          model: 'my-endpoint',
          temperature: 0.1,
        }),
      );
    });
  });

  it('never auto-sets the endpoint from the loaded version provider/model_name', async () => {
    stubPromptVersion('cfg-prompt', 'chat', JSON.stringify([{ role: 'user', content: 'Hi' }]), {
      modelConfig: { provider: 'openai', model_name: 'gpt-4' },
    });

    renderPlayground();

    await openRegistryAndLoad('cfg-prompt');

    await waitFor(() => {
      expect(screen.getByText(/Loaded cfg-prompt v1 with settings/i)).toBeInTheDocument();
    });
    expect(screen.getByTestId('endpoint-selector-test-input')).toHaveValue('');
    expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();
  });

  it('surfaces the upstream message and HTTP status when chat completion rejects', async () => {
    jest
      .spyOn(PlaygroundApi, 'chatCompletion')
      .mockRejectedValue(Object.assign(new Error('Gemini rejected schema: foo'), { status: 400 }));

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(screen.getByText('Chat completion failed')).toBeInTheDocument();
    });
    expect(screen.getByText('HTTP 400 — Gemini rejected schema: foo')).toBeInTheDocument();
  });

  it('appends the assistant reply as a read-only Markdown card and a fresh user composer on success', async () => {
    jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: '**Hi back!**' }, finish_reason: 'stop' }],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    // The assistant reply renders as Markdown (the `**Hi back!**` source emits a <strong>).
    await waitFor(() => {
      expect(screen.getByText('Hi back!').tagName.toLowerCase()).toBe('strong');
    });

    // A fresh empty composer is appended (there are now 2 user textareas: the original + the new draft).
    const composers = screen.getAllByPlaceholderText('Type a message');
    expect(composers).toHaveLength(2);
    expect(composers[0]).toHaveValue('Hello');
    expect(composers[1]).toHaveValue('');

    // Submit is disabled again because the new composer is empty.
    expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();

    // Clear conversation is now enabled because the conversation is non-empty.
    expect(screen.getByRole('button', { name: /clear conversation/i })).toBeEnabled();
  });

  it('renders tool calls without showing the empty text fallback', async () => {
    jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: null,
            tool_calls: [
              {
                id: 'call_1',
                type: 'function',
                function: { name: 'get_weather', arguments: '{"city":"San Francisco"}' },
              },
            ],
          },
          finish_reason: 'tool_calls',
        },
      ],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Weather?');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(screen.getByText('get_weather').tagName.toLowerCase()).toBe('strong');
    });

    // Exactly one tool-call card holds the bold header + args as a JSON code block; no text card.
    const toolCards = screen.getAllByTestId('mlflow.playground.assistant.tool_call_card');
    expect(toolCards).toHaveLength(1);
    expect(screen.queryByTestId('mlflow.playground.assistant.text_card')).not.toBeInTheDocument();
    expect(toolCards[0]).toContainElement(screen.getByText('get_weather'));
    // Arguments render inside a CodeSnippet <pre> whose JSON payload matches verbatim.
    const weatherArgs = findJsonCodeBlock('{"city":"San Francisco"}');
    expect(weatherArgs).toBeDefined();
    expect(toolCards[0]).toContainElement(weatherArgs!);
    // The JSON code block exposes a copy button.
    expect(toolCards[0].querySelector('[data-testid="mlflow.playground.json_code_block"] button')).toBeInTheDocument();
    expect(screen.queryByText('Tools — get_weather')).not.toBeInTheDocument();
    expect(screen.queryByText('(no text content)')).not.toBeInTheDocument();
  });

  it('renders assistant text together with tool calls', async () => {
    jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: 'Checking the weather.',
            tool_calls: [
              {
                id: 'call_1',
                type: 'function',
                function: { name: 'get_weather', arguments: '{"city":"San Francisco"}' },
              },
            ],
          },
          finish_reason: 'tool_calls',
        },
      ],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Weather?');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(screen.getByText('Checking the weather.')).toBeInTheDocument();
    });
    expect(screen.getByText('get_weather').tagName.toLowerCase()).toBe('strong');
    const weatherArgs = findJsonCodeBlock('{"city":"San Francisco"}');
    expect(weatherArgs).toBeDefined();

    // Assistant text gets its own first card, separate from the tool-call card.
    const textCard = screen.getByTestId('mlflow.playground.assistant.text_card');
    const toolCard = screen.getByTestId('mlflow.playground.assistant.tool_call_card');
    expect(textCard).toContainElement(screen.getByText('Checking the weather.'));
    expect(textCard).not.toBe(toolCard);
    expect(textCard).not.toContainElement(screen.getByText('get_weather'));
    expect(toolCard).toContainElement(screen.getByText('get_weather'));
    expect(toolCard).toContainElement(weatherArgs!);
  });

  it('renders tool names as bold body headers with token usage footer unchanged', async () => {
    jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: null,
            tool_calls: [
              {
                id: 'call_1',
                type: 'function',
                function: {
                  name: 'search_jobs',
                  arguments: '{"currency":"USD","minimum_salary":4000,"maximum_salary":6000,"pay_period":"MONTH"}',
                },
              },
            ],
          },
          finish_reason: 'tool_calls',
        },
      ],
      usage: { prompt_tokens: 340, completion_tokens: 40, total_tokens: 380 },
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Find jobs');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(screen.getByText('Tokens — input: 340, output: 40, total: 380')).toBeInTheDocument();
    });
    expect(screen.getByText('search_jobs').tagName.toLowerCase()).toBe('strong');
    // Arguments render verbatim inside a JSON code block (whitespace-insensitive match).
    const jobArgs = findJsonCodeBlock(
      '{"currency":"USD","minimum_salary":4000,"maximum_salary":6000,"pay_period":"MONTH"}',
    );
    expect(jobArgs).toBeDefined();

    // The token usage footer renders exactly once and lives outside (below) the cards.
    const footer = screen.getByText('Tokens — input: 340, output: 40, total: 380');
    expect(screen.getAllByText(/^Tokens —/)).toHaveLength(1);
    const toolCard = screen.getByTestId('mlflow.playground.assistant.tool_call_card');
    expect(toolCard).not.toContainElement(footer);
    expect(toolCard).toContainElement(jobArgs!);
    expect(screen.queryByTestId('mlflow.playground.assistant.text_card')).not.toBeInTheDocument();
  });

  it('renders multiple tool calls in one assistant response', async () => {
    jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: null,
            tool_calls: [
              {
                id: 'call_1',
                type: 'function',
                function: { name: 'get_weather', arguments: '{"city":"San Francisco"}' },
              },
              {
                id: 'call_2',
                type: 'function',
                function: { name: 'get_time', arguments: '{"timezone": "America/Los_Angeles"}' },
              },
            ],
          },
          finish_reason: 'tool_calls',
        },
      ],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Weather and time?');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(screen.getByText('get_weather').tagName.toLowerCase()).toBe('strong');
    });
    expect(screen.getByText('get_time').tagName.toLowerCase()).toBe('strong');

    // Each named tool call renders as its own sibling grey card.
    const toolCards = screen.getAllByTestId('mlflow.playground.assistant.tool_call_card');
    expect(toolCards).toHaveLength(2);
    // No leading text card when the assistant returned no content.
    expect(screen.queryByTestId('mlflow.playground.assistant.text_card')).not.toBeInTheDocument();

    // Each call's arguments render as their own JSON code block (whitespace-insensitive match).
    const weatherArgs = findJsonCodeBlock('{"city":"San Francisco"}');
    const timeArgs = findJsonCodeBlock('{"timezone":"America/Los_Angeles"}');
    expect(weatherArgs).toBeDefined();
    expect(timeArgs).toBeDefined();

    // get_weather's header + args live in one card; get_time's in a different card.
    const weatherCard = toolCards.find((card) => card.contains(screen.getByText('get_weather')));
    const timeCard = toolCards.find((card) => card.contains(screen.getByText('get_time')));
    expect(weatherCard).toBeDefined();
    expect(timeCard).toBeDefined();
    expect(weatherCard).not.toBe(timeCard);
    expect(weatherCard).toContainElement(weatherArgs!);
    expect(weatherCard).not.toContainElement(timeArgs!);
    expect(timeCard).toContainElement(timeArgs!);
    expect(timeCard).not.toContainElement(weatherArgs!);

    expect(screen.queryByText('Tools — get_weather, get_time')).not.toBeInTheDocument();
  });

  it('renders the assistant reply as a JSON code block when response format is JSON', async () => {
    jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [
        {
          index: 0,
          message: { role: 'assistant', content: '{"user_name":"a_b","score":42}' },
          finish_reason: 'stop',
        },
      ],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Give me JSON');

    await openSettingsDrawer();
    await userEvent.click(screen.getByRole('radio', { name: 'JSON' }));
    await closeDrawer();
    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    // The reply renders inside the text card as a JSON code block (CodeSnippet <pre>),
    // pretty-printed and verbatim — not as a markdown paragraph where `a_b` would italicize.
    await waitFor(() => {
      expect(findJsonCodeBlock('{"user_name":"a_b","score":42}')).toBeDefined();
    });
    const textCard = screen.getByTestId('mlflow.playground.assistant.text_card');
    expect(textCard).toContainElement(findJsonCodeBlock('{"user_name":"a_b","score":42}')!);
  });

  it('renders the assistant reply as a JSON code block when response format is JSON schema', async () => {
    jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [
        {
          index: 0,
          message: { role: 'assistant', content: '{"title":"hello_world"}' },
          finish_reason: 'stop',
        },
      ],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Give me JSON');

    await openSettingsDrawer();
    await userEvent.click(screen.getByRole('radio', { name: 'JSON schema' }));
    fireEvent.change(screen.getByLabelText('Schema'), {
      target: { value: '{"type":"object","properties":{"title":{"type":"string"}}}' },
    });
    await closeDrawer();
    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(findJsonCodeBlock('{"title":"hello_world"}')).toBeDefined();
    });
    const textCard = screen.getByTestId('mlflow.playground.assistant.text_card');
    expect(textCard).toContainElement(findJsonCodeBlock('{"title":"hello_world"}')!);
  });

  it('does not reformat a plain-text reply as JSON when no response format is set', async () => {
    jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [
        {
          index: 0,
          message: { role: 'assistant', content: '{"user_name":"a_b"}' },
          finish_reason: 'stop',
        },
      ],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    // Without a response format the content stays a markdown paragraph (no code block).
    await waitFor(() => {
      expect(screen.getByTestId('mlflow.playground.assistant.text_card')).toBeInTheDocument();
    });
    expect(findJsonCodeBlock('{"user_name":"a_b"}')).toBeUndefined();
  });

  it('runs the tool loop: tool-call reply gets result inputs, then the final response arrives', async () => {
    const chatCompletionSpy = jest
      .spyOn(PlaygroundApi, 'chatCompletion')
      .mockResolvedValueOnce({
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              content: null,
              tool_calls: [
                {
                  id: 'call_1',
                  type: 'function',
                  function: { name: 'get_weather', arguments: '{"city":"SF"}' },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      })
      .mockResolvedValueOnce({
        choices: [
          { index: 0, message: { role: 'assistant', content: 'It is 20C and sunny in SF.' }, finish_reason: 'stop' },
        ],
      });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Weather?');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(screen.getByText('get_weather').tagName.toLowerCase()).toBe('strong');
    });

    // The tool-call reply appends an editable tool-result input (not a plain user composer),
    // labeled with the tool it answers.
    expect(screen.getByText(/tool result — get_weather/i)).toBeInTheDocument();
    expect(screen.getAllByPlaceholderText('Type a message')).toHaveLength(1);

    await userEvent.type(screen.getByPlaceholderText('Enter the tool result'), '20C and sunny');
    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(chatCompletionSpy).toHaveBeenCalledTimes(2);
    });
    // The follow-up forwards the full tool exchange so the model can produce the final response.
    expect(chatCompletionSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({
        messages: [
          { role: 'user', content: 'Weather?' },
          {
            role: 'assistant',
            content: '',
            tool_calls: [
              { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"SF"}' } },
            ],
          },
          { role: 'tool', content: '20C and sunny', tool_call_id: 'call_1' },
        ],
      }),
    );

    // The final response renders, followed by a fresh user composer for the next turn.
    expect(await screen.findByText('It is 20C and sunny in SF.')).toBeInTheDocument();
    expect(screen.getAllByPlaceholderText('Type a message')).toHaveLength(2);
  });

  it('renders the empty text fallback when assistant returns no content or tool calls', async () => {
    jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: '' }, finish_reason: 'stop' }],
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(screen.getByText('(no text content)')).toBeInTheDocument();
    });
  });

  it('sends the full conversation history on the follow-up submit, stripping per-turn usage', async () => {
    const chatCompletionSpy = jest
      .spyOn(PlaygroundApi, 'chatCompletion')
      .mockResolvedValueOnce({
        choices: [{ index: 0, message: { role: 'assistant', content: 'Sure!' }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 4, completion_tokens: 1, total_tokens: 5 },
      })
      .mockResolvedValueOnce({
        choices: [{ index: 0, message: { role: 'assistant', content: 'More details.' }, finish_reason: 'stop' }],
      });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(screen.getByText('Sure!')).toBeInTheDocument();
    });

    // Type into the freshly appended composer and submit again.
    const composers = screen.getAllByPlaceholderText('Type a message');
    await userEvent.type(composers[1], 'Tell me more');
    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(chatCompletionSpy).toHaveBeenCalledTimes(2);
    });

    // Second call carries user1 + assistant1 + user2, and the assistant entry is
    // stripped to {role, content} — no `usage` leaks over the wire.
    expect(chatCompletionSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({
        messages: [
          { role: 'user', content: 'Hello' },
          { role: 'assistant', content: 'Sure!' },
          { role: 'user', content: 'Tell me more' },
        ],
      }),
    );
  });

  it('renders the per-turn token usage hint inside the assistant card', async () => {
    jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: 'Greeting!' }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
    });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hi');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(screen.getByText(/input: 5/)).toBeInTheDocument();
    });
    expect(screen.getByText(/output: 3/)).toBeInTheDocument();
    expect(screen.getByText(/total: 8/)).toBeInTheDocument();
  });

  it('clears the conversation back to a single empty composer and drops any prior error', async () => {
    jest
      .spyOn(PlaygroundApi, 'chatCompletion')
      .mockRejectedValue(Object.assign(new Error('Gemini rejected schema: foo'), { status: 400 }));

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    await userEvent.click(screen.getByRole('button', { name: /submit/i }));

    await waitFor(() => {
      expect(screen.getByText('Chat completion failed')).toBeInTheDocument();
    });

    await userEvent.click(screen.getByRole('button', { name: /clear conversation/i }));

    expect(screen.getAllByPlaceholderText('Type a message')).toHaveLength(1);
    expect(screen.getByPlaceholderText('Type a message')).toHaveValue('');
    expect(screen.queryByText('Chat completion failed')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /clear conversation/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();
  });

  it('chains subsequent saves onto the freshly created prompt after a brand-new save', async () => {
    jest.spyOn(RegisteredPromptsApi, 'createRegisteredPrompt').mockResolvedValue({});
    jest
      .spyOn(RegisteredPromptsApi, 'createRegisteredPromptVersion')
      .mockResolvedValue({ model_version: { version: '1' } as any });

    renderPlayground();

    const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
    await userEvent.type(endpointInput, 'my-endpoint');
    await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hello');

    // First save: nothing is loaded, so the drawer creates a brand-new prompt and
    // requires a name (no destination toggle is shown yet).
    await userEvent.click(screen.getByRole('button', { name: /save prompt/i }));
    expect(screen.queryByText(/new version of/i)).not.toBeInTheDocument();
    await userEvent.type(await screen.findByPlaceholderText(/provide a unique prompt name/i), 'fresh');
    await userEvent.click(screen.getByRole('button', { name: /save version/i }));

    // The success toast confirms the new version, and handleSaved records it as the
    // loaded prompt.
    await waitFor(() => {
      expect(screen.getByText(/Saved fresh v1 to the registry/i)).toBeInTheDocument();
    });
    expect(RegisteredPromptsApi.createRegisteredPrompt).toHaveBeenCalledWith('fresh', []);

    // Reopening the drawer now defaults to appending a new version of `fresh`
    // rather than creating another brand-new prompt.
    await userEvent.click(screen.getByRole('button', { name: /save prompt/i }));
    expect(await screen.findByText(/new version of fresh/i)).toBeInTheDocument();
  });

  it('exposes a hook that posts to the chat completions API', async () => {
    const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
      choices: [{ index: 0, message: { role: 'assistant', content: 'Hello back!' }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
    });

    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    );

    const { result } = renderHook(() => useChatCompletionMutation(), { wrapper });

    result.current.mutate({
      model: 'my-endpoint',
      messages: [{ role: 'user', content: 'Hello there' }],
    });

    await waitFor(() => expect(result.current.isSuccess).toBe(true));

    expect(chatCompletionSpy).toHaveBeenCalledWith({
      model: 'my-endpoint',
      messages: [{ role: 'user', content: 'Hello there' }],
    });
    expect(result.current.data?.choices?.[0]?.message?.content).toBe('Hello back!');
  });

  describe('save as trace', () => {
    // Save-as-trace needs the experiment id from the route, so mount the page on the
    // experiment-scoped playground path rather than at '/'.
    const renderPlaygroundWithExperiment = () => {
      const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
      return render(<PlaygroundPage />, {
        wrapper: ({ children }) => (
          <IntlProvider locale="en">
            <DesignSystemProvider>
              <QueryClientProvider client={queryClient}>
                <TestRouter
                  routes={[
                    testRoute(<>{children}</>, '/experiments/:experimentId/playground'),
                    testRoute(<div />, '*'),
                  ]}
                  initialEntries={['/experiments/123/playground']}
                />
              </QueryClientProvider>
            </DesignSystemProvider>
          </IntlProvider>
        ),
      });
    };

    const runCompletion = async () => {
      jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
        choices: [{ index: 0, message: { role: 'assistant', content: 'Hello!' }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 3, completion_tokens: 5, total_tokens: 8 },
      });
      const endpointInput = await screen.findByTestId('endpoint-selector-test-input');
      await userEvent.type(endpointInput, 'my-endpoint');
      await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Hi');
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      await screen.findByText('Hello!');
    };

    it('saves the run as a new trace with the captured input, reply, and usage', async () => {
      const logTraceSpy = jest.spyOn(PlaygroundApi, 'logTrace').mockResolvedValue({ trace_id: 'tr-new' });
      renderPlaygroundWithExperiment();

      // The button only appears once a completion has produced an assistant reply.
      expect(screen.queryByRole('button', { name: /save as trace/i })).not.toBeInTheDocument();
      await runCompletion();

      await userEvent.click(screen.getByRole('button', { name: /save as trace/i }));

      expect(await screen.findByText(/saved as a new trace/i)).toBeInTheDocument();
      expect(logTraceSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          experiment_id: '123',
          model: 'my-endpoint',
          messages: [{ role: 'user', content: 'Hi' }],
          response: { role: 'assistant', content: 'Hello!' },
          usage: { prompt_tokens: 3, completion_tokens: 5, total_tokens: 8 },
        }),
      );
    });

    it('clears the stale success banner and surfaces the error when a re-save fails', async () => {
      jest
        .spyOn(PlaygroundApi, 'logTrace')
        .mockResolvedValueOnce({ trace_id: 'tr-new' })
        .mockRejectedValueOnce(new Error('boom'));
      renderPlaygroundWithExperiment();
      await runCompletion();

      await userEvent.click(screen.getByRole('button', { name: /save as trace/i }));
      expect(await screen.findByText(/saved as a new trace/i)).toBeInTheDocument();

      await userEvent.click(screen.getByRole('button', { name: /save as trace/i }));
      expect(await screen.findByText(/failed to save as trace/i)).toBeInTheDocument();
      // The stale success banner from the first save must not mask the failure.
      expect(screen.queryByText(/saved as a new trace/i)).not.toBeInTheDocument();
      expect(screen.getByText('boom')).toBeInTheDocument();
    });
  });

  describe('trace-driven tool loop', () => {
    const renderPlaygroundFromTrace = () => {
      const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
      return render(<PlaygroundPage />, {
        wrapper: ({ children }) => (
          <IntlProvider locale="en">
            <DesignSystemProvider>
              <QueryClientProvider client={queryClient}>
                <TestRouter
                  routes={[
                    testRoute(<>{children}</>, '/experiments/:experimentId/playground'),
                    testRoute(<div />, '*'),
                  ]}
                  initialEntries={['/experiments/123/playground?traceId=tr-src']}
                />
              </QueryClientProvider>
            </DesignSystemProvider>
          </IntlProvider>
        ),
      });
    };

    it('auto-answers tool calls from the trace and continues to the final response on one submit', async () => {
      jest.mocked(useGetTracesById).mockReturnValue({
        data: [{ info: {}, data: { spans: [] } }],
        isFetching: false,
        isLoading: false,
      } as any);
      jest.mocked(buildPlaygroundPrefillFromTrace).mockReturnValue({
        messages: [
          { role: 'system', content: 'Be concise.' },
          { role: 'user', content: 'Weather in Paris?' },
        ],
        endpointName: 'my-endpoint',
        params: {},
        tools: [{ name: 'get_weather', description: '', params: BLANK_JSON_SCHEMA }],
        // The captured result deliberately contains a `{{ ... }}` token: replayed tool output
        // must be forwarded verbatim, never rewritten by template-variable substitution.
        toolResults: [{ name: 'get_weather', args: '{"city":"Paris"}', result: '{"temp":"20C {{unit}}"}' }],
        toolChoice: 'auto',
        responseFormatType: 'text',
        responseFormatSchemaText: '',
        spanName: 'chat',
      });
      const chatCompletionSpy = jest
        .spyOn(PlaygroundApi, 'chatCompletion')
        .mockResolvedValueOnce({
          choices: [
            {
              index: 0,
              message: {
                role: 'assistant',
                content: null,
                tool_calls: [
                  { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } },
                ],
              },
              finish_reason: 'tool_calls',
            },
          ],
        })
        .mockResolvedValueOnce({
          choices: [
            { index: 0, message: { role: 'assistant', content: 'It is 20C in Paris.' }, finish_reason: 'stop' },
          ],
        });

      renderPlaygroundFromTrace();

      // Prefill shows only the captured input.
      expect(await screen.findByText(/loaded from trace/i)).toBeInTheDocument();
      expect(screen.getByDisplayValue('Weather in Paris?')).toBeInTheDocument();

      await userEvent.click(screen.getByRole('button', { name: /submit/i }));

      // One click: the tool call is answered from the trace's captured execution and the loop
      // continues automatically to the model's final response.
      expect(await screen.findByText('It is 20C in Paris.')).toBeInTheDocument();
      expect(chatCompletionSpy).toHaveBeenCalledTimes(2);
      expect(screen.getByPlaceholderText('Enter the tool result')).toHaveValue('{"temp":"20C {{unit}}"}');
      expect(chatCompletionSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          messages: [
            { role: 'system', content: 'Be concise.' },
            { role: 'user', content: 'Weather in Paris?' },
            {
              role: 'assistant',
              content: '',
              tool_calls: [
                { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } },
              ],
            },
            // Forwarded verbatim — the {{unit}} token is not substituted or blanked.
            { role: 'tool', content: '{"temp":"20C {{unit}}"}', tool_call_id: 'call_1' },
          ],
        }),
      );

      // With a final response present, the run is saveable — and the saved trace captures the
      // full tool exchange plus the source-trace attribution, so the round trip is faithful.
      const logTraceSpy = jest.spyOn(PlaygroundApi, 'logTrace').mockResolvedValue({ trace_id: 'tr-new' });
      await userEvent.click(screen.getByRole('button', { name: /save as trace/i }));
      expect(await screen.findByText(/saved as a new trace/i)).toBeInTheDocument();
      expect(logTraceSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          experiment_id: '123',
          source_trace_id: 'tr-src',
          messages: [
            { role: 'system', content: 'Be concise.' },
            { role: 'user', content: 'Weather in Paris?' },
            {
              role: 'assistant',
              content: '',
              tool_calls: [
                { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } },
              ],
            },
            { role: 'tool', content: '{"temp":"20C {{unit}}"}', tool_call_id: 'call_1' },
          ],
          response: { role: 'assistant', content: 'It is 20C in Paris.' },
        }),
      );
    });

    it('caps automatic tool rounds instead of looping forever', async () => {
      jest.mocked(useGetTracesById).mockReturnValue({
        data: [{ info: {}, data: { spans: [] } }],
        isFetching: false,
        isLoading: false,
      } as any);
      jest.mocked(buildPlaygroundPrefillFromTrace).mockReturnValue({
        messages: [{ role: 'user', content: 'Weather in Paris?' }],
        endpointName: 'my-endpoint',
        params: {},
        tools: [{ name: 'get_weather', description: '', params: BLANK_JSON_SCHEMA }],
        toolResults: [{ name: 'get_weather', args: '{"city":"Paris"}', result: '{"temp":"20C"}' }],
        toolChoice: 'auto',
        responseFormatType: 'text',
        responseFormatSchemaText: '',
        spanName: 'chat',
      });
      // The model requests the same (exactly answerable) tool call on every round and never
      // produces a final response.
      const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              content: null,
              tool_calls: [
                { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });

      renderPlaygroundFromTrace();
      expect(await screen.findByText(/loaded from trace/i)).toBeInTheDocument();

      await userEvent.click(screen.getByRole('button', { name: /submit/i }));

      // 1 user-initiated request + MAX_AUTO_TOOL_ROUNDS automatic continuations, then the loop
      // stops (pre-filled inputs remain for manual review) instead of burning tokens forever.
      await waitFor(() => {
        expect(chatCompletionSpy).toHaveBeenCalledTimes(7);
      });
      expect(chatCompletionSpy).toHaveBeenCalledTimes(7);
      // Still mid-loop: no final response, so the run is not saveable.
      expect(screen.queryByRole('button', { name: /save as trace/i })).not.toBeInTheDocument();
    });

    it('pre-fills a fallback result for changed arguments but stops for user review', async () => {
      jest.mocked(useGetTracesById).mockReturnValue({
        data: [{ info: {}, data: { spans: [] } }],
        isFetching: false,
        isLoading: false,
      } as any);
      jest.mocked(buildPlaygroundPrefillFromTrace).mockReturnValue({
        messages: [{ role: 'user', content: 'Weather in Berlin?' }],
        endpointName: 'my-endpoint',
        params: {},
        tools: [{ name: 'get_weather', description: '', params: BLANK_JSON_SCHEMA }],
        // Captured for Paris — the model will call with Berlin, so this is a stale stand-in.
        toolResults: [{ name: 'get_weather', args: '{"city":"Paris"}', result: '{"temp":"20C"}' }],
        toolChoice: 'auto',
        responseFormatType: 'text',
        responseFormatSchemaText: '',
        spanName: 'chat',
      });
      const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              content: null,
              tool_calls: [
                { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Berlin"}' } },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });

      renderPlaygroundFromTrace();
      expect(await screen.findByText(/loaded from trace/i)).toBeInTheDocument();

      await userEvent.click(screen.getByRole('button', { name: /submit/i }));

      // The fallback result pre-fills the input, but the loop stops for review instead of
      // auto-resubmitting stale output captured for different arguments.
      await waitFor(() => {
        expect(screen.getByPlaceholderText('Enter the tool result')).toHaveValue('{"temp":"20C"}');
      });
      expect(chatCompletionSpy).toHaveBeenCalledTimes(1);
      // Mid-loop there is no final response yet — saving now would persist a broken trace whose
      // "response" is a contentless tool-call request, so the button is not offered.
      expect(screen.queryByRole('button', { name: /save as trace/i })).not.toBeInTheDocument();
    });

    it('disarms the trace context on clear: banner gone and no auto-answers from the old trace', async () => {
      jest.mocked(useGetTracesById).mockReturnValue({
        data: [{ info: {}, data: { spans: [] } }],
        isFetching: false,
        isLoading: false,
      } as any);
      jest.mocked(buildPlaygroundPrefillFromTrace).mockReturnValue({
        messages: [{ role: 'user', content: 'Weather in Paris?' }],
        endpointName: 'my-endpoint',
        params: {},
        tools: [{ name: 'get_weather', description: '', params: BLANK_JSON_SCHEMA }],
        toolResults: [{ name: 'get_weather', args: '{"city":"Paris"}', result: '{"temp":"20C"}' }],
        toolChoice: 'auto',
        responseFormatType: 'text',
        responseFormatSchemaText: '',
        spanName: 'chat',
      });
      // The model requests the exact tool call the discarded trace captured. If clearing left the
      // replay context armed, this would be auto-answered with the old trace's output and the loop
      // would auto-continue; a truly fresh session must instead stop after a single request with an
      // empty editable result input.
      const chatCompletionSpy = jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              content: null,
              tool_calls: [
                { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });

      renderPlaygroundFromTrace();
      expect(await screen.findByText(/loaded from trace/i)).toBeInTheDocument();

      await userEvent.click(screen.getByRole('button', { name: /clear conversation/i }));
      expect(screen.queryByText(/loaded from trace/i)).not.toBeInTheDocument();

      await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Something unrelated');
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));

      expect(await screen.findByPlaceholderText('Enter the tool result')).toHaveValue('');
      expect(chatCompletionSpy).toHaveBeenCalledTimes(1);
    });

    it('does not attribute a save to the discarded trace after clear', async () => {
      jest.mocked(useGetTracesById).mockReturnValue({
        data: [{ info: {}, data: { spans: [] } }],
        isFetching: false,
        isLoading: false,
      } as any);
      jest.mocked(buildPlaygroundPrefillFromTrace).mockReturnValue({
        messages: [{ role: 'user', content: 'Weather in Paris?' }],
        endpointName: 'my-endpoint',
        params: {},
        tools: [],
        toolResults: [],
        toolChoice: 'auto',
        responseFormatType: 'text',
        responseFormatSchemaText: '',
        spanName: 'chat',
      });
      jest.spyOn(PlaygroundApi, 'chatCompletion').mockResolvedValue({
        choices: [{ index: 0, message: { role: 'assistant', content: 'Hello!' }, finish_reason: 'stop' }],
      });
      const logTraceSpy = jest.spyOn(PlaygroundApi, 'logTrace').mockResolvedValue({ trace_id: 'tr-new' });

      renderPlaygroundFromTrace();
      expect(await screen.findByText(/loaded from trace/i)).toBeInTheDocument();
      await userEvent.click(screen.getByRole('button', { name: /clear conversation/i }));

      await userEvent.type(screen.getByPlaceholderText('Type a message'), 'Fresh question');
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      await screen.findByText('Hello!');

      await userEvent.click(screen.getByRole('button', { name: /save as trace/i }));
      expect(await screen.findByText(/saved as a new trace/i)).toBeInTheDocument();
      // The save belongs to the fresh session — it must not carry the discarded trace's id.
      expect(logTraceSpy.mock.calls[0][0]).not.toHaveProperty('source_trace_id');
    });

    const reviewPrefill = (overrides: Record<string, unknown> = {}) => {
      jest
        .mocked(useGetTracesById)
        .mockReturnValue({ data: [{ info: {}, data: { spans: [] } }], isFetching: false, isLoading: false } as any);
      jest.mocked(buildPlaygroundPrefillFromTrace).mockReturnValue({
        messages: [{ role: 'user', content: 'Weather?' }],
        endpointName: 'my-endpoint',
        params: { temperature: 0.2 },
        tools: [{ name: 'weather', description: '', params: BLANK_JSON_SCHEMA }],
        toolResults: [{ name: 'weather', args: '{}', result: 'Sunny' }],
        toolChoice: 'required',
        responseFormatType: 'text',
        responseFormatSchemaText: '',
        ...overrides,
      } as any);
    };
    const toolResponse = {
      choices: [
        {
          message: {
            role: 'assistant' as const,
            content: '',
            tool_calls: [{ id: 'c1', type: 'function' as const, function: { name: 'weather', arguments: '{}' } }],
          },
        },
      ],
      usage: { prompt_tokens: 2, completion_tokens: 3, total_tokens: 5 },
    };
    it.each(['edit', 'clear', 'registry'] as const)(
      'cancels a pending prefill after %s changes the session',
      async (action) => {
        reviewPrefill();
        jest.mocked(useGetTracesById).mockReturnValue({ data: [], isFetching: true, isLoading: true } as any);
        if (action === 'registry') stubPromptVersion('replacement', 'text', 'Registry prompt');
        const view = renderPlaygroundFromTrace();
        if (action === 'registry') {
          await openRegistryAndLoad('replacement');
          await screen.findByDisplayValue('Registry prompt');
        } else {
          fireEvent.change(screen.getByPlaceholderText('Type a message'), { target: { value: 'My edits' } });
          if (action === 'clear') await userEvent.click(screen.getByRole('button', { name: /clear conversation/i }));
        }
        jest
          .mocked(useGetTracesById)
          .mockReturnValue({ data: [{ info: {}, data: { spans: [] } }], isFetching: false, isLoading: false } as any);
        view.rerender(<PlaygroundPage />);
        expect(screen.queryByText(/loaded from trace/i)).not.toBeInTheDocument();
        expect(jest.mocked(buildPlaygroundPrefillFromTrace)).not.toHaveBeenCalled();
        expect(screen.getByPlaceholderText('Type a message')).toHaveValue(
          action === 'registry' ? 'Registry prompt' : action === 'clear' ? '' : 'My edits',
        );
      },
    );

    it('resolves a captured provider model to its configured gateway endpoint', async () => {
      reviewPrefill({ endpointName: 'provider-model' });
      jest.mocked(GatewayApi.listEndpoints).mockResolvedValue({
        endpoints: [
          {
            endpoint_id: 'ep-1',
            name: 'my-endpoint',
            created_at: 1,
            last_updated_at: 1,
            model_mappings: [
              {
                mapping_id: 'mapping',
                endpoint_id: 'ep-1',
                model_definition_id: 'model-1',
                weight: 1,
                created_at: 1,
                model_definition: { model_name: 'provider-model' },
              },
            ],
          },
        ],
      } as any);
      const api = jest
        .spyOn(PlaygroundApi, 'chatCompletion')
        .mockResolvedValue({ choices: [{ message: { role: 'assistant', content: 'Mapped answer' } }] });
      renderPlaygroundFromTrace();
      await screen.findByText(/loaded from trace/i);
      expect(screen.getByTestId('endpoint-selector-test-input')).toHaveValue('my-endpoint');
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      await screen.findByText('Mapped answer');
      expect(api.mock.calls[0][0].model).toBe('my-endpoint');
    });

    it.each([false, true])(
      'requires an endpoint choice for an unresolved or ambiguous captured model (ambiguous: %s)',
      async (ambiguous) => {
        reviewPrefill({ endpointName: 'provider-model' });
        if (ambiguous) {
          jest.mocked(GatewayApi.listEndpoints).mockResolvedValue({
            endpoints: ['first', 'second'].map((name) => ({
              endpoint_id: name,
              name,
              created_at: 1,
              last_updated_at: 1,
              model_mappings: [
                {
                  mapping_id: name,
                  endpoint_id: name,
                  model_definition_id: 'model-1',
                  weight: 1,
                  created_at: 1,
                  model_definition: { model_name: 'provider-model' },
                },
              ],
            })),
          } as any);
        }
        renderPlaygroundFromTrace();
        await screen.findByText(/loaded from trace/i);
        expect(screen.getByTestId('endpoint-selector-test-input')).toHaveValue('');
        expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();
      },
    );

    it('keeps replay and source attribution after dismissing the source banner', async () => {
      reviewPrefill();
      const api = jest
        .spyOn(PlaygroundApi, 'chatCompletion')
        .mockResolvedValueOnce(toolResponse)
        .mockResolvedValueOnce({ choices: [{ message: { role: 'assistant', content: 'Attributed answer' } }] });
      const save = jest.spyOn(PlaygroundApi, 'logTrace').mockResolvedValue({ trace_id: 'tr-new' });
      renderPlaygroundFromTrace();
      await screen.findByText(/loaded from trace/i);
      await userEvent.click(screen.getByRole('button', { name: /close/i }));
      expect(screen.queryByText(/loaded from trace/i)).not.toBeInTheDocument();
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      await screen.findByText('Attributed answer');
      expect(api).toHaveBeenCalledTimes(2);
      await userEvent.click(screen.getByRole('button', { name: /save as trace/i }));
      await waitFor(() => expect(save).toHaveBeenCalled());
      expect(save.mock.calls[0][0].source_trace_id).toBe('tr-src');
    });

    it('edits and submits the captured completion-token limit without changing its parameter name', async () => {
      reviewPrefill({ params: { max_completion_tokens: 128 } });
      const api = jest
        .spyOn(PlaygroundApi, 'chatCompletion')
        .mockResolvedValue({ choices: [{ message: { role: 'assistant', content: 'Limited answer' } }] });
      const save = jest.spyOn(PlaygroundApi, 'logTrace').mockResolvedValue({ trace_id: 'tr-new' });
      renderPlaygroundFromTrace();
      await screen.findByText(/loaded from trace/i);
      await openSettingsDrawer();
      expect(screen.getByLabelText('Max tokens')).toHaveValue(128);
      await userEvent.clear(screen.getByLabelText('Max tokens'));
      await userEvent.type(screen.getByLabelText('Max tokens'), '256');
      await closeDrawer();
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      await screen.findByText('Limited answer');
      expect(api.mock.calls[0][0].max_completion_tokens).toBe(256);
      expect(api.mock.calls[0][0]).not.toHaveProperty('max_tokens');
      await userEvent.click(screen.getByRole('button', { name: /save as trace/i }));
      await waitFor(() => expect(save).toHaveBeenCalled());
      expect(save.mock.calls[0][0].params).toEqual({ max_completion_tokens: 256 });
    });

    it('submits completed empty tool results while keeping display-only completion state off the wire', async () => {
      reviewPrefill({
        messages: [
          { role: 'user', content: 'Original question' },
          { ...toolResponse.choices[0].message, isModelReply: true },
          { role: 'tool', content: '', tool_call_id: 'c1', toolResultCompleted: true },
          { role: 'user', content: 'Follow up' },
        ],
      });
      const api = jest
        .spyOn(PlaygroundApi, 'chatCompletion')
        .mockResolvedValue({ choices: [{ message: { role: 'assistant', content: 'Empty-result answer' } }] });
      renderPlaygroundFromTrace();
      await screen.findByText(/loaded from trace/i);
      expect(screen.getByRole('button', { name: /submit/i })).toBeEnabled();
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      await screen.findByText('Empty-result answer');
      expect(api.mock.calls[0][0].messages[2]).toEqual({ role: 'tool', content: '', tool_call_id: 'c1' });
    });

    it('uses Auto for the continuation and saves combined usage with the original request settings', async () => {
      reviewPrefill({
        responseFormatType: 'json_schema',
        responseFormatSchemaText: BLANK_JSON_SCHEMA,
        responseFormatSchemaOptions: { name: 'weather_reply', strict: false },
      });
      const api = jest
        .spyOn(PlaygroundApi, 'chatCompletion')
        .mockResolvedValueOnce(toolResponse)
        .mockResolvedValueOnce({
          choices: [{ message: { role: 'assistant', content: 'Final weather' } }],
          usage: { prompt_tokens: 7, completion_tokens: 11, total_tokens: 18 },
        });
      const save = jest.spyOn(PlaygroundApi, 'logTrace').mockResolvedValue({ trace_id: 'tr-new' });
      renderPlaygroundFromTrace();
      await screen.findByText(/loaded from trace/i);
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      await screen.findByText('Final weather');
      expect(api.mock.calls[0][0].tool_choice).toBe('required');
      expect(api.mock.calls[1][0].tool_choice).toBe('auto');
      expect(api.mock.calls[1][0].response_format).toMatchObject({
        json_schema: { name: 'weather_reply', strict: false },
      });
      fireEvent.change(screen.getByDisplayValue('Weather?'), { target: { value: 'Changed prompt' } });
      fireEvent.change(screen.getByTestId('endpoint-selector-test-input'), { target: { value: 'changed-endpoint' } });
      await openSettingsDrawer();
      fireEvent.change(screen.getByLabelText('Temperature'), { target: { value: '0.9' } });
      await closeDrawer();
      await userEvent.click(screen.getByRole('button', { name: /save as trace/i }));
      await waitFor(() => expect(save).toHaveBeenCalled());
      expect(save.mock.calls[0][0]).toMatchObject({
        model: 'my-endpoint',
        params: { temperature: 0.2 },
        usage: { prompt_tokens: 9, completion_tokens: 14, total_tokens: 23 },
        messages: [
          { role: 'user', content: 'Weather?' },
          toolResponse.choices[0].message,
          { role: 'tool', content: 'Sunny', tool_call_id: 'c1' },
        ],
      });
    });
    it('pauses conflicting captured results for review and uses Auto on manual continuation', async () => {
      reviewPrefill({
        toolResults: [
          { name: 'weather', args: '{}', result: 'Sunny' },
          { name: 'weather', args: '{}', result: 'Rain' },
        ],
      });
      const api = jest
        .spyOn(PlaygroundApi, 'chatCompletion')
        .mockResolvedValueOnce(toolResponse)
        .mockResolvedValueOnce({ choices: [{ message: { role: 'assistant', content: 'Reviewed weather' } }] });
      renderPlaygroundFromTrace();
      await screen.findByText(/loaded from trace/i);
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      expect(await screen.findByPlaceholderText('Enter the tool result')).toHaveValue('Sunny');
      expect(api).toHaveBeenCalledTimes(1);
      fireEvent.change(screen.getByPlaceholderText('Enter the tool result'), { target: { value: 'Reviewed result' } });
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      await screen.findByText('Reviewed weather');
      expect(api.mock.calls[1][0]).toMatchObject({
        tool_choice: 'auto',
        messages: [
          { role: 'user', content: 'Weather?' },
          toolResponse.choices[0].message,
          { role: 'tool', content: 'Reviewed result', tool_call_id: 'c1' },
        ],
      });
    });
    it.each([false, true])(
      'preserves editor changes made during an in-flight request (tool call: %s)',
      async (toolCall) => {
        reviewPrefill();
        let finish: (response: any) => void = () => undefined;
        jest.spyOn(PlaygroundApi, 'chatCompletion').mockImplementation(
          () =>
            new Promise((resolve) => {
              finish = resolve;
            }),
        );
        renderPlaygroundFromTrace();
        await screen.findByText(/loaded from trace/i);
        await userEvent.click(screen.getByRole('button', { name: /submit/i }));
        fireEvent.change(screen.getByDisplayValue('Weather?'), { target: { value: 'Edited during request' } });
        finish(toolCall ? toolResponse : { choices: [{ message: { role: 'assistant', content: 'Deferred answer' } }] });
        if (toolCall) await screen.findByPlaceholderText('Enter the tool result');
        else await screen.findByText('Deferred answer');
        expect(screen.getByDisplayValue('Edited during request')).toBeInTheDocument();
      },
    );
    it('does not offer to save an authored assistant example as a generated trace', async () => {
      reviewPrefill({
        messages: [
          { role: 'user', content: 'Question' },
          { role: 'assistant', content: 'Authored example' },
        ],
      });
      renderPlaygroundFromTrace();
      await screen.findByDisplayValue('Authored example');
      expect(screen.queryByRole('button', { name: /save as trace/i })).not.toBeInTheDocument();
    });
    it('disarms replay and source attribution when loading a registry prompt', async () => {
      reviewPrefill();
      stubPromptVersion('replacement', 'text', 'Registry prompt');
      const api = jest
        .spyOn(PlaygroundApi, 'chatCompletion')
        .mockResolvedValueOnce(toolResponse)
        .mockResolvedValueOnce({ choices: [{ message: { role: 'assistant', content: 'Registry answer' } }] });
      const save = jest.spyOn(PlaygroundApi, 'logTrace').mockResolvedValue({ trace_id: 'tr-registry' });
      renderPlaygroundFromTrace();
      await screen.findByText(/loaded from trace/i);
      await openRegistryAndLoad('replacement');
      await screen.findByDisplayValue('Registry prompt');
      expect(screen.queryByText(/loaded from trace/i)).not.toBeInTheDocument();
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      expect(await screen.findByPlaceholderText('Enter the tool result')).toHaveValue('');
      expect(api).toHaveBeenCalledTimes(1);
      fireEvent.change(screen.getByPlaceholderText('Enter the tool result'), { target: { value: 'Manual result' } });
      await userEvent.click(screen.getByRole('button', { name: /submit/i }));
      await screen.findByText('Registry answer');
      await userEvent.click(screen.getByRole('button', { name: /save as trace/i }));
      await waitFor(() => expect(save).toHaveBeenCalled());
      expect(save.mock.calls[0][0]).not.toHaveProperty('source_trace_id');
    });
    it('explains unsupported multimodal replay and disables submit', async () => {
      reviewPrefill({ unsupportedMultimodal: true });
      renderPlaygroundFromTrace();
      expect(await screen.findByText(/Multimodal traces cannot be replayed/)).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /submit/i })).toBeDisabled();
    });
  });
});
