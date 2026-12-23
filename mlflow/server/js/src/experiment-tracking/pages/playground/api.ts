import { fetchOrFail, getAjaxUrl } from '../../../common/utils/FetchUtils';
import type { ChatCompletionRequest, ChatCompletionResponse } from './types';

// fetchOrFail throws a NetworkRequestError with `.response` attached and the
// body still unread. Walk the body to surface the upstream provider's actual
// error string in place of the predefined error class default
// (e.g. "Internal server error"). FastAPI emits `{detail: ...}`; MLflow's
// translate_http_exception emits either `{detail: "<string>"}` (AIGatewayException)
// or `{detail: {error_code, message}}` (MlflowException). Some upstream/proxy
// paths use `{error: {message}}` or a top-level `{message}`.
const enrichErrorFromResponseBody = async (e: unknown): Promise<unknown> => {
  const response = (e as { response?: Response }).response;
  if (!response || response.bodyUsed) return e;
  try {
    const body = await response.json();
    const extracted =
      (typeof body?.detail === 'object' && typeof body.detail?.message === 'string' && body.detail.message) ||
      (typeof body?.detail === 'string' && body.detail) ||
      (typeof body?.message === 'string' && body.message) ||
      (typeof body?.error === 'object' && typeof body.error?.message === 'string' && body.error.message) ||
      undefined;
    if (extracted && e instanceof Error) {
      e.message = extracted;
    }
  } catch {
    // body unparseable — keep the predefined default
  }
  return e;
};

const postChatCompletion = async (request: ChatCompletionRequest, streaming?: { signal: AbortSignal }) => {
  try {
    return await fetchOrFail(getAjaxUrl('gateway/mlflow/v1/chat/completions'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...(streaming && { Prefer: 'mlflow-chat-streaming' }) },
      body: JSON.stringify(request),
      signal: streaming?.signal,
    });
  } catch (e) {
    throw await enrichErrorFromResponseBody(e);
  }
};

export const PlaygroundApi = {
  chatCompletion: async (request: ChatCompletionRequest): Promise<ChatCompletionResponse> => {
    const response = await postChatCompletion(request);
    return (await response.json()) as ChatCompletionResponse;
  },

  chatCompletionContent: async (
    request: ChatCompletionRequest,
    onContent: (content: string) => void,
    signal: AbortSignal,
  ): Promise<string> => {
    const response = await postChatCompletion(request, { signal });
    if (!response.headers.get('content-type')?.startsWith('text/event-stream')) {
      const completion = (await response.json()) as ChatCompletionResponse;
      return completion.choices?.[0]?.message?.content ?? '';
    }

    const reader = response.body?.getReader();
    if (!reader) throw new Error('Gateway returned an empty stream');

    const decoder = new TextDecoder();
    let buffer = '';
    let content = '';
    try {
      for (let part = await reader.read(); !part.done; part = await reader.read()) {
        buffer += decoder.decode(part.value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const data = line.slice(6).trim();
          if (data === '[DONE]') return content;
          const chunk = JSON.parse(data) as {
            error?: unknown;
            choices?: { delta?: { content?: string } }[];
          };
          if (chunk.error) throw new Error('Gateway could not finish streaming the completion');
          const delta = chunk.choices?.[0]?.delta?.content;
          if (typeof delta === 'string' && delta) {
            content += delta;
            onContent(content);
          }
        }
      }
      throw new Error('Gateway stream ended before the completion');
    } finally {
      await reader.cancel().catch(() => undefined);
    }
  },
};
