type PreviewDirection = 'input' | 'output';

type JsonRecord = Record<string, unknown>;

const isRecord = (value: unknown): value is JsonRecord =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const nonEmptyText = (value: string): string | undefined => (value.trim().length > 0 ? value : undefined);

interface TextBlockOptions {
  allowUntyped?: boolean;
  allowedTypes?: ReadonlySet<string>;
  excludeThoughts?: boolean;
}

const TEXT_BLOCK_TYPES = new Set(['text']);
const INPUT_TEXT_BLOCK_TYPES = new Set(['text', 'input_text']);
const OUTPUT_TEXT_BLOCK_TYPES = new Set(['text', 'output_text']);

const getTextBlocks = (
  value: unknown,
  { allowUntyped = false, allowedTypes = TEXT_BLOCK_TYPES, excludeThoughts = false }: TextBlockOptions = {},
): string | undefined => {
  if (typeof value === 'string') {
    return nonEmptyText(value);
  }
  if (!Array.isArray(value)) {
    return undefined;
  }

  const text = value.flatMap((block) => {
    if (!isRecord(block) || typeof block['text'] !== 'string' || (excludeThoughts && block['thought'] === true)) {
      return [];
    }
    if (
      (allowUntyped && block['type'] === undefined) ||
      (typeof block['type'] === 'string' && allowedTypes.has(block['type']))
    ) {
      return [block['text']];
    }
    return [];
  });
  return text.length > 0 ? nonEmptyText(text.join('\n')) : undefined;
};

const getMessageRole = (message: JsonRecord): string | undefined => {
  if (typeof message['role'] === 'string') {
    return message['role'];
  }
  return typeof message['type'] === 'string' ? message['type'] : undefined;
};

const getMessageText = (message: JsonRecord, options?: TextBlockOptions): string | undefined => {
  const data = isRecord(message['data']) ? message['data'] : undefined;
  const content =
    typeof message['role'] === 'string' || data?.['content'] === undefined ? message['content'] : data['content'];
  return getTextBlocks(content, options);
};

const getFinalMessageText = (
  messages: unknown,
  roles: ReadonlySet<string>,
  options?: TextBlockOptions,
): string | undefined => {
  if (!Array.isArray(messages) || messages.length === 0) {
    return undefined;
  }
  const message = messages[messages.length - 1];
  return isRecord(message) && roles.has(getMessageRole(message) ?? '') ? getMessageText(message, options) : undefined;
};

const INPUT_ROLES = new Set(['user', 'human']);
const OUTPUT_ROLES = new Set(['assistant', 'ai', 'model']);

const getMessagesEnvelopePreview = (payload: JsonRecord, direction: PreviewDirection): string | undefined =>
  getFinalMessageText(payload['messages'], direction === 'input' ? INPUT_ROLES : OUTPUT_ROLES, {
    allowUntyped: true,
    allowedTypes: direction === 'input' ? INPUT_TEXT_BLOCK_TYPES : OUTPUT_TEXT_BLOCK_TYPES,
  });

const getOpenAiResponsePreview = (payload: JsonRecord): string | undefined => {
  const response = isRecord(payload['response']) ? payload['response'] : payload;
  if (!Array.isArray(response['choices']) || !isRecord(response['choices'][0])) {
    return undefined;
  }
  const message = response['choices'][0]['message'];
  return isRecord(message) && message['role'] === 'assistant'
    ? getMessageText(message, { allowedTypes: OUTPUT_TEXT_BLOCK_TYPES })
    : undefined;
};

const getGeminiPreview = (payload: JsonRecord, direction: PreviewDirection): string | undefined => {
  const messages = direction === 'input' ? payload['contents'] : payload['candidates'];
  if (direction === 'input' && typeof messages === 'string') {
    return nonEmptyText(messages);
  }
  if (!Array.isArray(messages)) {
    return undefined;
  }
  const entry = direction === 'input' ? messages[messages.length - 1] : messages[0];
  const content = direction === 'output' && isRecord(entry) ? entry['content'] : entry;
  const expectedRole = direction === 'input' ? 'user' : 'model';
  return isRecord(content) && content['role'] === expectedRole
    ? getTextBlocks(content['parts'], {
        allowUntyped: true,
        allowedTypes: direction === 'input' ? INPUT_TEXT_BLOCK_TYPES : OUTPUT_TEXT_BLOCK_TYPES,
        excludeThoughts: direction === 'output',
      })
    : undefined;
};

const getBedrockResponsePreview = (payload: JsonRecord): string | undefined => {
  const message = isRecord(payload['output']) ? payload['output']['message'] : undefined;
  return isRecord(message) && message['role'] === 'assistant'
    ? getTextBlocks(message['content'], { allowUntyped: true, allowedTypes: OUTPUT_TEXT_BLOCK_TYPES })
    : undefined;
};

const getOpenAiResponsesInputPreview = (input: unknown): string | undefined =>
  typeof input === 'string'
    ? nonEmptyText(input)
    : getFinalMessageText(input, INPUT_ROLES, { allowedTypes: INPUT_TEXT_BLOCK_TYPES });

const getOpenAiResponsesPreview = (payload: JsonRecord): string | undefined => {
  if (!Array.isArray(payload['output'])) {
    return undefined;
  }
  return getFinalMessageText(payload['output'], OUTPUT_ROLES, { allowedTypes: OUTPUT_TEXT_BLOCK_TYPES });
};

const parseJsonString = (value: unknown): unknown => {
  if (typeof value !== 'string') {
    return value;
  }
  const first = value.trimStart().charAt(0);
  if (first !== '{' && first !== '[') {
    return value;
  }
  try {
    const parsed: unknown = JSON.parse(value);
    return parsed;
  } catch {
    return value;
  }
};

export const getLlmMessagePreview = (value: unknown, direction: PreviewDirection): string | undefined => {
  const payload = parseJsonString(value);
  if (Array.isArray(payload)) {
    const messages = payload.length === 1 && Array.isArray(payload[0]) ? payload[0] : payload;
    return getFinalMessageText(messages, direction === 'input' ? INPUT_ROLES : OUTPUT_ROLES, {
      allowUntyped: true,
      allowedTypes: direction === 'input' ? INPUT_TEXT_BLOCK_TYPES : OUTPUT_TEXT_BLOCK_TYPES,
    });
  }
  if (!isRecord(payload)) {
    return undefined;
  }

  const recognizedFormats: Array<{ matches: boolean; preview: () => string | undefined }> = [
    {
      matches: Array.isArray(payload['messages']),
      preview: () => getMessagesEnvelopePreview(payload, direction),
    },
    {
      matches: direction === 'input' && (typeof payload['contents'] === 'string' || Array.isArray(payload['contents'])),
      preview: () => getGeminiPreview(payload, direction),
    },
    {
      matches: direction === 'input' && (typeof payload['input'] === 'string' || Array.isArray(payload['input'])),
      preview: () => getOpenAiResponsesInputPreview(payload['input']),
    },
    {
      matches: direction === 'output' && payload['role'] === 'assistant' && Array.isArray(payload['content']),
      preview: () => getTextBlocks(payload['content']),
    },
    {
      matches:
        direction === 'output' &&
        (Array.isArray(payload['choices']) ||
          (isRecord(payload['response']) && Array.isArray(payload['response']['choices']))),
      preview: () => getOpenAiResponsePreview(payload),
    },
    {
      matches: direction === 'output' && Array.isArray(payload['candidates']),
      preview: () => getGeminiPreview(payload, direction),
    },
    {
      matches: direction === 'output' && isRecord(payload['output']) && isRecord(payload['output']['message']),
      preview: () => getBedrockResponsePreview(payload),
    },
    {
      matches: direction === 'output' && Array.isArray(payload['output']),
      preview: () => getOpenAiResponsesPreview(payload),
    },
  ].filter(({ matches }) => matches);

  const [recognizedFormat] = recognizedFormats;
  return recognizedFormats.length === 1 ? recognizedFormat?.preview() : undefined;
};

export const formatLlmMessagePreview = (value: string, direction: PreviewDirection): string => {
  return getLlmMessagePreview(value, direction) ?? value;
};
