import { describe, expect, test } from '@jest/globals';

import { formatLlmMessagePreview } from './LlmMessagePreview';

describe('formatLlmMessagePreview', () => {
  test.each([
    ['Chat Completions request', 'input', { messages: [{ role: 'user', content: 'Question' }] }, 'Question'],
    [
      'Chat Completions response',
      'output',
      { response: { choices: [{ message: { role: 'assistant', content: 'Answer' } }] } },
      'Answer',
    ],
    [
      'Responses request',
      'input',
      { input: [{ role: 'user', content: [{ type: 'input_text', text: 'Question' }] }] },
      'Question',
    ],
    [
      'Responses response',
      'output',
      { output: [{ role: 'assistant', content: [{ type: 'output_text', text: 'Answer' }] }] },
      'Answer',
    ],
    [
      'Anthropic response',
      'output',
      {
        role: 'assistant',
        content: [
          { type: 'thinking', text: 'Omit' },
          { type: 'text', text: 'Answer' },
        ],
      },
      'Answer',
    ],
    [
      'Gemini request',
      'input',
      {
        contents: [
          { role: 'model', parts: [{ text: 'Earlier answer' }] },
          { role: 'user', parts: [{ text: 'Question' }] },
        ],
      },
      'Question',
    ],
    [
      'Gemini response',
      'output',
      {
        candidates: [
          {
            content: {
              role: 'model',
              parts: [{ text: 'Omit', thought: true }, { text: 'Answer' }, { text: 'Continued' }],
            },
          },
          { content: { role: 'model', parts: [{ text: 'Alternate' }] } },
        ],
      },
      'Answer\nContinued',
    ],
    [
      'Bedrock response',
      'output',
      { output: { message: { role: 'assistant', content: [{ text: 'Answer' }] } } },
      'Answer',
    ],
    ['Gemini plain prompt', 'input', { contents: 'Question' }, 'Question'],
    ['Responses plain prompt', 'input', { input: 'Question' }, 'Question'],
    ['LangChain batch of one', 'input', [[{ type: 'human', data: { content: 'Question' } }]], 'Question'],
  ] as const)('extracts a %s', (_name, direction, value, expected) => {
    expect(formatLlmMessagePreview(JSON.stringify(value), direction)).toBe(expected);
  });

  test.each([
    ['wrong direction', 'output', '{"messages":[{"role":"user","content":"Question"}]}'],
    [
      'wrong final role',
      'input',
      '{"messages":[{"role":"user","content":"Earlier question"},{"role":"tool","content":"Result"}]}',
    ],
    ['ambiguous', 'input', '{"messages":[{"role":"user","content":"Question"}],"contents":[]}'],
    ['blank text', 'output', '{"messages":[{"role":"assistant","content":" " }]}'],
    ['malformed', 'input', '{"messages":['],
    ['unrecognized', 'output', '{"status":"ok"}'],
    ['plain text', 'input', 'A question'],
  ] as const)('keeps %s values', (_name, direction, value) => {
    expect(formatLlmMessagePreview(value, direction)).toBe(value);
  });
});
