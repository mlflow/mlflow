import { describe, expect, it } from '@jest/globals';

import { normalizeConversation } from '../ModelTraceExplorer.utils';

describe('normalizeConversation (OTEL GenAI)', () => {
  it('normalizes simple text messages', () => {
    const input = [
      {
        role: 'user',
        parts: [{ type: 'text', content: 'Hello there' }],
      },
      {
        role: 'assistant',
        parts: [{ type: 'text', content: 'Hi! How can I help?' }],
      },
    ];

    const result = normalizeConversation(input);

    expect(result).toEqual([
      expect.objectContaining({ role: 'user', content: 'Hello there' }),
      expect.objectContaining({ role: 'assistant', content: 'Hi! How can I help?' }),
    ]);
  });

  it('normalizes messages with non-standard role casing', () => {
    const input = [
      {
        role: 'System',
        parts: [{ type: 'text', content: 'You are a helpful assistant.' }],
      },
      {
        role: 'User',
        parts: [{ type: 'text', content: 'What is MLflow?' }],
      },
      {
        role: 'Assistant',
        parts: [{ type: 'text', content: 'MLflow is an open-source platform.' }],
      },
    ];

    const result = normalizeConversation(input);

    expect(result).toEqual([
      expect.objectContaining({ role: 'system', content: 'You are a helpful assistant.' }),
      expect.objectContaining({ role: 'user', content: 'What is MLflow?' }),
      expect.objectContaining({ role: 'assistant', content: 'MLflow is an open-source platform.' }),
    ]);
  });

  it('normalizes tool call request and response', () => {
    const input = [
      {
        role: 'assistant',
        parts: [
          { type: 'text', content: 'Let me check the weather.' },
          { type: 'tool_call', id: 'call_weather_1', name: 'get_weather', arguments: { city: 'NYC' } },
        ],
      },
      {
        role: 'assistant',
        parts: [{ type: 'tool_call_response', id: 'call_weather_1', response: { tempC: 22 } }],
      },
    ];

    const result = normalizeConversation(input);
    expect(result).toHaveLength(2);

    // First message: assistant with a tool_call
    expect(result?.[0]).toEqual(
      expect.objectContaining({
        role: 'assistant',
        content: expect.stringContaining('Let me check the weather.'),
        tool_calls: [
          expect.objectContaining({
            id: 'call_weather_1',
            function: expect.objectContaining({ name: 'get_weather', arguments: expect.any(String) }),
          }),
        ],
      }),
    );

    // Second message: tool response mapped to role 'tool'
    expect(result?.[1]).toEqual(
      expect.objectContaining({
        role: 'tool',
        tool_call_id: 'call_weather_1',
        content: expect.stringContaining('tempC'),
      }),
    );
  });

  it('renders image and audio blobs with the chat view media players', () => {
    const input = [
      {
        role: 'user',
        parts: [
          { type: 'text', content: 'What is in this picture and recording?' },
          { type: 'blob', modality: 'image', mime_type: 'image/png', content: 'iVBORw0KGgo=' },
          { type: 'blob', modality: 'audio', mime_type: 'audio/wav', content: 'UklGRi4uLg==' },
          { type: 'transcription', content: 'Is it raining?' },
        ],
      },
    ];

    const [message] = normalizeConversation(input) ?? [];

    expect(message?.content).toBe(
      'What is in this picture and recording?\n\n![](data:image/png;base64,iVBORw0KGgo=)\n\nIs it raining?',
    );
    expect(message?.audioParts).toEqual([{ data: 'UklGRi4uLg==', format: 'wav' }]);
  });

  it('renders uri, file and unplayable blob parts', () => {
    const input = [
      {
        role: 'user',
        parts: [
          { type: 'uri', modality: 'image', uri: 'https://example.com/cat.png' },
          { type: 'blob', modality: 'image', content: 'mlflow-attachment://abc?content_type=image%2Fpng' },
          { type: 'uri', modality: 'document', mime_type: 'application/pdf', uri: 'https://example.com/a.pdf' },
          { type: 'file', modality: 'image', file_id: 'file-123' },
          { type: 'blob', modality: 'audio', mime_type: 'audio/pcm', content: 'UklGRi4uLg==' },
          { type: 'blob', modality: 'video', mime_type: 'video/mp4' },
        ],
      },
    ];

    const [message] = normalizeConversation(input) ?? [];

    expect(message?.content).toBe(
      [
        '![](https://example.com/cat.png)',
        '![](mlflow-attachment://abc?content_type=image%2Fpng)',
        '[document, application/pdf: https://example.com/a.pdf]',
        '[image: file file-123]',
        '[audio, audio/pcm]',
        '[video, video/mp4: content not recorded]',
      ].join('\n\n'),
    );
    expect(message?.audioParts).toBeUndefined();
  });

  it('does not treat malformed media parts as OTel messages', () => {
    expect(normalizeConversation([{ role: 'user', parts: [{ type: 'blob', content: 'abc' }] }])).toBeNull();
    expect(normalizeConversation([{ role: 'user', parts: [{ type: 'uri', modality: 'image' }] }])).toBeNull();
  });
});
