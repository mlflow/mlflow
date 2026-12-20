import { describe, expect, test } from '@jest/globals';
import { act, renderHook } from '@testing-library/react';
import { safeDump } from 'js-yaml';
import { useDatasetRecordEditorState } from './useDatasetRecordEditorState';

describe('useDatasetRecordEditorState', () => {
  test('initial state is clean and matches the stringified initial value', () => {
    const { result } = renderHook(() => useDatasetRecordEditorState({ recordId: 'r1', initialValue: { foo: 'bar' } }));
    expect(result.current.isDirty).toBe(false);
    expect(result.current.isValid).toBe(true);
    expect(result.current.text).toBe(JSON.stringify({ foo: 'bar' }, null, 2));
    expect(result.current.parsed).toEqual({ foo: 'bar' });
  });

  test('editing the text marks the state dirty', () => {
    const { result } = renderHook(() => useDatasetRecordEditorState({ recordId: 'r1', initialValue: { foo: 'bar' } }));
    act(() => result.current.setText('{"foo":"baz"}'));
    expect(result.current.isDirty).toBe(true);
    expect(result.current.parsed).toEqual({ foo: 'baz' });
  });

  test('shares valid YAML edits with JSON and resets both formats on discard', () => {
    const { result } = renderHook(() => useDatasetRecordEditorState({ recordId: 'r1', initialValue: { foo: 'bar' } }));
    act(() => result.current.setYamlText('# draft\nfoo: baz'));
    expect(result.current.yamlDraft).toBe('# draft\nfoo: baz');
    expect(result.current.parsed).toEqual({ foo: 'baz' });
    expect(JSON.parse(result.current.text)).toEqual({ foo: 'baz' });
    expect(result.current.isDirty).toBe(true);
    act(() => result.current.reset());
    expect(result.current.yamlDraft).toBeUndefined();
    expect(result.current.parsed).toEqual({ foo: 'bar' });
    expect(result.current.isDirty).toBe(false);
  });

  test.each([
    ['10:30', '10:30'],
    ['01234', '01234'],
    ['0x1F', '0x1F'],
    ['1_000', '1_000'],
    ['-1.25e2', -125],
    ['1.e-7', 1e-7],
    ['3', 3],
    ['false', false],
    ['null', null],
  ])('preserves the JSON type of the YAML scalar %s', (source, expected) => {
    const { result } = renderHook(() => useDatasetRecordEditorState({ initialValue: {} }));
    act(() => result.current.setYamlText(`value: ${source}`));
    expect(result.current.parsed).toEqual({ value: expected });
  });

  test('round-trips numbers emitted by the YAML editor after an unrelated edit', () => {
    const initialValue = { question: 'What is MLflow?', threshold: 1e-7, epsilon: 5e-324 };
    const { result } = renderHook(() => useDatasetRecordEditorState({ initialValue }));
    const yamlDraft = safeDump(initialValue).replace('What is MLflow?', 'What is MLflow? Explain.');
    act(() => result.current.setYamlText(yamlDraft));
    expect(result.current.parsed).toEqual({ ...initialValue, question: 'What is MLflow? Explain.' });
  });

  test.each(['answer\n\n', 'first line\nsecond line '])(
    'preserves trailing whitespace in a YAML block scalar after an unrelated edit',
    (response) => {
      const initialValue = { question: 'original question', response };
      const { result } = renderHook(() => useDatasetRecordEditorState({ initialValue }));
      const yamlDraft = safeDump(initialValue, { noRefs: true }).replace('original question', 'updated question');
      act(() => result.current.setYamlText(yamlDraft));
      expect(result.current.parsed).toEqual({ question: 'updated question', response });
    },
  );

  test.each(['foo: [', '- item', 'foo: &loop {self: *loop}', 'foo: 1e999'])(
    'keeps the invalid YAML draft %s and prevents save',
    (source) => {
      const { result } = renderHook(() =>
        useDatasetRecordEditorState({ recordId: 'r1', initialValue: { foo: 'bar' } }),
      );
      act(() => result.current.setYamlText(source));
      expect(result.current.yamlDraft).toBe(source);
      expect(result.current.isDirty).toBe(true);
      expect(result.current.isValid).toBe(false);
      expect(result.current.parsed).toBeUndefined();
      act(() => result.current.setYamlText('foo: fixed'));
      expect(result.current.parsed).toEqual({ foo: 'fixed' });
    },
  );

  test('invalid JSON marks the state invalid and clears parsed', () => {
    const { result } = renderHook(() => useDatasetRecordEditorState({ recordId: 'r1', initialValue: { foo: 'bar' } }));
    act(() => result.current.setText('{not json'));
    expect(result.current.isValid).toBe(false);
    expect(result.current.parsed).toBeUndefined();
    // parseError surfaces the underlying JSON.parse message so callers can show diagnostics.
    expect(result.current.parseError).toBeDefined();
    expect(typeof result.current.parseError).toBe('string');
  });

  test('arrays and primitives are treated as invalid for record fields', () => {
    const { result } = renderHook(() => useDatasetRecordEditorState({ recordId: 'r1', initialValue: { foo: 'bar' } }));
    act(() => result.current.setText('[1, 2, 3]'));
    expect(result.current.isValid).toBe(false);
    expect(result.current.parseError).toMatch(/object/i);
    act(() => result.current.setText('"a string"'));
    expect(result.current.isValid).toBe(false);
    expect(result.current.parseError).toMatch(/object/i);
  });

  test('parseError is undefined when text is valid JSON or empty', () => {
    const { result } = renderHook(() => useDatasetRecordEditorState({ recordId: 'r1', initialValue: { foo: 'bar' } }));
    expect(result.current.parseError).toBeUndefined();
    act(() => result.current.setText(''));
    expect(result.current.parseError).toBeUndefined();
    act(() => result.current.setText('{"a": 1}'));
    expect(result.current.parseError).toBeUndefined();
  });

  test('empty text parses to the empty object so saves commit an explicit value', () => {
    const { result } = renderHook(() => useDatasetRecordEditorState({ recordId: 'r1', initialValue: { foo: 'bar' } }));
    act(() => result.current.setText(''));
    expect(result.current.isValid).toBe(true);
    expect(result.current.parsed).toEqual({});
    expect(result.current.isDirty).toBe(true);
  });

  test('reset returns the editor to the initial text and clears dirty', () => {
    const { result } = renderHook(() => useDatasetRecordEditorState({ recordId: 'r1', initialValue: { foo: 'bar' } }));
    act(() => result.current.setText('{"foo":"baz"}'));
    expect(result.current.isDirty).toBe(true);
    act(() => result.current.reset());
    expect(result.current.isDirty).toBe(false);
    expect(result.current.parsed).toEqual({ foo: 'bar' });
  });

  test('changing the record id resets local state', () => {
    const { result, rerender } = renderHook(
      ({ id, value }: { id: string; value: Record<string, unknown> }) =>
        useDatasetRecordEditorState({ recordId: id, initialValue: value }),
      { initialProps: { id: 'r1', value: { foo: 'bar' } as Record<string, unknown> } },
    );
    act(() => result.current.setText('{"foo":"baz"}'));
    expect(result.current.isDirty).toBe(true);

    rerender({ id: 'r2', value: { hello: 'world' } as Record<string, unknown> });
    expect(result.current.isDirty).toBe(false);
    expect(result.current.parsed).toEqual({ hello: 'world' });
  });

  test('refetching the same record (different reference, same id) preserves in-flight edits', () => {
    const { result, rerender } = renderHook(
      ({ id, value }: { id: string; value: Record<string, unknown> }) =>
        useDatasetRecordEditorState({ recordId: id, initialValue: value }),
      { initialProps: { id: 'r1', value: { foo: 'bar' } as Record<string, unknown> } },
    );
    act(() => result.current.setText('{"foo":"baz"}'));
    expect(result.current.isDirty).toBe(true);

    // Simulate a refetch returning a new object reference for the same record.
    rerender({ id: 'r1', value: { foo: 'bar' } as Record<string, unknown> });
    expect(result.current.text).toBe('{"foo":"baz"}');
    expect(result.current.isDirty).toBe(true);
  });

  test('server-side content change without local edits stays clean (no false-dirty)', () => {
    const { result, rerender } = renderHook(
      ({ id, value }: { id: string; value: Record<string, unknown> }) =>
        useDatasetRecordEditorState({ recordId: id, initialValue: value }),
      { initialProps: { id: 'r1', value: { a: 1 } as Record<string, unknown> } },
    );
    expect(result.current.isDirty).toBe(false);

    // Concurrent edit lands in the cache: same record id, different content.
    // The user has not typed — `isDirty` must stay false so the Save button doesn't arm
    // against an untouched draft (which would clobber the new server state on click).
    rerender({ id: 'r1', value: { a: 2 } as Record<string, unknown> });
    expect(result.current.isDirty).toBe(false);
    expect(result.current.text).toBe(JSON.stringify({ a: 1 }, null, 2));
  });

  test('reset() after a server-side content change adopts the latest server value', () => {
    const { result, rerender } = renderHook(
      ({ id, value }: { id: string; value: Record<string, unknown> }) =>
        useDatasetRecordEditorState({ recordId: id, initialValue: value }),
      { initialProps: { id: 'r1', value: { a: 1 } as Record<string, unknown> } },
    );
    rerender({ id: 'r1', value: { a: 2 } as Record<string, unknown> });
    act(() => result.current.reset());
    expect(result.current.isDirty).toBe(false);
    expect(result.current.parsed).toEqual({ a: 2 });
  });

  test('reset(nextBaseline) advances to the explicit value and ignores latestInitialTextRef', () => {
    const { result, rerender } = renderHook(
      ({ id, value }: { id: string; value: Record<string, unknown> }) =>
        useDatasetRecordEditorState({ recordId: id, initialValue: value }),
      { initialProps: { id: 'r1', value: { a: 1 } as Record<string, unknown> } },
    );
    // Concurrent server state changes the ref, but the explicit baseline wins.
    rerender({ id: 'r1', value: { a: 99 } as Record<string, unknown> });
    act(() => result.current.setText('{"a":42}'));
    act(() => result.current.reset('{"a":42}'));
    expect(result.current.isDirty).toBe(false);
    expect(result.current.text).toBe('{"a":42}');
    expect(result.current.parsed).toEqual({ a: 42 });
  });
});
