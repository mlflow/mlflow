import { useState } from 'react';
import { describe, expect, jest, test } from '@jest/globals';
import { act, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { TraceFilterButton, type TraceFilterButtonProps } from './TraceFilterButton';
import { FilterOp, type TraceFilterModel } from './filterModel';

const duration = { field: 'duration', operator: FilterOp.GREATER_THAN, value: '1000' };
const format = (model: TraceFilterModel) => model.map(({ value }) => `duration > ${value}`).join(' AND ');
const parse = (value: string): TraceFilterModel | undefined =>
  /^duration > \d+$/.test(value) ? [{ ...duration, value: value.slice('duration > '.length) }] : undefined;
const wrapper = ({ children }: { children: React.ReactNode }) => (
  <IntlProvider locale="en">
    <DesignSystemProvider>{children}</DesignSystemProvider>
  </IntlProvider>
);
const base: TraceFilterButtonProps = {
  fields: [{ id: 'duration', label: 'Duration', operators: [FilterOp.GREATER_THAN], valueInput: 'number' }],
  filterModel: [duration],
  onChange: jest.fn(),
  onClearAll: jest.fn(),
  activeCount: 1,
};
const sql = { value: 'duration > 1000', onChange: jest.fn(), formatBasic: format, parseBasic: parse };
const openSql = async () => {
  await userEvent.click(screen.getByRole('button', { name: 'Filters' }));
  await userEvent.click(screen.getByRole('tab', { name: 'SQL' }));
};
const editor = () => screen.getByRole('textbox', { name: 'Trace filter predicate' });

describe('trace SQL filter editor', () => {
  test('restores a rejected draft but leaves a newer draft alone', async () => {
    let reject: () => void = () => {};
    const Harness = () => {
      const [value, setValue] = useState('');
      const [error, setError] = useState<Error>();
      reject = () => setError(new Error('Unsupported predicate'));
      return <TraceFilterButton {...base} filterModel={[]} sqlFilter={{ ...sql, value, onChange: setValue, error }} />;
    };
    render(<Harness />, { wrapper });
    await openSql();
    fireEvent.change(editor(), { target: { value: 'SELECT * FROM traces' } });
    await userEvent.click(screen.getByRole('button', { name: 'Apply filter' }));
    act(reject);
    expect(await screen.findByRole('textbox', { name: 'Trace filter predicate' })).toHaveValue('SELECT * FROM traces');
    expect(screen.getByRole('alert')).toHaveTextContent('Unsupported predicate');
    fireEvent.change(editor(), { target: { value: 'duration > 2000' } });
    act(reject);
    expect(editor()).toHaveValue('duration > 2000');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });
});
