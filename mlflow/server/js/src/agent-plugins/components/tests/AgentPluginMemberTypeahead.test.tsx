import { beforeEach, describe, expect, it, jest } from '@jest/globals';
import { useState } from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from 'react-intl';
import { useAgentPluginMembers } from '../../hooks/useAgentPluginMembers';
import { AgentPluginMemberTypeahead, MemberKind, type MemberOption } from '../typeaheads/AgentPluginMemberTypeahead';

jest.mock('../../hooks/useAgentPluginMembers');

const renderTypeahead = (initialValue: MemberOption | null = null) => {
  const onChange = jest.fn<(value: MemberOption | null) => void>();
  const Wrapper = () => {
    const [value, setValue] = useState(initialValue);
    return (
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <AgentPluginMemberTypeahead
            value={value}
            onChange={(next) => {
              onChange(next);
              setValue(next);
            }}
          />
        </DesignSystemProvider>
      </IntlProvider>
    );
  };
  render(<Wrapper />);
  return { input: screen.getByRole('textbox', { name: 'Any member' }), onChange };
};

describe('AgentPluginMemberTypeahead', () => {
  beforeEach(() => {
    jest.mocked(useAgentPluginMembers).mockReturnValue({
      skills: [
        { name: 'code-review', organization: 'acme' },
        { name: 'code-review', organization: 'acme' },
        { name: 'code-review', organization: 'research' },
        { name: 'shared', organization: '' },
      ],
      mcpServerNames: ['shared', 'shared', 'com.acme/search'],
      isFetching: false,
      error: null,
    });
  });

  it('groups registered members and deduplicates identities without merging organizations or kinds', async () => {
    const { input } = renderTypeahead();
    await userEvent.click(input);

    expect(screen.getByText('Skills')).toBeInTheDocument();
    expect(screen.getByText('MCP Servers')).toBeInTheDocument();
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual([
      '@acme/code-review',
      '@research/code-review',
      'shared',
      'shared',
      'com.acme/search',
    ]);
  });

  it('filters names and organizations', async () => {
    const { input, onChange } = renderTypeahead();
    await userEvent.type(input, '@ReSeArCh/Code');

    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(['@research/code-review']);

    await userEvent.clear(input);
    await userEvent.type(input, 'unregistered', { skipClick: true });
    expect(screen.queryAllByRole('option')).toHaveLength(0);
    expect(onChange).not.toHaveBeenCalled();
  });

  it('preserves unmatched text typed after selecting a member, including on blur', async () => {
    const { input } = renderTypeahead();
    await userEvent.click(input);
    await userEvent.click(screen.getByRole('option', { name: 'com.acme/search' }));

    await userEvent.type(input, 'x', { skipClick: true });
    expect(input).toHaveValue('com.acme/searchx');
    expect(screen.queryAllByRole('option')).toHaveLength(0);

    await userEvent.tab();
    expect(input).toHaveValue('com.acme/searchx');
  });

  it('selects distinct organizations and same-named member kinds, then clears selection', async () => {
    const { input, onChange } = renderTypeahead({ kind: MemberKind.SKILL, name: 'code-review', organization: 'acme' });
    expect(input).toHaveValue('@acme/code-review');

    await userEvent.click(input);
    await userEvent.click(screen.getByRole('option', { name: '@research/code-review' }));
    expect(onChange).toHaveBeenLastCalledWith({
      kind: MemberKind.SKILL,
      name: 'code-review',
      organization: 'research',
    });
    expect(input).toHaveValue('@research/code-review');

    await userEvent.clear(input);
    await userEvent.type(input, 'shared');
    await userEvent.click(screen.getAllByRole('option', { name: 'shared' })[0]);
    expect(onChange).toHaveBeenLastCalledWith({ kind: MemberKind.SKILL, name: 'shared', organization: '' });

    await userEvent.clear(input);
    await userEvent.type(input, 'shared');
    await userEvent.click(screen.getAllByRole('option', { name: 'shared' })[1]);
    expect(onChange).toHaveBeenLastCalledWith({ kind: MemberKind.MCP, name: 'shared' });

    await userEvent.click(screen.getByRole('button', { name: 'Clear selection' }));
    await waitFor(() => expect(onChange).toHaveBeenLastCalledWith(null));
    expect(input).toHaveValue('');
  });
});
