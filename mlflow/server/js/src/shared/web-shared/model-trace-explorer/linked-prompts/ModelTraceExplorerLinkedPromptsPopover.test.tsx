import { describe, expect, it } from '@jest/globals';
import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { render } from '@databricks/web-shared/test-utils/render';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { BrowserRouter } from '../RoutingUtils';
import { MOCK_TRACE_INFO_V3 } from '../ModelTraceExplorer.test-utils';
import type { ModelTraceInfoV3 } from '../ModelTrace.types';
import { ModelTraceExplorerLinkedPromptsPopover } from './ModelTraceExplorerLinkedPromptsPopover';
import { MLFLOW_LINKED_PROMPTS_TAG, type LinkedPrompt } from './utils';

const traceWithPrompts = (
  prompts: LinkedPrompt[],
  traceLocation: ModelTraceInfoV3['trace_location'] = MOCK_TRACE_INFO_V3.trace_location,
): ModelTraceInfoV3 => ({
  ...MOCK_TRACE_INFO_V3,
  trace_location: traceLocation,
  tags: { [MLFLOW_LINKED_PROMPTS_TAG]: JSON.stringify(prompts) },
});

const renderPopover = (traceInfo: ModelTraceInfoV3, experimentId?: string) =>
  render(
    <BrowserRouter>
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <ModelTraceExplorerLinkedPromptsPopover experimentId={experimentId} traceInfo={traceInfo} />
        </DesignSystemProvider>
      </IntlProvider>
    </BrowserRouter>,
  );

describe('ModelTraceExplorerLinkedPromptsPopover', () => {
  it('lists each prompt with its version, linking to it in the experiment the trace was logged to', async () => {
    renderPopover(
      traceWithPrompts([
        { name: 'qa-prompt', version: '1' },
        { name: 'summary-prompt', version: '3' },
      ]),
      'experiment-1',
    );

    const button = screen.getByRole('button', { name: '2 linked prompts in trace metadata' });
    expect(button).toHaveTextContent('2 linked prompts');
    await userEvent.click(button);

    expect(screen.getByText('Linked prompts')).toBeInTheDocument();
    const rows = screen.getAllByRole('listitem');
    expect(rows.map((row) => row.textContent)).toEqual(['qa-promptVersion 1', 'summary-promptVersion 3']);
    const links = rows.map((row) => within(row).getByRole('link'));
    expect(links.map((link) => link.getAttribute('href'))).toEqual([
      '/experiments/3363486573189371/prompts/qa-prompt?promptVersion=1',
      '/experiments/3363486573189371/prompts/summary-prompt?promptVersion=3',
    ]);
    links.forEach((link) => expect(link).toHaveAttribute('target', '_blank'));
  });

  it('links to the given experiment for a trace outside an experiment', async () => {
    renderPopover(
      traceWithPrompts([{ name: 'qa-prompt', version: '1' }], {
        type: 'UC_SCHEMA',
        uc_schema: { catalog_name: 'main', schema_name: 'traces' },
      }),
      'experiment-1',
    );

    const button = screen.getByRole('button', { name: '1 linked prompt in trace metadata' });
    expect(button).toHaveTextContent('1 linked prompt');
    await userEvent.click(button);

    expect(screen.getByRole('link', { name: 'qa-prompt' })).toHaveAttribute(
      'href',
      '/experiments/experiment-1/prompts/qa-prompt?promptVersion=1',
    );
  });
});
